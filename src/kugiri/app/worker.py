"""The work itself, off the window's thread.

* :class:`Background` runs one function on a thread and reports through a ``queue.Queue`` of :class:`Msg`
  (the window polls it from its own thread, so tkinter is only ever touched by the main thread).
* :class:`Engine` holds the loaded models between songs and runs one :class:`Job`: decode -> Stage A -> Stage B
  -> ``.ass``, by calling :func:`kugiri.output.time_song.time_song` (timing behaviour is not touched here).
* Cancel is a ``threading.Event``. It is looked at between the model's steps (a step in progress finishes), by
  raising :class:`~kugiri.app.errors.Cancelled`, which the timing code's ``except Exception`` does not swallow.

Messages (``Msg.kind``): ``stage`` (a step starts; ``value`` = where the bar stands), ``bar`` (``value`` 0..1,
real progress inside a step), ``log`` (one line for the details panel: ``text``, ``level``, ``t``, ``verbose``;
``src="logger"`` when it is a record of a ``kugiri`` Python logger), ``done``, ``failed``, ``cancelled``.

The same code serves the window and the headless command.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from kugiri.app.errors import Cancelled, UserError
from kugiri.output.ass_writer import ScriptProps

STAGES = ("Starting up", "Reading the song", "Listening to the song", "Working out the timing", "Saving the file")
# How much of the bar each step takes. Inside a step the bar follows the real work done (Stage A: share of the audio
# the speech model has covered, Stage B: share of its batches); a step with nothing to report stays at its start.
# The shares are a choice, set from the time the steps took for a 3.8 minute song on a GPU (1.4 / 0.2 / 5.3 / 1.2 s;
# the processor spends most of its time in the listening step, which is also where the model is loaded on a cold start).
STAGE_WEIGHTS = (0.08, 0.02, 0.60, 0.28, 0.02)
# With "try harder" there is one more step, which only doubtful songs need: the bar jumps over it for the others.
HARDER_STAGES = (*STAGES[:4], "Trying harder: listening to the voice alone", STAGES[4])
HARDER_WEIGHTS = (0.04, 0.01, 0.30, 0.13, 0.50, 0.02)
GPU_WORDS = ("cuda", "out of memory", "cublas", "cudnn", "no kernel image", "nvidia", "device-side assert", "hip error")


def stage_value(stage: int, fraction: float = 0.0, weights: tuple[float, ...] = STAGE_WEIGHTS) -> float:
    """Where the bar stands (0..1) at ``fraction`` of step ``stage`` (0-based)."""
    f = min(1.0, max(0.0, fraction))
    return min(1.0, sum(weights[:stage]) + weights[stage] * f)


@dataclass
class Msg:
    kind: str  # stage | progress | log | done | failed | cancelled
    data: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, k: str) -> Any:
        return self.data[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.data.get(k, default)


Post = Callable[[Msg], None]

LOG_NAME = "kugiri"
WINDOW_LOGGER = "kugiri.app"  # what the window itself writes to its log file: not repeated into the details


class QueueLogHandler(logging.Handler):
    """Puts the records of the ``kugiri`` loggers on the message queue (``post`` only does ``queue.put``), so the
    window can show them from its own thread: tkinter must not be touched from here."""

    def __init__(self, post: Post):
        super().__init__(logging.INFO)
        self._post = post
        self.setFormatter(logging.Formatter("%(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == WINDOW_LOGGER:
            return
        try:
            level = "error" if record.levelno >= logging.ERROR else "warning" if record.levelno >= logging.WARNING else "info"
            text = self.format(record)
            self._post(Msg("log", {"text": text.removeprefix("kugiri."), "level": level, "t": record.created,
                                   "verbose": True, "src": "logger"}))
        except Exception:
            self.handleError(record)


@contextmanager
def capture_logs(post: Post) -> Iterator[QueueLogHandler]:
    """While active, the records of the ``kugiri`` loggers (INFO and up) become ``log`` messages."""
    logger = logging.getLogger(LOG_NAME)
    handler, old_level = QueueLogHandler(post), logger.level
    if not logger.isEnabledFor(logging.INFO):
        logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def log_line(t: float, level: str, text: str) -> str:
    """One line of the details panel: ``12:03:45  text`` (``WARNING`` / ``ERROR`` get a word in front)."""
    tag = {"warning": "WARNING: ", "error": "ERROR: "}.get(level, "")
    stamp = time.strftime("%H:%M:%S", time.localtime(t))
    return f"{stamp}  {tag}{text}"


class Background:
    """One background job at a time. ``q`` is read by the window; ``cancel`` is the stop button."""

    def __init__(self) -> None:
        self.q: queue.Queue[Msg] = queue.Queue()
        self.cancel = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def post(self, msg: Msg) -> None:
        self.q.put(msg)

    def start(self, fn: Callable[..., Any], *args: Any, name: str = "kugiri-worker") -> None:
        if self.running and self._thread is not None:
            self._thread.join(2.0)  # the previous job has just posted its last message and is about to end
        if self.running:
            raise RuntimeError("a job is already running")
        self.cancel.clear()
        while not self.q.empty():  # leftovers of the last job
            self.q.get_nowait()

        def run() -> None:
            try:
                result = fn(*args, post=self.post, cancel=self.cancel)
                self.post(Msg("done", {"result": result}))
            except Cancelled:
                self.post(Msg("cancelled"))
            except UserError as e:
                self.post(Msg("failed", {"error": e}))
            except BaseException as e:  # a bug: the user sees one honest sentence, the log has the rest
                self.post(Msg("failed", {"error": UserError(
                    f"Something unexpected went wrong ({type(e).__name__}: {e}).", "bug", traceback.format_exc())}))

        self._thread = threading.Thread(target=run, name=name, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def drain(self) -> list[Msg]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out


# --------------------------------------------------------------------------------------
# Job and result
# --------------------------------------------------------------------------------------


@dataclass
class Job:
    song: Path
    lyrics: list[str]  # lines to time (romaji / kana / English), blank lines already dropped
    out: Path
    ffmpeg: Path
    aligner: Path  # folder with the Hugging Face files
    device: str = "auto"  # auto | gpu | cpu
    refiner: Path | None = None
    refiner_note: str = ""
    props: ScriptProps = field(default_factory=ScriptProps)  # script properties of the file (title "" = song name)
    km_rules: bool = True  # lay the file out by the Karaoke Mugen guide: timed pauses, kf, split lines
    readings: dict[str, str] = field(default_factory=dict)  # shown word -> as it is sung: {"BED": "beddo"}
    vocals: Path | None = None  # the voice separator: doubtful songs get a second try (kugiri.output.second_try)


@dataclass
class Result:
    out: Path
    lines: int
    check: int
    refined: bool
    device: str
    notes: list[str] = field(default_factory=list)  # plain-language things the user should know
    seconds: dict[str, float] = field(default_factory=dict)
    mismatch: bool = False
    rows: list[Any] = field(default_factory=list)  # retime.LineRow per lyric line; empty: lines cannot be timed again
    fixed: int = 0  # lines timed again from a rough start given by the user

    def summary(self) -> str:
        parts = [f"Timed {self.fixed or self.lines} line{'s' if (self.fixed or self.lines) != 1 else ''}"
                 f"{' again' if self.fixed else ''}."]
        if self.check:
            parts.append(f"{self.check} {'is' if self.check == 1 else 'are'} marked CHECK.")
        else:
            parts.append("No line is marked CHECK.")
        return " ".join(parts)


CHECK_MEANING = ("CHECK means the program is not sure about that line's timing. Open the file in Aegisub and look "
                 "at those lines first: the mark is in the Actor column (\"CHECK p=0.80\" - the higher the number, "
                 "the more likely the line is off by more than a fifth of a second).")


CHECK_SHORT = ("CHECK = Kugiri is not sure about the line. Look at these first in Aegisub (Actor column, e.g. "
               "\"CHECK p=0.80\": the higher, the likelier the line is off by more than 0.2 s).")


def guide_summary(out_lines: list, splits: int, opt: Any) -> str:
    """What the Karaoke Mugen layout rules did to the file, for the details; "" if nothing."""
    from kugiri.output.ass_writer import layout_lines

    pauses = long = 0
    for ln in layout_lines(out_lines, opt):
        sung = [i for i, (_, t) in enumerate(ln.parts) if t.strip()]
        pauses += sum(1 for _, t in ln.parts[sung[0]:] if not t.strip())  # the lead-in is not a pause
        long += sum(1 for i in sung if opt.kf_min_cs and ln.parts[i][0] >= opt.kf_min_cs)
    parts = [f"{n} {one if n == 1 else many}" for n, one, many in (
        (pauses, "pause written", "pauses written"),
        (splits, "line split at a long pause", "lines split at a long pause"),
        (long, "long syllable fills gradually", "long syllables fill gradually")) if n]
    return "guide: " + ", ".join(parts) if parts else ""


def is_gpu_problem(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in GPU_WORDS)


def resolve_device(choice: str) -> tuple[str, str]:
    """'auto' | 'gpu' | 'cpu' -> ('cuda' | 'cpu', note). Raises UserError(kind='gpu') if a GPU was demanded and
    is not there."""
    if choice == "cpu":
        return "cpu", ""
    import torch

    has = torch.cuda.is_available()
    if has:
        return "cuda", ""
    if choice == "gpu":
        raise UserError("No usable graphics card was found for Torch, so the GPU cannot be used.", "gpu")
    return "cpu", "No usable graphics card found; using the CPU."


def device_name(device: str) -> str:
    """``cuda`` -> ``cuda (NVIDIA ...)``, for the details."""
    if device != "cuda":
        return device
    try:
        import torch

        return f"cuda ({torch.cuda.get_device_name(0)})"
    except Exception:
        return device


def check_job(job: Job) -> None:
    if not job.song.is_file():
        raise UserError(f"The song file was not found: {job.song}", "input")
    if not any(ln.strip() for ln in job.lyrics):
        raise UserError("The lyrics are empty. Paste the lyrics or open a .txt file.", "lyrics")
    if job.song.resolve() == job.out.resolve():
        raise UserError("The output file cannot be the song itself.", "output")
    if not job.out.parent.is_dir():
        try:
            job.out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise UserError(f"Cannot create the folder for the output file: {e}", "output") from e


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------


class _Tap:
    """Wraps the Stage A emitter to tell the window when the model starts, and to honour Cancel between windows."""

    def __init__(self, inner: Any, stage: Callable[[int], None], cancel: threading.Event):
        self._inner, self._stage, self._cancel = inner, stage, cancel

    def __getattr__(self, name: str) -> Any:  # device, vocab, blank, ...
        return getattr(self._inner, name)

    def __call__(self, wav: Any) -> Any:
        if self._cancel.is_set():
            raise Cancelled()
        self._stage(2)
        out = self._inner(wav)
        if self._cancel.is_set():
            raise Cancelled()
        return out


@dataclass
class _Last:
    """The song that was timed last, for timing single lines again."""

    job: Job
    song: Any  # TimedSong
    refiner: Path
    device: str
    notes: list[str]
    saved: tuple[Path, tuple[int, int] | None]  # the file as Kugiri wrote it


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


class Engine:
    """Loaded models, kept for the next song. One job at a time (the caller guarantees it)."""

    def __init__(self) -> None:
        self._emitter: Any = None
        self._emitter_key: tuple | None = None
        self._refine: Any = None
        self._refine_key: tuple | None = None
        self._last: _Last | None = None

    def drop_models(self) -> None:
        self._emitter = self._refine = None
        self._emitter_key = self._refine_key = None
        try:
            import gc

            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _get_emitter(self, device: str, aligner: Path) -> Any:
        key = (device, str(aligner))
        if self._emitter is None or self._emitter_key != key:
            self.drop_models()
            from kugiri.align.nextfire import NextFireEmitter

            self._emitter = NextFireEmitter(device, model_id=str(aligner))
            self._emitter_key = key
        return self._emitter

    def _get_refiner(self, device: str, path: Path) -> Any:
        key = (device, str(path))
        if self._refine is None or self._refine_key != key:
            from kugiri.output.adapter import load_refiner

            self._refine = load_refiner(path, device)
            self._refine_key = key
        return self._refine

    def run(self, job: Job, *, post: Post, cancel: threading.Event) -> Result:
        with capture_logs(post):
            return self._run(job, post, cancel)

    @property
    def last_job(self) -> Job | None:
        return self._last.job if self._last is not None else None

    def edited_since(self) -> bool:
        """Somebody else (Aegisub) has changed the file since Kugiri wrote it."""
        if self._last is None:
            return False
        path, stamp = self._last.saved
        now = _stamp(path)
        return now is not None and now != stamp

    def retime(self, hints: dict[int, float], out: Path | None = None, *, post: Post, cancel: threading.Event) -> Result:
        """Time single lines of the last song again. ``hints``: ``LineRow.line`` -> about when the line starts (ms);
        ``out``: another file to write (default: the same one). If anything goes wrong the file stays as it was."""
        with capture_logs(post):
            return self._retime(hints, out, post, cancel)

    def _retime(self, hints: dict[int, float], out: Path | None, post: Post, cancel: threading.Event) -> Result:
        from kugiri.output.retime import format_time, line_rows, retime

        last = self._last
        if last is None:
            raise UserError("There is no song to fix. Please time it first.", "retime")
        t0 = time.perf_counter()

        def log(text: str) -> None:
            post(Msg("log", {"text": text, "level": "info", "t": time.time()}))

        def progress(f: float) -> None:
            if cancel.is_set():
                raise Cancelled()
            post(Msg("bar", {"value": 0.05 + 0.9 * f, "stage": 1, "fraction": f}))

        post(Msg("stage", {"index": 1, "total": 2, "text": STAGES[3], "value": 0.05}))
        before = {r.line: r for r in line_rows(last.song)}
        try:
            song = retime(last.song, hints, self._get_refiner(last.device, last.refiner), last.device, progress)
        except Cancelled:
            raise
        except Exception as e:
            raise UserError(f"The lines could not be timed again ({type(e).__name__}: {e}). The file was not changed.",
                            "retime", traceback.format_exc()) from e
        if cancel.is_set():
            raise Cancelled()
        after = {r.line: r for r in line_rows(song)}
        for i, ms in sorted(hints.items()):
            log(f"\"{after[i].text}\": started at {format_time(before[i].start_ms)}, you said about {format_time(ms)}, now "
                f"{format_time(after[i].start_ms)}" + (" (still marked CHECK)" if after[i].check else ""))
        post(Msg("stage", {"index": 2, "total": 2, "text": STAGES[4], "value": 0.95}))
        job = replace(last.job, out=out) if out is not None else last.job
        n_check = self._write(job, song, log)
        self._last = replace(last, job=job, song=song, saved=(job.out, _stamp(job.out)))
        post(Msg("bar", {"value": 1.0, "stage": 2, "fraction": 1.0}))
        return Result(job.out, len(song.out_lines), n_check, song.refined, last.device, list(last.notes),
                      {"all_s": time.perf_counter() - t0}, bool(getattr(song.stage_a, "song_failed", False)),
                      list(after.values()), len(hints))

    @staticmethod
    def _write(job: Job, song: Any, log: Callable[..., None]) -> int:
        """Save the file; -> the number of lines marked CHECK."""
        from kugiri.output.ass_writer import KM_OFF, WriteOptions, write_ass

        opt = WriteOptions(props=replace(job.props, title=job.props.title.strip() or job.song.stem),
                           notes=[f"stage B: {'refined' if song.refined else 'not applied'}"] + list(song.notes),
                           **({} if job.km_rules else KM_OFF))
        try:
            write_ass(job.out, song.out_lines, opt)
        except OSError as e:
            raise UserError(f"Could not save {job.out}: {e}", "output") from e
        if job.km_rules:
            done = guide_summary(song.out_lines, getattr(song, "splits", 0), opt)
            if done:
                log(done)
        return sum(1 for ln in song.out_lines if ln.check)

    def _run(self, job: Job, post: Post, cancel: threading.Event) -> Result:
        self._last = None
        t0 = time.perf_counter()
        check_job(job)
        notes: list[str] = []
        stages, weights = (HARDER_STAGES, HARDER_WEIGHTS) if job.vocals else (STAGES, STAGE_WEIGHTS)
        total, saving = len(stages), len(stages) - 1
        current, began = [-1], [t0]

        def log(text: str, level: str = "info", verbose: bool = False, step: bool = False) -> None:
            post(Msg("log", {"text": str(text), "level": level, "t": time.time(), "verbose": verbose, "step": step}))

        def stage(i: int) -> None:
            if i > current[0]:  # never back: the second try listens again
                now = time.perf_counter()
                if current[0] >= 0:
                    log(f"{stages[current[0]]}: {now - began[0]:.1f} s", verbose=True)
                current[0], began[0] = i, now
                log(f"Step {i + 1} of {total}: {stages[i]}", verbose=True, step=True)
                post(Msg("stage", {"index": i + 1, "total": total, "text": stages[i],
                                   "value": stage_value(i, 0.0, weights)}))

        def progress(which: str, fraction: float) -> None:
            """Real progress of the models, from time_song: bar position and the pause point for Cancel."""
            if cancel.is_set():
                raise Cancelled()
            if which == "stage_a" and fraction >= 1.0:  # the speech model is done; the timing work begins
                stage(3)
                fraction = 0.0
            else:
                stage({"stage_a": 2, "second_try": 4}.get(which, 3))
            post(Msg("bar", {"value": stage_value(current[0], fraction, weights), "stage": current[0] + 1, "fraction": fraction}))

        log(f"Song: {job.song}", verbose=True)
        log(f"Lyrics: {len(job.lyrics)} lines; file will be saved as {job.out}", verbose=True)
        stage(0)
        device, dev_note = resolve_device(job.device)
        if dev_note:
            notes.append(dev_note)
        log(f"Device: {device_name(device)} (setting: {job.device})" + (f". {dev_note}" if dev_note else ""), verbose=True)
        log(f"Listening model: {job.aligner}", verbose=True)
        log(f"ffmpeg: {job.ffmpeg}", verbose=True)
        if cancel.is_set():
            raise Cancelled()
        emitter = self._get_emitter(device, job.aligner)
        refine_path: Path | None = job.refiner
        loaded = None
        if refine_path is not None:
            try:
                loaded = self._get_refiner(device, refine_path)
            except Exception as e:  # a broken refiner file must not stop the song
                notes.append(f"The fine-timing model could not be loaded ({type(e).__name__}: {e}); "
                             "the first stage's timing is used.")
                log(notes[-1], "warning", verbose=True)
                refine_path = None
        elif job.refiner_note:
            notes.append(job.refiner_note)
        log(f"Fine-timing model: {refine_path}" if refine_path is not None else "Fine-timing model: none", verbose=True)
        if job.vocals:
            log(f"Voice separator (for doubtful songs): {job.vocals}", verbose=True)
        stage(1)
        tap = _Tap(emitter, stage, cancel)
        from kugiri.output.time_song import time_song

        def song_log(text: str) -> None:
            log(text, "warning" if str(text).startswith("WARNING") else "info")

        try:
            song = time_song(job.song, list(job.lyrics), refine_model=refine_path, device=device,
                             ffmpeg=job.ffmpeg, emitter=tap, refine_loaded=loaded, log=song_log, progress=progress,
                             km_rules=job.km_rules, readings=job.readings, vocals_model=job.vocals)
        except Cancelled:
            raise
        except FileNotFoundError as e:
            raise UserError(f"ffmpeg was not found ({e}).", "ffmpeg") from e
        except RuntimeError as e:
            if "ffmpeg failed" in str(e):
                raise UserError("ffmpeg could not read this file. Is it an audio or video file?", "audio", str(e)) from e
            raise
        except ValueError as e:
            raise UserError("The lyrics contain nothing that can be sung.", "lyrics", str(e)) from e
        stage(3)
        post(Msg("bar", {"value": stage_value(current[0], 1.0, weights), "stage": current[0] + 1, "fraction": 1.0}))
        a = song.stage_a
        if a.failed:
            err = str(a.error or "")
            if device == "cuda" and is_gpu_problem(err):
                raise UserError(
                    "The graphics card ran out of memory or could not be used for this song. "
                    "The CPU can do the same work, only more slowly.", "gpu", err)
            raise UserError(f"The song could not be timed: {err or 'unknown error'}", "align", err)
        for n in song.notes:
            if n.startswith("Stage B"):
                n = ("Fine timing could not run" + (" (the graphics card ran out of memory)" if is_gpu_problem(n) else "")
                     + "; the first stage's timing was used. " + n)
            elif n.startswith("Second try"):
                n = "The second try with the voice alone did not work, so the first answer was used. " + n
            notes.append(n)
        if cancel.is_set():
            raise Cancelled()
        stage(saving)
        n_check = self._write(job, song, log)
        log(f"{len(song.out_lines)} lines, {n_check} marked CHECK; saved {job.out}", verbose=True)
        post(Msg("bar", {"value": 1.0, "stage": total, "fraction": 1.0}))
        log(f"{stages[saving]}: {time.perf_counter() - began[0]:.1f} s; everything took {time.perf_counter() - t0:.1f} s",
            verbose=True)
        mismatch = bool(getattr(a, "song_failed", False))
        if mismatch:
            notes.append("The lyrics do not seem to match this song, so every line is marked CHECK. "
                         "Is it the right song and the right lyrics?")
        if not song.refined and not any("ine timing" in n or "fine-timing" in n for n in notes):
            notes.append("Fine timing was not applied, so the timing is less precise.")
        rows: list[Any] = []
        from kugiri.output.retime import can_retime, line_rows

        if refine_path is not None and can_retime(song):
            rows = line_rows(song)
            self._last = _Last(job, song, refine_path, device, notes, (job.out, _stamp(job.out)))
        return Result(job.out, len(song.out_lines), n_check, song.refined, device, notes,
                      {**song.seconds, "all_s": time.perf_counter() - t0}, mismatch, rows)
