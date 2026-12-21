"""The work itself, off the window's thread.

* :class:`Background` runs one function on a thread and reports through a ``queue.Queue`` of :class:`Msg`
  (the window polls it from its own thread, so tkinter is only ever touched by the main thread).
* :class:`Engine` holds the loaded models between songs and runs one :class:`Job`: decode -> Stage A -> Stage B
  -> ``.ass``, by calling :func:`kugiri.output.time_song.time_song` (timing behaviour is not touched here).
* Cancel is a ``threading.Event``. It is looked at between the model's steps (a step in progress finishes), by
  raising :class:`~kugiri.app.errors.Cancelled`, which the timing code's ``except Exception`` does not swallow.

The same code serves the window and the headless command.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kugiri.app.errors import Cancelled, UserError

STAGES = ("Starting up", "Reading the song", "Listening to the song", "Working out the timing", "Saving the file")
GPU_WORDS = ("cuda", "out of memory", "cublas", "cudnn", "no kernel image", "nvidia", "device-side assert", "hip error")


@dataclass
class Msg:
    kind: str  # stage | progress | log | done | failed | cancelled
    data: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, k: str) -> Any:
        return self.data[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.data.get(k, default)


Post = Callable[[Msg], None]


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

    def summary(self) -> str:
        parts = [f"Timed {self.lines} line{'s' if self.lines != 1 else ''}."]
        if self.check:
            parts.append(f"{self.check} {'is' if self.check == 1 else 'are'} marked CHECK.")
        else:
            parts.append("No line is marked CHECK.")
        return " ".join(parts)


CHECK_MEANING = ("CHECK means the program is not sure about that line's timing. Open the file in Aegisub and look "
                 "at those lines first: the mark is in the Actor column (\"CHECK p=0.80\" - the higher the number, "
                 "the more likely the line is off by more than a fifth of a second).")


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
    """Wraps the Stage A emitter to tell the window when the model starts and stops, and to honour Cancel."""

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
        self._stage(3)
        return out


class Engine:
    """Loaded models, kept for the next song. One job at a time (the caller guarantees it)."""

    def __init__(self) -> None:
        self._emitter: Any = None
        self._emitter_key: tuple | None = None
        self._refine: Any = None
        self._refine_key: tuple | None = None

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
        t0 = time.perf_counter()
        check_job(job)
        notes: list[str] = []
        total = len(STAGES)
        current = [-1]

        def stage(i: int) -> None:
            if i != current[0]:
                current[0] = i
                post(Msg("stage", {"index": i + 1, "total": total, "text": STAGES[i]}))

        def log(text: str) -> None:
            post(Msg("log", {"text": str(text)}))

        stage(0)
        device, dev_note = resolve_device(job.device)
        if dev_note:
            notes.append(dev_note)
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
                refine_path = None
        elif job.refiner_note:
            notes.append(job.refiner_note)
        stage(1)
        tap = _Tap(emitter, stage, cancel)
        from kugiri.output.time_song import time_song

        try:
            song = time_song(job.song, list(job.lyrics), refine_model=refine_path, device=device,
                             ffmpeg=job.ffmpeg, emitter=tap, refine_loaded=loaded, log=log)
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
            notes.append(n)
        if cancel.is_set():
            raise Cancelled()
        stage(4)
        from kugiri.output.ass_writer import WriteOptions, write_ass

        opt = WriteOptions(title=job.song.stem, notes=[f"stage B: {'refined' if song.refined else 'not applied'}"]
                           + list(song.notes))
        try:
            write_ass(job.out, song.out_lines, opt)
        except OSError as e:
            raise UserError(f"Could not save {job.out}: {e}", "output") from e
        n_check = sum(1 for ln in song.out_lines if ln.check)
        mismatch = bool(getattr(a, "song_failed", False))
        if mismatch:
            notes.append("The lyrics do not seem to match this song, so every line is marked CHECK. "
                         "Is it the right song and the right lyrics?")
        if not song.refined and not any("ine timing" in n or "fine-timing" in n for n in notes):
            notes.append("Fine timing was not applied, so the timing is less precise.")
        return Result(job.out, len(song.out_lines), n_check, song.refined, device, notes,
                      {**song.seconds, "all_s": time.perf_counter() - t0}, mismatch)
