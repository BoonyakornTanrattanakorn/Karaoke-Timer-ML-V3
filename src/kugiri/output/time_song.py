"""End to end: audio + plain lyrics -> Aegisub ``.ass`` (Stage A -> Stage B -> Stage C).

    uv run python -m kugiri.output.time_song --audio song.mp3 --lyrics lyrics.txt --out song.ass
    uv run python -m kugiri.output.time_song --audio song.flac --lyrics l.txt --out s.ass --no-refine --device cpu

``lyrics.txt``: one lyric line per text line (romaji; kana where ``kugiri.data.mora`` handles it; UPPER-CASE
words are kept whole as English). Blank lines are ignored. The lyrics are split to KM-style syllables
(:mod:`kugiri.output.syllabify`), the audio is decoded with ffmpeg, Stage A (NextFire, robust mode: no
reference times exist here) times every syllable, Stage B (``--refine-model``, default
``data/refine/joint_v3_avg/model.pt``) moves the boundaries, and :mod:`kugiri.output.ass_writer` writes the file.

Lines that Stage A flags as probably wrong get ``CHECK p=0.xx`` in the Actor column (p = estimated chance that
some onset is > 200 ms off, see :mod:`kugiri.align.flags`). On the 25 pilot test songs this marks 21% of the
lines and catches 70% of the lines with such an onset. ``--check-conf X`` marks lines by median CTC confidence
below X instead (``CHECK c=0.xx``). A song that looks like a total failure has every line marked.

Never crashes on a model problem: if Stage A fails the whole song gets even spacing and every line is marked;
if Stage B cannot run (see ``adapter.RefineUnavailable``) the Stage A times are written and a warning printed.

The file is laid out by the Karaoke Mugen timing guide (see :mod:`kugiri.output.ass_writer`; ``--no-km-rules``
switches it off). Pauses inside a line come from the model's own syllable ends, which are only good after Stage B:
with Stage A alone a syllable runs to the next one's start.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.config import DATA_DIR
from kugiri.output import syllabify as SY
from kugiri.output.ass_writer import (DEFAULT_LINE_STYLE, KM_OFF, LINE_KINDS, OutLine, OutSyl, WriteOptions,
                                      add_prop_arguments, km_lines, props_from_args, write_ass)
from kugiri.types import Line, Syllable

DEFAULT_REFINE_MODEL = DATA_DIR / "refine" / "joint_v3_avg" / "model.pt"
DEFAULT_CHECK_CONF = 0.45  # used only when the aligner gives no line flags


@dataclass
class Layout:
    """How timed syllables become the lines of the file (the settings of one :func:`time_song` call)."""

    check_conf: float | None = None
    all_check: str = ""
    km_rules: bool = True
    options: WriteOptions | None = None

    def lyric_lines(self, units: list[list[SY.Unit]], lines: list[Line], res: Any, refined: bool) -> list[OutLine]:
        """One line per line of the lyrics, before long pauses split any."""
        out = to_out_lines(lines, res, self.check_conf, self.all_check, model_ends=self.km_rules and refined)
        return show_text(out, units) if len(out) == len(units) else out

    def written(self, lyric_lines: list[OutLine]) -> list[OutLine]:
        return km_lines(lyric_lines, self.options) if self.km_rules else lyric_lines


@dataclass
class TimedSong:
    units: list[list[SY.Unit]]
    lines: list[Line]  # text-only lines handed to the aligner (times are all 0)
    stage_a: Any  # AlignResult
    final: Any  # AlignResult after Stage B (or Stage A if refinement was skipped / unavailable)
    out_lines: list[OutLine]
    refined: bool = False
    notes: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    splits: int = 0  # lines added by splitting at long pauses
    layout: Layout = field(default_factory=Layout)
    inputs: Any = None  # adapter.StageAOutput with the model's inputs, for timing lines again (kugiri.output.retime)


def read_lyrics(path: str | Path) -> list[str]:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig") if raw.startswith(b"\xef\xbb\xbf") else None
    if text is None:
        for enc in ("utf-8", "cp932"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
    return (text or raw.decode("latin-1")).splitlines()


def make_lines(units: list[list[SY.Unit]]) -> list[Line]:
    """Syllable units -> text-only :class:`Line` objects (all times 0; the aligners ignore them). They hold what is
    sung (``Unit.say``), which is not always what is shown."""
    def sung(u: SY.Unit) -> str:
        return u.say + u.text[len(u.text.rstrip()):] if u.say else u.text

    return [Line(i, 0, 0, DEFAULT_LINE_STYLE, "", [Syllable(sung(u), 0, 0) for u in us]) for i, us in enumerate(units)]


def show_text(out_lines: list[OutLine], units: list[list[SY.Unit]]) -> list[OutLine]:
    """Timed sung syllables (one per unit) -> what is shown: a unit without text of its own lengthens the one before."""
    out = []
    for ln, us in zip(out_lines, units):
        if not any(u.say for u in us) or len(us) != len(ln.syllables):
            out.append(ln)
            continue
        syl: list[OutSyl] = []
        for s, u in zip(ln.syllables, us):
            if syl and not u.text.strip():
                syl[-1] = replace(syl[-1], text=syl[-1].text + u.text, end_ms=max(syl[-1].end_ms, s.end_ms))
            else:
                syl.append(replace(s, text=u.text))
        out.append(replace(ln, syllables=syl))
    return out


def line_confidences(lines: list[Line], res: Any) -> dict[int, tuple[float, bool]]:
    """line_id -> (median CTC confidence, any syllable flagged)."""
    by: dict[int, list[Any]] = {}
    for h in res.hyps:
        by.setdefault(h.line_id, []).append(h)
    return {lid: (float(np.median([h.conf for h in hs])), any(h.flagged for h in hs)) for lid, hs in by.items()}


def line_check(line_id: int, res: Any, conf: dict[int, tuple[float, bool]], infos: dict[int, Any],
               check_conf: float | None) -> str:
    """Review marker of one line ("" = none): the aligner's line flag, or the median confidence when
    ``check_conf`` is given or the aligner has no scored line flags."""
    fallback = any(h.line_id == line_id and h.reason == "fallback" for h in res.hyps)
    tail = " fallback" if fallback else ""
    li = infos.get(line_id)
    if check_conf is None and li is not None and li.score == li.score:  # nan = not scored
        return f"CHECK p={li.score:.2f}{tail}" if li.flagged or fallback else ""
    c, _ = conf.get(line_id, (0.0, True))
    return f"CHECK c={c:.2f}{tail}" if fallback or c < (DEFAULT_CHECK_CONF if check_conf is None else check_conf) else ""


def to_out_lines(lines: list[Line], res: Any, check_conf: float | None = None,
                 all_check: str = "", model_ends: bool = False) -> list[OutLine]:
    """Hypotheses -> writer lines. Ends follow the karaoke convention (a syllable ends where the next one in
    its line starts; the last one keeps the model's end). ``model_ends=True`` keeps every syllable's own end,
    so the writer can put the pauses in; only for refined times (the ends of Stage A are far too early). Not
    inside a word next to a syllable the model is unsure of: there a long "pause" is mostly a misplaced syllable
    (right 2 times in 8 on validation songs, against 9 in 10 elsewhere)."""
    from kugiri.align.common import snap_ends

    ends = snap_ends(lines, res.hyps)
    if model_ends:
        for i, (h, n) in enumerate(zip(res.hyps, [*res.hyps[1:], None])):
            inside = n is not None and n.line_id == h.line_id and h.text == h.text.rstrip()
            if not (inside and (h.flagged or n.flagged)):
                ends[i] = h.end_ms
    conf = line_confidences(lines, res)
    infos = {li.line_id: li for li in res.line_info}
    by: dict[int, list[OutSyl]] = {}
    for h, e in zip(res.hyps, ends):
        by.setdefault(h.line_id, []).append(OutSyl(h.text, int(h.start_ms), int(e)))
    out = []
    for ln in lines:
        syl = by.get(ln.line_id)
        if not syl:
            continue
        out.append(OutLine(syl, all_check or line_check(ln.line_id, res, conf, infos, check_conf)))
    return out


def time_song(
    audio: str | Path,
    lyrics: list[str],
    *,
    refine_model: str | Path | None = DEFAULT_REFINE_MODEL,
    device: str | None = None,
    ffmpeg: str | Path | None = None,
    syllabify: dict | None = None,
    check_conf: float | None = None,
    workdir: str | Path | None = None,
    emitter: Any = None,
    refine_loaded: Any = None,
    log=print,
    progress: Callable[[str, float], None] | None = None,
    km_rules: bool = True,
    write_options: WriteOptions | None = None,
    readings: dict[str, str] | None = None,
    vocals_model: str | Path | None = None,
) -> TimedSong:
    """Lyrics lines + audio file -> :class:`TimedSong`. ``refine_model=None`` skips Stage B.

    ``log(text)`` gets one line per step. ``progress(stage, fraction)`` (``stage`` is ``"stage_a"``, ``"stage_b"`` or
    ``"second_try"``, ``fraction`` 0..1) reports how much of the model's work is done, where that is known (Stage A: the share of the
    audio the speech model has covered; Stage B: the share of its batches). It changes no result.

    ``km_rules``: ``out_lines`` follow the Karaoke Mugen guide (pauses inside lines, lines split at long pauses,
    CHECK on syllables without length) and English words are cut into syllables; write them with the writer's defaults, or with ``KM_OFF`` if False.
    ``write_options`` are the options the file will be written with, if not the defaults.
    ``readings``: words that are shown in English but sung the Japanese way, ``{"BED": "beddo"}``: they are timed by
    what is sung.
    ``vocals_model``: the file of the separator (:mod:`kugiri.output.vocals`). With it, a song with many doubtful lines
    is listened to once more without the instruments (:mod:`kugiri.output.second_try`; needs the joint model)."""
    from kugiri.output import adapter

    t0 = time.perf_counter()
    units = SY.split_lyrics(lyrics, **({} if km_rules else {"english": "whole"}) | {"readings": readings} | (syllabify or {}))
    if not units:
        raise ValueError("the lyrics contain no sung text")
    lines = make_lines(units)
    log(f"lyrics: {len(units)} lines, {sum(len(u) for u in units)} syllables")
    tm: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="kugiri_", dir=workdir) as td:
        t = time.perf_counter()
        wav = adapter.decode_audio(audio, Path(td) / "audio.wav", ffmpeg=ffmpeg)
        tm["decode_s"] = time.perf_counter() - t
        t = time.perf_counter()
        on_a = (lambda f: progress("stage_a", f)) if progress else None
        sa = adapter.run_stage_a(wav, lines, device=device, emitter=emitter, kid=Path(audio).stem, progress=on_a)
        tm["stage_a_s"] = time.perf_counter() - t
        res_a = sa.result
        log(f"audio length {res_a.audio_dur_s:.1f} s"
            + (f" (listened to in {res_a.chunk_s:.0f} s windows)" if getattr(res_a, "chunk_s", 0) else ""))
        notes: list[str] = []
        if res_a.failed:
            notes.append(f"Stage A failed ({res_a.error}); even spacing, every line marked")
        elif res_a.song_failed:
            notes.append(f"the lyrics do not seem to match the audio (confidence {res_a.song_conf:.2f}); every line marked")
        final, refined = res_a, False
        if refine_model is not None and not res_a.failed:
            t = time.perf_counter()
            on_b = (lambda f: progress("stage_b", f)) if progress else None
            try:
                final = adapter.refine_hypotheses(refine_model, wav, lines, sa, device=device, loaded=refine_loaded,
                                                  progress=on_b)
                refined = True
            except adapter.RefineUnavailable as e:
                notes.append(f"Stage B skipped: {e}")
            except Exception as e:  # never lose the song because of the refiner
                notes.append(f"Stage B failed ({type(e).__name__}: {e}); Stage A times kept")
            tm["stage_b_s"] = time.perf_counter() - t
        if vocals_model is not None and refined and getattr(sa, "mel", None) is not None:
            from kugiri.output import second_try as ST

            if ST.worth_it(final):
                t = time.perf_counter()
                on_c = (lambda f: progress("second_try", f)) if progress else None
                log(f"{ST.doubted_share(final):.0%} of the lines are doubtful: listening again to the voice alone")
                try:
                    final, sa, changed = ST.try_harder(wav, lines, sa, final, vocals_model, refine_model, device=device,
                                                       loaded=refine_loaded, progress=on_c)
                    log(f"second try: {changed} of {len(units)} lines changed")
                except Exception as e:  # the first answer is still good
                    notes.append(f"Second try failed ({type(e).__name__}: {e}); the first answer was kept")
                tm["second_try_s"] = time.perf_counter() - t
    all_check = "CHECK stage A failed" if res_a.failed else "CHECK song mismatch" if res_a.song_failed else ""
    layout = Layout(check_conf, all_check, km_rules, write_options)
    whole = layout.lyric_lines(units, lines, final, refined)
    out_lines = layout.written(whole)
    tm["total_s"] = time.perf_counter() - t0
    for n in notes:
        log(f"WARNING: {n}")
    keep = replace(sa, emitter=None) if refined and getattr(sa, "mel", None) is not None else None
    return TimedSong(units, lines, res_a, final, out_lines, refined, notes, tm, len(out_lines) - len(whole), layout, keep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, type=Path)
    ap.add_argument("--lyrics", required=True, type=Path, help="plain text, one lyric line per line")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--refine-model", type=Path, default=DEFAULT_REFINE_MODEL, help="Stage B model.pt")
    ap.add_argument("--no-refine", action="store_true", help="Stage A only")
    ap.add_argument("--vocals-model", type=Path, default=None,
                    help="MelBandRoformer.ckpt: listen again to the voice alone if many lines are doubtful")
    ap.add_argument("--device", default=None, help="cpu | cuda (default: cuda if available)")
    ap.add_argument("--ffmpeg", type=Path, default=None)
    ap.add_argument("--check-conf", type=float, default=None,
                    help="mark lines whose median Stage A confidence is below this (default: the aligner's line flags)")
    ap.add_argument("--syllables", choices=("km", "mora"), default="km",
                    help="km: KM-like grouping (default, best agreement with the references); "
                         "mora: every mora its own syllable")
    ap.add_argument("--lead-in-ms", type=int, default=0, help="start each line this long before its first syllable")
    ap.add_argument("--lead-out-ms", type=int, default=0)
    ap.add_argument("--gap-min-ms", type=int, default=300, help="pauses at least this long become empty \\k syllables")
    ap.add_argument("--min-syl-cs", type=int, default=0, help="minimum syllable duration in cs (1 avoids \\k0 but moves times)")
    ap.add_argument("--line-kind", choices=LINE_KINDS, default="km",
                    help="km (default): the template, the karaoke Comments and the fx Dialogues made from them, as "
                         "Aegisub would have it, so a player shows the lines; comment: karaoke Comments only; "
                         "dialogue: Dialogue events only")
    ap.add_argument("--dialogue", action="store_true", help="same as --line-kind dialogue")
    ap.add_argument("--no-km-rules", action="store_true",
                    help="do not lay the file out by the Karaoke Mugen guide (timed pauses, \\kf, split lines)")
    add_prop_arguments(ap)
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    syl_kw = {} if a.syllables == "km" else {"n_mode": "separate", "q_mode": "separate", "merge": frozenset()}
    opt = WriteOptions(gap_min_ms=a.gap_min_ms, min_syl_cs=a.min_syl_cs, lead_in_ms=a.lead_in_ms, lead_out_ms=a.lead_out_ms,
                       line_kind="dialogue" if a.dialogue else a.line_kind, props=props_from_args(a, a.audio.stem),
                       **(KM_OFF if a.no_km_rules else {}))
    song = time_song(a.audio, read_lyrics(a.lyrics), refine_model=None if a.no_refine else a.refine_model,
                     device=a.device, ffmpeg=a.ffmpeg, syllabify=syl_kw, check_conf=a.check_conf,
                     km_rules=not a.no_km_rules, write_options=opt, vocals_model=a.vocals_model)
    opt.notes = [f"stage B: {'refined' if song.refined else 'not applied'}"] + song.notes
    write_ass(a.out, song.out_lines, opt)
    n_check = sum(1 for ln in song.out_lines if ln.check)
    print(f"wrote {a.out}: {len(song.out_lines)} lines, {n_check} marked CHECK, "
          f"{'refined' if song.refined else 'Stage A only'} "
          f"({', '.join(f'{k} {v:.1f}' for k, v in song.seconds.items())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
