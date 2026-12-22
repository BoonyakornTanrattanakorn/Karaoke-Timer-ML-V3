"""Time single lines again from a rough start time given by the user ("this line starts at about 1:23").

The joint model only looks a few seconds around the place where Stage A put a line. If that place is wrong, the model
cannot find the line. So the line is first put where the user says, with its syllables spaced as they are now, and the
model runs once more on the inputs kept from the first run (:attr:`TimedSong.inputs`: no audio, no speech model, so it
takes about a second). Only the lines with a hint get new times.

Simulated on lines that were over 500 ms off (``docs/findings.md``, "A rough hint from the user"): a hint half a second
off is as good as one 0.2 s off. Lines that are already right get worse from a hint, so only wrong lines should get one.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.output.time_song import TimedSong

STEP_MS = (120.0, 500.0)  # a syllable of the moved line starts this long after the one before (its time now, clipped)
LAST_MS = 300.0


@dataclass
class LineRow:
    """One line of the lyrics as it is timed now, for a list the user picks from."""

    line: int  # position in the lyrics handed to time_song; the key of a hint
    text: str
    start_ms: int
    end_ms: int
    check: str = ""


def can_retime(song: Any) -> bool:
    return getattr(song, "inputs", None) is not None


def line_rows(song: TimedSong) -> list[LineRow]:
    out = []
    lines = song.layout.lyric_lines(song.units, song.lines, song.final, song.refined)
    for i, ln in enumerate(lines):
        check = next((w.check for w in song.layout.written([ln]) if w.check), "")
        out.append(LineRow(i, "".join(s.text for s in ln.syllables).strip(), ln.syllables[0].start_ms,
                           ln.syllables[-1].end_ms, check))
    return out


def parse_time(text: str) -> float | None:
    """``1:23.4``, ``83.4``, ``0:01:23.45`` (as Aegisub shows it) -> ms; None if it is not a time."""
    m = re.fullmatch(r"\s*(?:(?:(\d+):)?(\d+):)?(\d+(?:[.,]\d*)?)\s*", text)
    if not m:
        return None
    h, mi, s = int(m[1] or 0), int(m[2] or 0), float(m[3].replace(",", "."))
    if (m[2] and s >= 60) or (m[1] and mi >= 60):
        return None
    return ((h * 60 + mi) * 60 + s) * 1000.0


def format_time(ms: float) -> str:
    ds = max(0, int(round(ms / 100.0)))
    return f"{ds // 600}:{ds // 10 % 60:02d}.{ds % 10}"


def move_lines(res: Any, now: Any, hints: dict[int, float]) -> Any:
    """Copy of ``res`` (Stage A's ``AlignResult``) with the hinted lines (line_id -> start in ms) put at their hint."""
    at: dict[int, list[int]] = {}
    for i, h in enumerate(res.hyps):
        at.setdefault(h.line_id, []).append(i)
    hyps = list(res.hyps)
    for lid, start in hints.items():
        idx = at[lid]
        step = np.clip(np.diff([now.hyps[i].start_ms for i in idx]), *STEP_MS)
        x = max(0.0, float(start)) + np.r_[0.0, np.cumsum(step)]
        for i, a, b in zip(idx, x, [*x[1:], x[-1] + LAST_MS]):
            hyps[i] = replace(hyps[i], start_ms=int(round(a)), end_ms=int(round(b)))
    return replace(res, hyps=hyps)


def retime(song: TimedSong, hints: dict[int, float], loaded: Any, device: str,
           progress: Callable[[float], None] | None = None) -> TimedSong:
    """``hints``: position of the line in the lyrics -> about when it starts (ms). ``loaded``: ``(model, checkpoint)``
    of the joint model. -> a new :class:`TimedSong`; ``song`` is not changed. The hints stay in its ``inputs``, so a
    second round builds on the first."""
    from kugiri.output import adapter

    if not can_retime(song):
        raise ValueError("this song was timed without the fine-timing model, so its lines cannot be timed again")
    ids = {song.lines[i].line_id: ms for i, ms in hints.items()}
    inputs = replace(song.inputs, result=move_lines(song.inputs.result, song.final, ids))
    new = adapter.refine_hypotheses(Path(), Path(), song.lines, inputs, device=device, loaded=loaded, progress=progress)
    hyps = [n if n.line_id in ids else o for n, o in zip(new.hyps, song.final.hyps)]
    infos = {li.line_id: li for li in new.line_info}
    final = replace(song.final, hyps=hyps,
                    line_info=[infos[li.line_id] if li.line_id in ids else li for li in song.final.line_info])
    whole = song.layout.lyric_lines(song.units, song.lines, final, song.refined)
    out = song.layout.written(whole)
    return replace(song, final=final, out_lines=out, splits=len(out) - len(whole), inputs=inputs)
