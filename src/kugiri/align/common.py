"""Aligner-agnostic hypothesis container, JSON I/O and conversion to scoring units.

One hypothesis entry per NON-GAP syllable of the KM .ass, in order (exactly the sequence
``kugiri.eval.metrics.units_from_lines`` produces), so it scores 1:1 against the reference.
Times are integer ms from the start of the audio. ``end_ms`` is the model's raw token end;
``snap_ends`` applies the karaoke convention (end = start of the next syllable) used by yohane.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kugiri.eval.metrics import TimedUnit
from kugiri.types import Line


@dataclass
class SylHyp:
    line_id: int
    syl_index: int  # index into Line.syllables
    text: str
    start_ms: int
    end_ms: int  # raw token end (see module docstring)
    flagged: bool = False  # fallback / interpolated / unalignable: needs human review
    conf: float = 0.0  # mean CTC token probability over the syllable's tokens (0 if none)
    reason: str = ""  # "", "empty" (no alignable letters), "fallback" (even spacing)


@dataclass
class AlignResult:
    kid: str = ""
    mode: str = ""
    audio_source: str = ""
    model: str = ""
    device: str = ""
    audio_dur_s: float = 0.0
    n_frames: int = 0
    frame_ms: float = 0.0
    elapsed_s: float = 0.0  # wall seconds for the whole align_song call
    emission_s: float = 0.0  # of which: audio load + model forward
    peak_rss_mb: float = 0.0
    peak_vram_mb: float = 0.0  # torch.cuda max allocated during the call (0 on CPU)
    chunk_s: float = 0.0  # emission window actually used (0 = whole song in one pass)
    failed: bool = False  # whole-song fallback was used
    error: str = ""
    n_fallback_lines: int = 0
    uses_reference_times: bool = False
    hyps: list[SylHyp] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        by_line: dict[int, list[dict]] = {}
        for h in d.pop("hyps"):
            by_line.setdefault(h["line_id"], []).append(h)
        d["lines"] = [{"line_id": k, "syllables": v} for k, v in by_line.items()]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "AlignResult":
        d = dict(d)
        lines = d.pop("lines", [])
        res = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__ and k != "hyps"})
        for ln in lines:
            res.hyps.extend(SylHyp(**s) for s in ln["syllables"])
        return res


def save_result(res: AlignResult, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(res.to_json(), ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)  # atomic: a half-written file never counts as "done"


def load_result(path: str | Path) -> AlignResult:
    return AlignResult.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def nongap_index(lines: list[Line]) -> list[tuple[int, int]]:
    """(line list position, syllable index) of every non-gap syllable, in scoring order."""
    return [(li, si) for li, ln in enumerate(lines) for si, s in enumerate(ln.syllables) if not s.is_gap]


def snap_ends(lines: list[Line], hyps: list[SylHyp]) -> list[int]:
    """Karaoke-style ends: a syllable ends where the next one in its line starts, unless a gap
    syllable follows (real pause) or it is the last one of the line (raw token end kept)."""
    ends = [h.end_ms for h in hyps]
    pos = {(h.line_id, h.syl_index): k for k, h in enumerate(hyps)}
    for ln in lines:
        for si, s in enumerate(ln.syllables):
            k = pos.get((ln.line_id, si))
            if k is None or si + 1 >= len(ln.syllables):
                continue
            nk = pos.get((ln.line_id, si + 1))  # None if the next syllable is a gap
            if nk is not None:
                ends[k] = max(hyps[k].start_ms, hyps[nk].start_ms)
    return ends


def to_units(lines: list[Line], res: AlignResult, snap: bool = True) -> list[TimedUnit]:
    """Hypothesis -> TimedUnits aligned with ``units_from_lines(lines)``. ValueError on mismatch."""
    expected = nongap_index(lines)
    if len(expected) != len(res.hyps):
        raise ValueError(f"{len(res.hyps)} hypotheses for {len(expected)} non-gap syllables")
    ends = snap_ends(lines, res.hyps) if snap else [h.end_ms for h in res.hyps]
    return [TimedUnit(h.start_ms, e, h.line_id, h.flagged) for h, e in zip(res.hyps, ends)]
