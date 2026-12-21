"""Per-syllable token-class information used as conditioning for the refiner (Stage B).

Timing of a boundary depends on the *kind of sound* on both sides (a plosive burst, a fricative
noise onset, a nasal, a vowel after a vowel is hard to see, ...), not on the exact mora. So every
syllable is reduced to a few small classes from its phonetic mora (``kugiri.data.mora``):

* onset class   of its first mora (``V`` vowel, ``K`` k-row, ``S`` s/sh, ``T`` t/ch/ts, ``N`` moraic n,
  ``Q`` sokuon, ``E`` English, ...)
* nucleus class of its last mora (``a i u e o``, ``N``, ``Q``, ``E``, ``U``)
* ``n_mora`` (0..4): syllables with several mora are held / long
* context specials for neighbours: ``START`` (first in line), ``GAP`` (a timed pause is next to it),
  ``NONE`` (nothing follows).

Gap hint. KM files carry timed pauses (gap syllables) inside lines; plain lyrics do not. With
``gap_hint=True`` (the pilot v0 behaviour) the structure exposes them: ``GAP`` neighbour classes and
``end_kind == 1`` only for ends that a gap follows. With ``gap_hint=False`` nothing about gaps is
visible: neighbours are the adjacent *sung* syllables, every end that is not a line end has
``end_kind == 1`` ("inner end"), and the reference gaps only decide which inner ends have a trustworthy
training target (``real_end``). Line structure (which syllable ends a line) is part of the lyrics and
stays visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kugiri.data.mora import line_to_mora
from kugiri.types import Line

CLASSES: list[str] = [
    "PAD", "V", "K", "G", "S", "Z", "T", "D", "NA", "H", "B", "P", "M", "Y", "R", "W", "N", "Q", "E", "U",
    "a", "i", "u", "e", "o", "START", "GAP", "NONE",
]
CLS: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
N_CLASSES = len(CLASSES)
N_FIELDS = 5  # first onset class, last nucleus class, previous nucleus, next onset, n_mora

_ONSET_RULES: list[tuple[tuple[str, ...], str]] = [
    (("k",), "K"), (("g",), "G"), (("s",), "S"), (("z", "j"), "Z"), (("t", "ch"), "T"), (("d",), "D"),
    (("n",), "NA"), (("h", "f"), "H"), (("b",), "B"), (("p",), "P"), (("m",), "M"), (("y",), "Y"),
    (("r",), "R"), (("w",), "W"),
]


def onset_class(tok: str) -> str:
    if not tok:
        return "U"
    if tok == "N":
        return "N"
    if tok == "Q":
        return "Q"
    if tok[0] in "aiueo":
        return "V"
    for prefixes, c in _ONSET_RULES:
        if tok.startswith(prefixes):
            return c
    return "U"


def nucleus_class(tok: str) -> str:
    if not tok:
        return "U"
    if tok in ("N", "Q"):
        return tok
    return tok[-1] if tok[-1] in "aiueo" else "U"


@dataclass
class SylInfo:
    onset: str  # onset class of the first mora
    nucleus: str  # nucleus class of the last mora
    n_mora: int  # 0..4


def syllable_infos(line: Line) -> dict[int, SylInfo]:
    """Syllable index -> info for every non-gap syllable of the line. Never raises."""
    try:
        groups = {g.syllable_index: g for g in line_to_mora(line)}
    except Exception:
        groups = {}
    out: dict[int, SylInfo] = {}
    for si, s in enumerate(line.syllables):
        if s.is_gap:
            continue
        g = groups.get(si)
        if g is None or not g.ok:
            out[si] = SylInfo("U", "U", 0)
        elif g.english is not None or not g.mora:
            out[si] = SylInfo("E", "E", 0)
        else:
            out[si] = SylInfo(onset_class(g.mora[0]), nucleus_class(g.mora[-1]), min(4, len(g.mora)))
    return out


@dataclass
class UnitStruct:
    """Structure of the non-gap syllables of one song, aligned with ``units_from_lines``.

    ``end_kind`` is 0 for an unscored end (KM end = next start), 1 for an end followed by a gap
    syllable, 2 for the last syllable of a line (the two offset-scored kinds of the metrics). Without
    the gap hint it is 1 for every inner end and 2 for line ends (never 0), and ``real_end`` marks the
    ends whose KM time is a real offset (a gap follows, or last in line): only those are training targets.
    ``cls`` is ``[n_units, N_FIELDS]`` int class ids (see module docstring).
    """

    line_pos: np.ndarray  # [n] position of the unit's line in ``lines``
    syl_index: np.ndarray  # [n] index into Line.syllables
    end_kind: np.ndarray  # [n] 0/1/2
    first_in_line: np.ndarray  # [n] bool
    cls: np.ndarray  # [n, N_FIELDS]
    ref_start: np.ndarray  # [n] KM start ms
    ref_end: np.ndarray  # [n] KM end ms
    real_end: np.ndarray = None  # type: ignore[assignment]  # [n] bool: KM end is a real offset
    gap_hint: bool = True

    def __post_init__(self) -> None:
        if self.real_end is None:
            self.real_end = self.end_kind > 0

    def __len__(self) -> int:
        return len(self.line_pos)


def unit_structure(lines: list[Line], gap_hint: bool = True) -> UnitStruct:
    rows: list[tuple] = []
    for li, ln in enumerate(lines):
        info = syllable_infos(ln)
        syls = ln.syllables
        idx = [si for si, s in enumerate(syls) if not s.is_gap]
        for k, si in enumerate(idx):
            cur = info[si]
            last = k == len(idx) - 1
            if gap_hint:
                # previous
                if si == 0:
                    prev = "START"
                elif syls[si - 1].is_gap:
                    prev = "GAP"
                else:
                    prev = info[si - 1].nucleus
                # next
                if si + 1 >= len(syls):
                    nxt, ek = "NONE", 2
                elif syls[si + 1].is_gap:
                    nxt, ek = "GAP", 1
                else:
                    nxt, ek = info[si + 1].onset, 0
                # the very last non-gap syllable of the line counts as line end even if trailing gaps follow
                if last:
                    ek = 2
                    nxt = "NONE" if all(s.is_gap for s in syls[si + 1:]) else nxt
                real = ek > 0
            else:  # neighbours are the adjacent SUNG syllables; gaps are invisible
                prev = "START" if k == 0 else info[idx[k - 1]].nucleus
                nxt = "NONE" if last else info[idx[k + 1]].onset
                ek = 2 if last else 1
                real = last or syls[si + 1].is_gap  # label-side only: is the KM end a real offset?
            rows.append((li, si, ek, k == 0, [CLS[cur.onset], CLS[cur.nucleus], CLS[prev], CLS[nxt], cur.n_mora],
                         syls[si].start_ms, syls[si].end_ms, real))
    if not rows:
        z = np.zeros(0, dtype=np.int64)
        return UnitStruct(z, z, z, z.astype(bool), np.zeros((0, N_FIELDS), dtype=np.int64), z, z,
                          z.astype(bool), gap_hint)
    return UnitStruct(
        np.array([r[0] for r in rows], dtype=np.int64),
        np.array([r[1] for r in rows], dtype=np.int64),
        np.array([r[2] for r in rows], dtype=np.int64),
        np.array([r[3] for r in rows], dtype=bool),
        np.array([r[4] for r in rows], dtype=np.int64),
        np.array([r[5] for r in rows], dtype=np.int64),
        np.array([r[6] for r in rows], dtype=np.int64),
        np.array([r[7] for r in rows], dtype=bool),
        gap_hint,
    )
