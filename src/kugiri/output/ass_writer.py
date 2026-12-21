"""Stage C writer: timed syllables -> Aegisub ``.ass`` with ``\\k`` karaoke tags.

Pure formatting, no models. Input is a list of :class:`OutLine` (syllable text + start/end in integer ms
from the start of the media); output is the text (or UTF-8-with-BOM file) of a valid ASS script in
Karaoke Mugen layout: one ``Comment: ... karaoke`` event per line (``line_kind="dialogue"`` writes
``Dialogue`` events instead, which Aegisub shows on the video), ``{\\kNN}text`` per syllable.

Conventions
-----------
* **No drift.** ``\\k`` is in centiseconds. Syllable boundaries are rounded *as absolute times*
  (``(ms + 5) // 10``, half up) and the durations are the differences of the rounded boundaries, so
  the sum of the ``\\k`` of the first n syllables always equals ``round(boundary_n) - round(line start)``;
  rounding durations one by one would drift by up to n/2 cs.
* **Contiguous syllables, explicit gaps.** A syllable ends where the next one starts (KM convention).
  If a pause of at least ``gap_min_ms`` lies between the end of one syllable and the start of the next, an
  empty ``{\\kNN}`` syllable carries it (syllables flagged ``is_gap`` are written the same way).
* **Repairs, never negative.** Starts are made non-decreasing across the whole song (pool-adjacent-violators,
  so one outlier does not drag its neighbours), ends are clamped to ``[start, next start]``. Lines never
  overlap their neighbour's sung span (a last syllable is shortened to the next line's first start).
  Durations may be 0 (the model put two onsets within one centisecond, the time is kept as is); with
  ``min_syl_cs >= 1`` every sung syllable gets at least that many cs by pushing later boundaries (never
  earlier ones), which moves times of such clusters by a few tens of ms.
* **Line lead-in.** Default is the KM convention: the line starts at its first syllable. ``lead_in_ms > 0``
  starts the line earlier with an empty ``\\k`` syllable (so the text is visible before it is sung), but never
  before the previous line's sung end. ``lead_out_ms`` extends the End field only.
* **Review markers.** ``OutLine.check`` (e.g. ``CHECK c=0.31``) goes into the Actor ("Name") column, which
  Aegisub shows in the subtitle grid. It is not part of the sung text, so nothing needs cleaning up.
* **Encoding.** UTF-8 with BOM, CRLF, so Aegisub (and Windows tools) never guess a code page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BOM = b"\xef\xbb\xbf"

DEFAULT_STYLE = (
    "Style: Default,Arial,64,&H0000C8FF,&H00FFFFFF,&H00301810,&H80000000,"
    "-1,0,0,0,100,100,0,0,1,3,1,2,40,40,50,1"
)  # unsung = white (Secondary), sung = amber (Primary): the \k wipe fills white -> amber
STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
    "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
    "MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"


@dataclass
class OutSyl:
    text: str
    start_ms: int
    end_ms: int
    is_gap: bool = False


@dataclass
class OutLine:
    syllables: list[OutSyl]
    check: str = ""  # non-empty: marked for review (Actor column)
    style: str = "Default"


@dataclass
class WriteOptions:
    gap_min_ms: int = 300  # silence at least this long between syllables becomes an empty \k syllable
    min_syl_cs: int = 0  # minimum duration of a sung syllable (0 = keep the model's times; 1 avoids \k0)
    lead_in_ms: int = 0
    lead_out_ms: int = 0
    line_kind: str = "comment"  # comment | dialogue
    title: str = "kugiri"
    play_res: tuple[int, int] = (1920, 1080)
    style_line: str = DEFAULT_STYLE
    notes: list[str] = field(default_factory=list)  # extra ``; ...`` comment lines for the header


@dataclass
class LayoutLine:
    start_cs: int
    end_cs: int
    parts: list[tuple[int, str]]  # (duration cs, text); text "" = gap / lead-in
    check: str
    style: str

    @property
    def first_sung_cs(self) -> int:
        t = self.start_cs
        for d, txt in self.parts:
            if txt.strip():
                return t
            t += d
        return t


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def to_cs(ms: float) -> int:
    """Round half up to centiseconds (Python's ``round`` is half-even)."""
    return int((int(round(ms)) + 5) // 10)


def ass_time(cs: int) -> str:
    cs = max(0, int(cs))
    h, r = divmod(cs, 360000)
    m, r = divmod(r, 6000)
    s, c = divmod(r, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


_CTRL = re.compile(r"[\r\n\x0b\x0c\x85\u2028\u2029]+")


def clean_text(text: str) -> str:
    """Make syllable text safe inside an ASS event (no override-block or escape characters)."""
    text = _CTRL.sub(" ", text)
    return text.replace("{", "(").replace("}", ")").replace("\\", "/")


def clean_field(text: str) -> str:
    """Actor / style fields: no commas or line breaks (they would shift the event columns)."""
    return _CTRL.sub(" ", text).replace(",", ";").replace("{", "(").replace("}", ")").strip()


def isotonic_increasing(y: np.ndarray) -> np.ndarray:
    """L2 non-decreasing fit by pool-adjacent-violators."""
    vals: list[float] = []
    wts: list[int] = []
    for v in np.asarray(y, dtype=float):
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop()
            wts.pop()
    return np.repeat(vals, wts) if vals else np.zeros(0)


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------


def repair_times(lines: list[OutLine]) -> list[list[tuple[str, float, float, bool]]]:
    """Per line: ``(text, start, end, is_gap)`` of the sung syllables with starts non-decreasing over the
    whole song and ``start <= end``. Gap syllables of the input are dropped here (re-derived from times)."""
    flat = [(li, s) for li, ln in enumerate(lines) for s in ln.syllables if not s.is_gap]
    starts = isotonic_increasing(np.array([s.start_ms for _, s in flat], dtype=float))
    out: list[list[tuple[str, float, float, bool]]] = [[] for _ in lines]
    for (li, s), st in zip(flat, starts):
        out[li].append((s.text, float(st), max(float(s.end_ms), float(st)), False))
    return out


def layout_lines(lines: list[OutLine], opt: WriteOptions | None = None) -> list[LayoutLine]:
    """Times -> centisecond layout (see the module docstring). Lines without sung syllables are dropped."""
    opt = opt or WriteOptions()
    rep = repair_times(lines)
    keep = [(ln, r) for ln, r in zip(lines, rep) if r]
    out: list[LayoutLine] = []
    prev_end_cs = 0  # sung end of the previous line (absolute cs)
    prev_start_cs = 0
    for k, (ln, r) in enumerate(keep):
        next_first = to_cs(keep[k + 1][1][0][1]) if k + 1 < len(keep) else None
        # boundaries (cs): b[0] = first start; entries are (cs, text) of the syllable that STARTS there
        items: list[tuple[int, str]] = []  # (start cs, text); text "" = gap
        for i, (text, st, en, _) in enumerate(r):
            nxt_st = r[i + 1][1] if i + 1 < len(r) else None
            items.append((to_cs(st), text))
            if nxt_st is not None:
                if nxt_st - min(en, nxt_st) >= opt.gap_min_ms:
                    items.append((to_cs(en), ""))  # pause
        end_ms = r[-1][2]
        last_end = to_cs(end_ms)
        # enforce min duration for sung syllables, pushing later boundaries only (never earlier)
        starts = [c for c, _ in items]
        for j in range(1, len(starts)):
            need = opt.min_syl_cs if items[j - 1][1].strip() else 1
            if starts[j] < starts[j - 1] + need:
                starts[j] = starts[j - 1] + need
        last_end = max(last_end, starts[-1] + opt.min_syl_cs)
        # never run into the next line's first syllable (shorten the last one), but keep its minimum
        if next_first is not None and last_end > next_first:
            last_end = max(starts[-1] + opt.min_syl_cs, next_first)
        line_start = starts[0]
        lead = 0
        if opt.lead_in_ms > 0:
            earliest = max(prev_end_cs, prev_start_cs)
            want = max(0, line_start - to_cs(opt.lead_in_ms))
            lead_start = max(want, earliest) if earliest < line_start else line_start
            lead = line_start - lead_start
        bounds = starts + [last_end]
        parts: list[tuple[int, str]] = []
        if lead > 0:
            parts.append((lead, ""))
        for j, (_, text) in enumerate(items):
            parts.append((bounds[j + 1] - bounds[j], text))
        start_cs = line_start - lead
        end_cs = last_end + (to_cs(opt.lead_out_ms) if opt.lead_out_ms > 0 else 0)
        out.append(LayoutLine(start_cs, end_cs, parts, ln.check, ln.style))
        prev_end_cs, prev_start_cs = last_end, start_cs
    return out


# --------------------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------------------


def _event_text(parts: list[tuple[int, str]]) -> str:
    return "".join(f"{{\\k{d}}}{clean_text(t)}" for d, t in parts)


def header(opt: WriteOptions) -> str:
    w, h = opt.play_res
    notes = "".join(f"; {clean_field(n)}\r\n" for n in opt.notes)
    return (
        "[Script Info]\r\n"
        f"; Script generated by kugiri (not hand timed)\r\n{notes}"
        f"Title: {clean_field(opt.title)}\r\n"
        "ScriptType: v4.00+\r\n"
        "WrapStyle: 0\r\n"
        "ScaledBorderAndShadow: yes\r\n"
        f"PlayResX: {w}\r\n"
        f"PlayResY: {h}\r\n"
        "\r\n[V4+ Styles]\r\n"
        f"{STYLE_FORMAT}\r\n{opt.style_line}\r\n"
        "\r\n[Events]\r\n"
        f"{EVENT_FORMAT}\r\n"
    )


def build_ass(lines: list[OutLine], opt: WriteOptions | None = None) -> str:
    """Whole ``.ass`` as text (no BOM; :func:`write_ass` adds it)."""
    opt = opt or WriteOptions()
    if opt.line_kind not in ("comment", "dialogue"):
        raise ValueError("line_kind must be 'comment' or 'dialogue'")
    kind = "Comment" if opt.line_kind == "comment" else "Dialogue"
    lay = layout_lines(lines, opt)
    n_check = sum(1 for ln in lay if ln.check)
    head = header(opt)
    if n_check:
        head = head.replace("Title:", f"; {n_check} of {len(lay)} lines marked CHECK in the Actor column\r\nTitle:", 1)
    body = []
    for ln in lay:
        body.append(
            f"{kind}: 0,{ass_time(ln.start_cs)},{ass_time(ln.end_cs)},{clean_field(ln.style) or 'Default'},"
            f"{clean_field(ln.check)},0,0,0,karaoke,{_event_text(ln.parts)}\r\n"
        )
    return head + "".join(body)


def write_ass(path: str | Path, lines: list[OutLine], opt: WriteOptions | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(BOM + build_ass(lines, opt).encode("utf-8"))
    tmp.replace(p)
    return p
