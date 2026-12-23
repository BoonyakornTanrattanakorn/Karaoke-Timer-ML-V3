"""Stage C writer: timed syllables -> Aegisub ``.ass`` with ``\\k`` / ``\\kf`` karaoke tags.

Pure formatting, no models. Input is a list of :class:`OutLine` (syllable text + start/end in integer ms
from the start of the media); output is the text (or UTF-8-with-BOM file) of a valid ASS script, laid out like
a Karaoke Mugen script after Aegisub has applied its karaoke template (``line_kind="km"``, the default):

* one ``Comment: ... template pre-line all keeptags`` line (the template itself, copied from a sample script),
* one ``Comment: ... karaoke`` event per line, ``{\\kNN}text`` per syllable (the timing, what a person edits),
* one ``Dialogue: ... fx`` event per line, which is what the template makes of them: the same ``\\k`` text with a
  lead-in and fades, 0.9 s early and 0.2 s late. **Players (mpv, VLC, ...) show only Dialogue events**; Comment
  events are for editors, so a file with Comments alone plays as a blank picture.

``line_kind="comment"`` writes only the karaoke Comments, ``"dialogue"`` only ``Dialogue ... karaoke`` events.

Conventions
-----------
* **No drift.** ``\\k`` is in centiseconds. Syllable boundaries are rounded *as absolute times*
  (``(ms + 5) // 10``, half up) and the durations are the differences of the rounded boundaries, so
  the sum of the ``\\k`` of the first n syllables always equals ``round(boundary_n) - round(line start)``;
  rounding durations one by one would drift by up to n/2 cs.
* **Contiguous syllables, explicit gaps.** A syllable ends where the next one starts (KM convention).
  If a pause of at least ``gap_min_ms`` lies between the end of one syllable and the start of the next, an
  empty ``{\\kNN}`` syllable carries it (syllables flagged ``is_gap`` are written the same way).
* **Karaoke Mugen guide** (each rule has its own option; :data:`KM_OFF` switches them all off).
  A sung syllable of ``kf_min_cs`` or more is written ``{\\kfNN}`` (it fills gradually); pauses and the lead-in
  stay ``\\k``. ``\\kf`` shows where a syllable ends, so before a syllable that would be ``\\kf`` a pause counts
  from ``kf_gap_min_ms`` on. The silence of a geminate (``zut|to``, ``mat|cha``) belongs to the first syllable:
  there a pause counts only if it is longer than ``geminate_ratio`` times the sung length of that syllable.
  A line is split at a pause longer than ``split_pause_ms`` between two words, if both parts keep at least two
  syllables (:func:`split_lines`). A line with a sung syllable of 0 cs is marked ``CHECK no length``.
* **Repairs, never negative.** Starts are made non-decreasing within each line (pool-adjacent-violators,
  so one outlier does not drag its neighbours), ends are clamped to ``[start, next start]``.
* **Lines may overlap.** Two voices often do. A line that runs into the next one by more than ``overlap_min_ms``
  is written as it is; a shorter overlap is mostly an inexact end, so the last syllable is cut at the next line's
  first start. The lines keep the order of the lyrics.
* **Short syllables.** Durations may be 0 (the model put two onsets within one centisecond, the time is kept as is); with
  ``min_syl_cs >= 1`` every sung syllable gets at least that many cs by pushing later boundaries (never
  earlier ones), which moves times of such clusters by a few tens of ms.
* **Line lead-in.** Default is the KM convention: the line starts at its first syllable. ``lead_in_ms > 0``
  starts the line earlier with an empty ``\\k`` syllable (so the text is visible before it is sung), but never
  before the previous line's sung end. ``lead_out_ms`` extends the End field only.
* **Review markers.** ``OutLine.check`` (e.g. ``CHECK no length``) goes into the Actor ("Name") column, which
  Aegisub shows in the subtitle grid. It is not part of the sung text, so nothing needs cleaning up.
* **Template lines.** With start S (ms, a multiple of 10) the template shows a line from ``S - min(S, 900)`` to
  ``end + 200`` with ``{\\kLEAD\\fad(FADEIN,200)}`` in front, LEAD = S/10 cs and FADEIN = S ms if S < 900, else 90 cs
  and 300 ms. LEAD is exactly the time added in front, so the ``\\k`` sum up to any syllable still lands on its
  original absolute time.
* **Script properties.** Title, Original Script, ... are free text in ``[Script Info]`` (:class:`ScriptProps`):
  line breaks become spaces, commas and braces stay. Empty ones are left out, except the title.
* **Encoding.** UTF-8 with BOM, CRLF, so Aegisub (and Windows tools) never guess a code page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

BOM = b"\xef\xbb\xbf"

DEFAULT_LINE_STYLE = "Sample KM [Up]"  # the style of lines that name none (the first of SAMPLE_STYLES)
SAMPLE_STYLES = (  # exactly the styles of the sample script (Karaoke Mugen's "Sample KM")
    "Style: Sample KM [Up],Arial,24,&H00008AFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1.5,0,8,2,2,20,1",
    "Style: Sample KM [Choir],Arial,24,&H005050E2,&H00FFFFFF,&H00000000,&H00000000,-1,-1,0,0,100,100,0,0,1,1.5,0,8,2,2,80,1",
    "Style: Sample KM Duo [Voice 1],Arial,24,&H00FFFFFF,&H00008AFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1.5,0,8,2,2,20,1",
    "Style: Sample KM Duo [Voice 2],Arial,24,&H00FFFFFF,&H00FF843C,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1.5,0,8,2,2,20,1",
    "Style: Sample KM Duo [Voice 1&2],Arial,24,&H00FFFFFF,&H00EB4DC1,&H00000000,&H00000000,-1,-1,0,0,100,100,0,0,1,1.5,0,8,2,2,20,1",
    "Style: Sample KM [Down],Arial,24,&H00008AFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1.5,0,2,2,2,40,1",
)  # unsung = Secondary (white), sung = Primary: the \k wipe fills white -> orange
STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
    "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
    "MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
LINE_KINDS = ("km", "comment", "dialogue")
DEFAULT_TITLE = "Untitled"
# Aegisub's karaoke template of the sample script, copied exactly (a ``Comment``: it only describes how to make the
# ``fx`` lines below; players ignore it).
TEMPLATE_LINE = (
    'Comment: 0,0:00:00.00,0:00:00.00,Sample KM [Up],,0,0,0,template pre-line all keeptags,'
    '!retime("line",$start < 900 and -$start or -900,200)!{!$start < 900 and "\\\\k" .. ($start/10) or "\\\\k90"!'
    '\\fad(!$start < 900 and $start or 300!,200)}'
)
TEMPLATE_EARLY_MS, TEMPLATE_LATE_MS, TEMPLATE_FADE_IN_MS, TEMPLATE_FADE_OUT_MS = 900, 200, 300, 200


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
    style: str = DEFAULT_LINE_STYLE  # must be one of the written styles (``WriteOptions.styles``)


@dataclass(frozen=True)
class ScriptProps:
    """The "Script properties" of Aegisub, written to ``[Script Info]`` (label in Aegisub -> key in the file)."""

    title: str = ""  # Title
    original_script: str = ""  # Original Script
    original_translation: str = ""  # Original Translation
    original_editing: str = ""  # Original Editing
    original_timing: str = ""  # Original Timing ("Timing by" in the window)
    synch_point: str = ""  # Synch Point
    updated_by: str = ""  # Script Updated By
    update_details: str = ""  # Update Details


# (field, key in the file), in the order they are written
PROP_KEYS = (("original_script", "Original Script"), ("original_translation", "Original Translation"),
             ("original_editing", "Original Editing"), ("original_timing", "Original Timing"),
             ("synch_point", "Synch Point"), ("updated_by", "Script Updated By"), ("update_details", "Update Details"))


@dataclass
class WriteOptions:
    gap_min_ms: int = 300  # silence at least this long between syllables becomes an empty \k syllable
    min_syl_cs: int = 0  # minimum duration of a sung syllable (0 = keep the model's times; 1 avoids \k0)
    lead_in_ms: int = 0
    lead_out_ms: int = 0
    line_kind: str = "km"  # km (template + Comments + fx Dialogues, plays everywhere) | comment | dialogue
    props: ScriptProps = field(default_factory=ScriptProps)
    play_res: tuple[int, int] = (0, 0)  # 0 / 0 as in the sample: the player scales to the video
    styles: tuple[str, ...] = SAMPLE_STYLES
    notes: list[str] = field(default_factory=list)  # extra ``; ...`` comment lines for the header
    kf_min_cs: int = 120  # a sung syllable at least this long is written \kf (0 = never)
    kf_gap_min_ms: int = 200  # ``gap_min_ms`` before a syllable that would be \kf
    overlap_min_ms: int = 200  # a line may run into the next one if by more than this, else its end is cut
    split_pause_ms: int = 500  # a longer pause between words splits the line (0 = never)
    geminate_ratio: float = 1.5  # pause inside a geminate: only if longer than this x the first syllable (0 = off)
    mark_no_length: bool = True  # CHECK on a line with a sung syllable of 0 cs


# the options that switch the Karaoke Mugen rules off (the pause rule itself is in the times handed to the writer)
KM_OFF = {"kf_min_cs": 0, "split_pause_ms": 0, "geminate_ratio": 0.0, "mark_no_length": False}
NO_LENGTH_CHECK = "CHECK no length"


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


_BREAKS = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]+")


def clean_prop(text: str) -> str:
    """A free-text value of ``[Script Info]``: one line, nothing else touched (commas and braces are fine here)."""
    return _BREAKS.sub(" ", str(text)).strip()


# command line options of the script properties, shared by every command that writes a file: (field, flag, help)
PROP_OPTIONS = (
    ("title", "--title", "Title of the script (default: the song's file name)"),
    ("original_script", "--original-script", "Original Script (who wrote the lyrics)"),
    ("original_translation", "--original-translation", "Original Translation"),
    ("original_editing", "--original-editing", "Original Editing"),
    ("original_timing", "--timing-by", "Original Timing: who timed it"),
    ("synch_point", "--synch-point", "Synch Point"),
    ("updated_by", "--updated-by", "Script Updated By"),
    ("update_details", "--update-details", "Update Details"),
)


def add_prop_arguments(ap) -> None:
    """Add ``--title``, ``--timing-by``, ... to an ``argparse`` parser (see :func:`props_from_args`)."""
    for field_, flag, text in PROP_OPTIONS:
        ap.add_argument(flag, dest="prop_" + field_, default="", metavar="TEXT", help=text)


def props_from_args(ns, title: str = "") -> ScriptProps:
    """The properties given on the command line; the title falls back to ``title``."""
    got = {f: getattr(ns, "prop_" + f, "") or "" for f, _, _ in PROP_OPTIONS}
    got["title"] = got["title"] or title
    return ScriptProps(**got)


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
    """Per line: ``(text, start, end, is_gap)`` of the sung syllables with starts non-decreasing within the line
    and ``start <= end``. Lines are not compared: one may start before the last one is over, or even before its
    start. Gap syllables of the input are dropped here (re-derived from times)."""
    out: list[list[tuple[str, float, float, bool]]] = []
    for ln in lines:
        sung = [s for s in ln.syllables if not s.is_gap]
        starts = isotonic_increasing(np.array([s.start_ms for s in sung], dtype=float))
        out.append([(s.text, float(st), max(float(s.end_ms), float(st)), False) for s, st in zip(sung, starts)])
    return out


_CONSONANTS = frozenset("bcdfghjklmpqrstvwxyz")  # not n: "kan|na" has no silence


def is_geminate(text: str, next_text: str) -> bool:
    """Is the boundary between two syllables of one word inside a doubled consonant (``kit|to``, ``mat|cha``)?"""
    if text != text.rstrip():
        return False
    a, b = ("".join(c for c in t.lower() if c.isalpha()) for t in (text, next_text))
    if not a or a[-1] not in _CONSONANTS:
        return False
    return b.startswith(a[-1]) or (a[-1] == "t" and b.startswith("ch"))


def pause_ms(syl: tuple, nxt: tuple, opt: WriteOptions) -> float:
    """The pause to be written between two repaired syllables ``(text, start, end, is_gap)``, 0 = none."""
    text, st, en, _ = syl
    nxt_text, nxt_st = nxt[0], nxt[1]
    en = min(en, nxt_st)
    pause = nxt_st - en
    need = opt.gap_min_ms
    if opt.kf_min_cs and to_cs(nxt_st) - to_cs(st) >= opt.kf_min_cs:  # without a pause it would be \kf
        need = min(need, opt.kf_gap_min_ms)
    if pause < need:
        return 0
    if opt.geminate_ratio and is_geminate(text, nxt_text) and pause <= opt.geminate_ratio * (en - st):
        return 0
    return pause


def split_lines(lines: list[OutLine], opt: WriteOptions | None = None) -> list[OutLine]:
    """Split lines at pauses longer than ``split_pause_ms`` that lie between words, each part keeping at least
    two sung syllables. A line that is not split is returned as it is. Splitting twice changes nothing."""
    opt = opt or WriteOptions()
    if not opt.split_pause_ms:
        return list(lines)
    out: list[OutLine] = []
    for ln, r in zip(lines, repair_times(lines)):
        cuts = [0]
        for i in range(len(r) - 1):
            if (r[i][0] != r[i][0].rstrip() and pause_ms(r[i], r[i + 1], opt) > opt.split_pause_ms
                    and i + 1 - cuts[-1] >= 2 and len(r) - (i + 1) >= 2):
                cuts.append(i + 1)
        if len(cuts) == 1:
            out.append(ln)
            continue
        sung = [s for s in ln.syllables if not s.is_gap]
        for a, b in zip(cuts, cuts[1:] + [len(sung)]):
            part = sung[a:b]
            if b < len(sung):
                part[-1] = replace(part[-1], text=part[-1].text.rstrip())
            out.append(replace(ln, syllables=part))
    return out


def km_lines(lines: list[OutLine], opt: WriteOptions | None = None) -> list[OutLine]:
    """The lines as they will be written: split, and marked where the layout marks them. For callers that count
    lines and CHECK marks; lines without sung syllables are dropped, as in the file."""
    opt = opt or WriteOptions()
    parts = [ln for ln in split_lines(lines, opt) if any(not s.is_gap for s in ln.syllables)]
    return [replace(ln, check=lay.check) for ln, lay in zip(parts, layout_lines(parts, opt))]


def layout_lines(lines: list[OutLine], opt: WriteOptions | None = None) -> list[LayoutLine]:
    """Times -> centisecond layout (see the module docstring). Lines without sung syllables are dropped."""
    opt = opt or WriteOptions()
    lines = split_lines(lines, opt)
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
            if nxt_st is not None and pause_ms(r[i], r[i + 1], opt):
                items.append((to_cs(min(en, nxt_st)), ""))  # pause
        end_ms = r[-1][2]
        last_end = to_cs(end_ms)
        # enforce min duration for sung syllables, pushing later boundaries only (never earlier)
        starts = [c for c, _ in items]
        for j in range(1, len(starts)):
            need = opt.min_syl_cs if items[j - 1][1].strip() else 1
            if starts[j] < starts[j - 1] + need:
                starts[j] = starts[j - 1] + need
        last_end = max(last_end, starts[-1] + opt.min_syl_cs)
        # running a little into the next line's first syllable is an inexact end: shorten the last one, but keep its
        # minimum. Running on for longer is a second voice
        if next_first is not None and starts[-1] <= next_first < last_end <= next_first + to_cs(opt.overlap_min_ms):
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
        check = ln.check
        if not check and opt.mark_no_length and any(d == 0 and t.strip() for d, t in parts):
            check = NO_LENGTH_CHECK
        out.append(LayoutLine(start_cs, end_cs, parts, check, ln.style))
        prev_end_cs, prev_start_cs = last_end, start_cs
    return out


# --------------------------------------------------------------------------------------
# Serialisation
# --------------------------------------------------------------------------------------


def _event_text(parts: list[tuple[int, str]], kf_min_cs: int = 0) -> str:
    return "".join(f"{{\\{'kf' if kf_min_cs and t.strip() and d >= kf_min_cs else 'k'}{d}}}{clean_text(t)}"
                   for d, t in parts)


def template_timing(start_cs: int, end_cs: int) -> tuple[int, int, int, int]:
    """What the template makes of a line: ``(start, end, lead in cs, fade in ms)``, times in cs. The lead-in
    ``\\k`` is exactly the time the line is shown early, so the syllables keep their absolute times."""
    early = min(max(0, start_cs), TEMPLATE_EARLY_MS // 10)
    fade_in = start_cs * 10 if start_cs * 10 < TEMPLATE_EARLY_MS else TEMPLATE_FADE_IN_MS
    return start_cs - early, end_cs + TEMPLATE_LATE_MS // 10, early, fade_in


def header(opt: WriteOptions, n_lines: int = 0, n_check: int = 0) -> str:
    w, h = opt.play_res
    p = opt.props
    notes = "".join(f"; {clean_prop(n)}\r\n" for n in opt.notes)
    if n_check:
        notes += f"; {n_check} of {n_lines} lines marked CHECK in the Actor column\r\n"
    props = "".join(f"{key}: {v}\r\n" for field_, key in PROP_KEYS if (v := clean_prop(getattr(p, field_))))
    return (
        "[Script Info]\r\n"
        f"; Script generated by kugiri (not hand timed)\r\n{notes}"
        f"Title: {clean_prop(p.title) or DEFAULT_TITLE}\r\n"
        "ScriptType: v4.00+\r\n"
        "WrapStyle: 0\r\n"
        f"PlayResX: {w}\r\n"
        f"PlayResY: {h}\r\n"
        "ScaledBorderAndShadow: yes\r\n"
        f"{props}"
        "\r\n[Aegisub Project Garbage]\r\n"
        "\r\n[V4+ Styles]\r\n"
        f"{STYLE_FORMAT}\r\n" + "".join(f"{x}\r\n" for x in opt.styles) +
        "\r\n[Events]\r\n"
        f"{EVENT_FORMAT}\r\n"
    )


def style_names(styles: tuple[str, ...]) -> list[str]:
    return [x.partition(":")[2].split(",", 1)[0].strip() for x in styles]


def build_ass(lines: list[OutLine], opt: WriteOptions | None = None) -> str:
    """Whole ``.ass`` as text (no BOM; :func:`write_ass` adds it)."""
    opt = opt or WriteOptions()
    if opt.line_kind not in LINE_KINDS:
        raise ValueError(f"line_kind must be one of {', '.join(LINE_KINDS)}")
    lay = layout_lines(lines, opt)
    known = style_names(opt.styles)
    for ln in lay:
        if (clean_field(ln.style) or DEFAULT_LINE_STYLE) not in known:
            raise ValueError(f"the style {ln.style!r} of a line is not among the written styles {known}")
    if opt.line_kind == "km" and DEFAULT_LINE_STYLE not in known:
        raise ValueError(f"the template line uses the style {DEFAULT_LINE_STYLE!r}, which is not written")
    kind = "Dialogue" if opt.line_kind == "dialogue" else "Comment"
    out = [header(opt, len(lay), sum(1 for ln in lay if ln.check))]
    if opt.line_kind == "km":
        out.append(TEMPLATE_LINE + "\r\n")
    for ln in lay:
        out.append(
            f"{kind}: 0,{ass_time(ln.start_cs)},{ass_time(ln.end_cs)},{clean_field(ln.style) or DEFAULT_LINE_STYLE},"
            f"{clean_field(ln.check)},0,0,0,karaoke,{_event_text(ln.parts, opt.kf_min_cs)}\r\n"
        )
    if opt.line_kind == "km":
        for ln in lay:
            start, end, lead, fade_in = template_timing(ln.start_cs, ln.end_cs)
            out.append(
                f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{clean_field(ln.style) or DEFAULT_LINE_STYLE},,0,0,0,fx,"
                f"{{\\k{lead}\\fad({fade_in},{TEMPLATE_FADE_OUT_MS})}}{_event_text(ln.parts, opt.kf_min_cs)}\r\n"
            )
    return "".join(out)


def write_ass(path: str | Path, lines: list[OutLine], opt: WriteOptions | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(BOM + build_ass(lines, opt).encode("utf-8"))
    tmp.replace(p)
    return p
