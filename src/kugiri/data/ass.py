"""Parse Karaoke Mugen .ass files into karaoke lines with per-syllable timing.

Ground truth lives on ``Comment:`` events whose Effect is ``karaoke``. ``Dialogue:`` events with
Effect ``fx`` are auto-generated from them and ignored. If a file has no usable ``karaoke``
comment lines we fall back to ``Dialogue:`` events that carry ``\\k`` tags (and are not ``fx``).

Decisions (see also ``ParsedAss.issues`` keys):

* ``\\k`` values are centiseconds -> ms (x10). Tag variants are normalised to ``k`` / ``kf`` / ``ko``
  (``\\K`` and ``\\kF`` -> ``kf``); anything else -> ``k`` and counted as ``unknown_k_tag``.
* Several ``\\k`` tags inside ONE override block (``{\\k1000\\k0\\align(2)}ALL``) follow libass: the
  earlier ones only skip time, the last one times the text that follows. We emit one gap syllable
  (text "") for the skipped time (sum of all but the last) and then the text syllable with the
  last duration. Counted as ``multi_k_in_block``.
* Text that follows a block without ``\\k`` (e.g. ``{\\c&H20CB6C&}MMJ!{\\c}``) belongs to the current
  syllable. Text before the first ``\\k`` becomes a zero-duration syllable (``text_before_first_k``).
* Negative durations are clamped to 0 (``negative_duration``). Syllables are contiguous:
  start = line start + cumulative durations; end = start + duration.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from kugiri.types import Line, Syllable

DEFAULT_FORMAT = ["Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR", "MarginV", "Effect", "Text"]

_BLOCK_RE = re.compile(r"\{([^}]*)\}")
# \k, \kf, \ko, \K, \kF and junk like \kt \kfx; the optional number follows
_K_TAG_RE = re.compile(r"\\([kK][a-zA-Z]*)(-?\d*\.?\d*)")
_TIME_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[.:](\d+)\s*$")
_NORMAL_TAGS = {"k": "k", "kf": "kf", "K": "kf", "kF": "kf", "ko": "ko"}
OVERLAP_TOLERANCE_MS = 50
_SCRIPT_EFFECT_PREFIXES = ("template", "code", "fx")


@dataclass
class ParsedAss:
    lines: list[Line] = field(default_factory=list)  # karaoke lines sorted by start (stable)
    styles: list[str] = field(default_factory=list)  # styles of karaoke lines, first-seen order
    encoding: str = "utf-8"
    used_fallback: bool = False  # lines came from Dialogue events (no `karaoke` Comment lines)
    issues: Counter[str] = field(default_factory=Counter)
    # non-karaoke text events: (start_ms, end_ms, style, text), override tags stripped
    extra_text_lines: list[tuple[int, int, str, str]] = field(default_factory=list)
    # per karaoke line: (sum of \k) - (End - Start), ms. 0 means perfectly consistent.
    k_sum_diffs_ms: list[int] = field(default_factory=list)


@dataclass
class _Event:
    kind: str  # "comment" | "dialogue"
    start_ms: int
    end_ms: int
    style: str
    name: str
    effect: str
    text: str


def decode_ass(data: bytes) -> tuple[str, str]:
    """Decode bytes -> (text, encoding name). BOM first, then utf-8, cp932, latin-1."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), "utf-16"
    for enc in ("utf-8", "cp932"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            pass
    return data.decode("latin-1"), "latin-1"


def parse_time(s: str) -> int | None:
    """ASS time `H:MM:SS.cc` -> integer ms, None if malformed."""
    m = _TIME_RE.match(s)
    if not m:
        return None
    h, mi, sec, frac = m.groups()
    ms = round(float("0." + frac) * 1000)
    return ((int(h) * 60 + int(mi)) * 60 + int(sec)) * 1000 + ms


def strip_tags(text: str) -> str:
    """Remove `{...}` override blocks and turn ASS escapes into spaces."""
    text = _BLOCK_RE.sub("", text)
    return re.sub(r"\\[Nnh]", " ", text)


def _clean_text(part: str, issues: Counter[str]) -> str:
    if "\\N" in part or "\\n" in part:
        issues["linebreak_escape"] += 1
    return re.sub(r"\\[Nnh]", " ", part)


def parse_karaoke_text(text: str, line_start_ms: int, issues: Counter[str]) -> list[Syllable] | None:
    """Split an event's Text into syllables. Returns None if the text has no \\k tag at all."""
    parts = _BLOCK_RE.split(text)  # even = text, odd = block contents
    # each entry: [text, duration_ms, tag]
    raw: list[list] = []
    cur: list | None = None
    seen_k = False
    for i, part in enumerate(parts):
        if i % 2 == 0:
            txt = _clean_text(part, issues)
            if not txt:
                continue
            if cur is None:
                cur = ["", 0, "k"]
                issues["text_before_first_k"] += 1
            cur[0] += txt
            continue
        ks = _K_TAG_RE.findall(part)
        if not ks:
            continue  # colour / fade / etc: text continues the current syllable
        seen_k = True
        if cur is not None:
            raw.append(cur)
        durs: list[int] = []
        tags: list[str] = []
        for name, num in ks:
            tag = _NORMAL_TAGS.get(name)
            if tag is None:
                issues["unknown_k_tag"] += 1
                tag = "k"
            if num in ("", "-", ".", "-."):
                issues["k_tag_missing_number"] += 1
                dur = 0
            else:
                dur = round(float(num) * 10)
            if dur < 0:
                issues["negative_duration"] += 1
                dur = 0
            durs.append(dur)
            tags.append(tag)
        if len(ks) > 1:
            issues["multi_k_in_block"] += 1
            skipped = sum(durs[:-1])
            if skipped:
                raw.append(["", skipped, tags[0]])  # timed pause for the skipped time
        cur = ["", durs[-1], tags[-1]]
    if not seen_k:
        return None
    if cur is not None:
        raw.append(cur)

    syllables: list[Syllable] = []
    pos = line_start_ms
    for txt, dur, tag in raw:
        is_gap = txt.strip() == ""
        if dur == 0 and not is_gap:
            issues["zero_duration_syllable"] += 1
        syllables.append(Syllable(txt, pos, pos + dur, tag, is_gap))
        pos += dur
    return syllables


def _parse_events(text: str, issues: Counter[str]) -> list[_Event]:
    events: list[_Event] = []
    in_events = False
    fmt = DEFAULT_FORMAT
    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.lstrip()  # keep trailing spaces: they are part of the last syllable
        if line.startswith("["):
            in_events = line.strip().lower() == "[events]"
            continue
        if not in_events:
            continue
        if line.lower().startswith("format:"):
            fmt = [c.strip() for c in line.split(":", 1)[1].split(",")]
            continue
        kind, sep, rest = line.partition(":")
        kind = kind.lower()
        if not sep or kind not in ("comment", "dialogue"):
            continue
        fields = rest.lstrip().split(",", len(fmt) - 1)
        if len(fields) < len(fmt):
            issues["malformed_event_line"] += 1
            continue
        row = dict(zip(fmt, fields))
        start = parse_time(row.get("Start", ""))
        end = parse_time(row.get("End", ""))
        if start is None or end is None:
            issues["bad_time"] += 1
            continue
        events.append(
            _Event(kind, start, end, row.get("Style", "").strip(), row.get("Name", "").strip(),
                   row.get("Effect", "").strip().lower(), row.get("Text", ""))
        )
    return events


def _build_lines(events: list[_Event]) -> tuple[list[Line], Counter[str], list[int]]:
    """Make Line objects from events. Returns (lines, issues, per-line sum(\\k) - duration in ms)."""
    lines: list[Line] = []
    issues: Counter[str] = Counter()
    diffs: list[int] = []
    for ev in events:
        syllables = parse_karaoke_text(ev.text, ev.start_ms, issues)
        if syllables is None:
            issues["no_k_line_skipped"] += 1  # e.g. the COLOR CODE legend line
            continue
        if ev.end_ms < ev.start_ms:
            issues["line_end_before_start"] += 1
        diff = (syllables[-1].end_ms - ev.start_ms) - (ev.end_ms - ev.start_ms)
        diffs.append(diff)
        if diff != 0:
            issues["sum_k_ne_line_dur"] += 1
        lines.append(Line(len(lines), ev.start_ms, ev.end_ms, ev.style, ev.name, syllables))
    return lines, issues, diffs


def parse_ass_text(text: str, encoding: str = "utf-8") -> ParsedAss:
    parsed = ParsedAss(encoding=encoding)
    events = _parse_events(text, parsed.issues)

    main = [e for e in events if e.kind == "comment" and e.effect == "karaoke"]
    lines, issues, diffs = _build_lines(main)
    if not lines:
        # fallback: Dialogue lines with \k tags that are not generated fx lines
        cands = [e for e in events if e.kind == "dialogue" and not e.effect.startswith("fx")]
        lines, issues, diffs = _build_lines(cands)
        if lines:
            parsed.used_fallback = True
            main = cands
        else:
            issues["no_karaoke_lines"] += 1
            main = []
    parsed.issues.update(issues)
    parsed.k_sum_diffs_ms = diffs

    # extra text: everything that is neither a script/fx event nor a main karaoke event
    main_ids = {id(e) for e in main}
    for ev in events:
        if id(ev) in main_ids or ev.effect.startswith(_SCRIPT_EFFECT_PREFIXES):
            continue
        if ev.kind == "comment" and ev.effect == "karaoke":
            continue  # legend lines etc.
        plain = strip_tags(ev.text).strip()
        if plain:
            parsed.extra_text_lines.append((ev.start_ms, ev.end_ms, ev.style, plain))

    lines.sort(key=lambda ln: ln.start_ms)  # stable: ties keep source order
    parsed.lines = lines
    parsed.styles = list(dict.fromkeys(ln.style for ln in lines))

    # overlap between consecutive lines of the same style, judged on the sung span (start of the line
    # to the end of its last syllable); duets legitimately overlap across styles, and the ASS End
    # field often includes a display lead-out, so it is not used here. Overlaps of up to
    # OVERLAP_TOLERANCE_MS are timing jitter and not counted.
    last_end: dict[str, int] = {}
    for ln in lines:
        sung_end = ln.syllables[-1].end_ms
        if ln.style in last_end and ln.start_ms < last_end[ln.style] - OVERLAP_TOLERANCE_MS:
            parsed.issues["overlapping_lines"] += 1
        last_end[ln.style] = max(last_end.get(ln.style, sung_end), sung_end)
    return parsed


def parse_ass(path: str | Path) -> ParsedAss:
    """Parse an .ass file. Raises FileNotFoundError if it does not exist."""
    text, encoding = decode_ass(Path(path).read_bytes())
    return parse_ass_text(text, encoding)
