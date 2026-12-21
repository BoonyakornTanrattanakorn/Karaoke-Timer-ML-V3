"""Pasted lyrics -> the lines that get timed.

1. **Clean**: LRC time stamps (``[01:23.45]``), LRC info tags (``[ar:...]``), section tags (``[Chorus]``,
   ``【サビ】``, ``Verse 2:``), music-note symbols and blank lines are taken out. Every change is recorded on the
   line, so the preview can show it.
2. **Romanise**: a line with kanji or kana is converted to romaji; the Latin words of a mixed line and
   all-Latin lines (existing romaji, English) are never touched. The conversion uses cutlet (MeCab + UniDic
   readings) and is shaped for :mod:`kugiri.output.syllabify`:

   * the readings are the written kana readings, so a long vowel is written as the kana are (``toukyou``,
     ``koohii``), never with a macron (a macron is one character for two mora and cannot be cut);
   * particles as sung: は -> ``wa``, へ -> ``e``, を -> ``o`` (see :data:`WO`);
   * all lower case (UPPER-CASE words are read as English by the syllabifier), no punctuation.

   MeCab guesses readings from context and gets some song lyrics wrong, so the window shows the result in an
   editable preview before anything is timed.

The romaniser is a small object (``romanize(japanese_text) -> str``) so tests can use a fake.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Protocol

WO = "o"  # how the particle を is written. The Karaoke Mugen references write "wo"; the app asks for "o".

_KANA = "\u3041-\u3096\u30a1-\u30fa\u30fc\u31f0-\u31ff"
_KANJI = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3005\u3006\u3007\u303b"
JP_CHARS = _KANA + _KANJI
_JP_RUN = re.compile(f"[{JP_CHARS}]+")
_HAS_JP = re.compile(f"[{JP_CHARS}]")
_HAS_KANJI = re.compile(f"[{_KANJI}]")
_AFTER_KANA_WAVE = re.compile(f"(?<=[\u3041-\u3096\u30a1-\u30fa\u30fc])[\u301c\uff5e~]+")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\ufeff\u200b\u200c\u200d\u2060"), None)

_TIMESTAMP = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]|<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
_LRC_INFO = re.compile(r"^\[(?:ar|ti|al|au|by|re|ve|la|id|length|offset|#)\s*:[^\]]*\]$", re.I)
_SYMBOLS = re.compile("[\u266a\u266b\u266c\u2669\u266d\u266f\u203b\u2606\u2605\u2661\u2665\u2764\u25ce\u25cb\u25cf"
                      "\u25b3\u25b2\u25bd\u25bc\u25a0\u25a1\u25c6\u25c7\u2640\u2642\u2713\u2714]+")
_BRACKETED = re.compile(r"^[\[\uff3b\u3010\u3014\u300a{](.*)[\]\uff3d\u3011\u3015\u300b}]\s*[:\uff1a]?$")
_PAREN = re.compile(r"^[(\uff08](.*)[)\uff09]\s*[:\uff1a]?$")
_LEADING_TAG = re.compile(r"^[\[\uff3b\u3010][^\]\uff3d\u3011]{1,40}[\]\uff3d\u3011]\s*(?=\S)")
_KEYWORD = re.compile(
    r"^(?:intro|outro|verse|pre[- ]?chorus|chorus|hook|bridge|refrain|interlude|instrumental|solo|break|"
    r"repeat|coda|ending|end|final chorus|last chorus|rap|speech|spoken|music|bgm|"
    r"\u30b5\u30d3|[A-D\uff21-\uff24]\u30e1\u30ed|\u30a4\u30f3\u30c8\u30ed|\u30a2\u30a6\u30c8\u30ed|\u9593\u594f|"
    r"\u30e9\u30b9\u30b5\u30d3|\u30d6\u30ea\u30c3\u30b8|\u30b3\u30fc\u30e9\u30b9|\u30d0\u30fc\u30b9|\u6b4c\u8a5e|"
    r"[1-9\uff11-\uff19]\u756a|\u30d5\u30eb|\u30ef\u30f3\u30b3\u30fc\u30e9\u30b9)"
    r"(?:\s*[\d\uff11-\uff19]+)?(?:\s*(?:x|\u00d7)\s*\d+)?$", re.I)
_PUNCT_ONLY = re.compile(r"^[\W_\d]+$")


class Romanizer(Protocol):
    def romanize(self, japanese: str) -> str: ...


@dataclass
class LyricLine:
    original: str
    text: str  # what will be timed; "" = left out
    kind: str  # plain | cleaned | converted | removed
    note: str = ""  # what was done, in plain words
    warn: str = ""  # something the user should look at

    @property
    def changed(self) -> bool:
        return self.kind != "plain"


@dataclass
class PreparedLyrics:
    lines: list[LyricLine] = field(default_factory=list)
    blank: int = 0  # blank lines ignored

    @property
    def sung(self) -> list[str]:
        return [ln.text for ln in self.lines if ln.text.strip()]

    @property
    def needs_review(self) -> bool:
        return any(ln.changed for ln in self.lines)

    def counts(self) -> dict[str, int]:
        c = {"plain": 0, "cleaned": 0, "converted": 0, "removed": 0}
        for ln in self.lines:
            c[ln.kind] += 1
        return c


# --------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------


def contains_japanese(text: str) -> bool:
    return bool(_HAS_JP.search(text))


def contains_kanji(text: str) -> bool:
    return bool(_HAS_KANJI.search(text))


def read_text_file(path) -> str:
    """Lyrics file -> text. UTF-8 (with or without BOM), else Shift-JIS (cp932), else Latin-1."""
    from pathlib import Path

    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def clean_line(line: str) -> tuple[str, str, bool]:
    """One raw line -> (text, what was taken out, removed entirely).

    ``what was taken out`` is a short phrase ("time stamp", "section tag [Chorus]"); empty if nothing was."""
    s = line.translate(_ZERO_WIDTH).replace("\u3000", " ").replace("\xa0", " ").strip()
    notes: list[str] = []
    if _LRC_INFO.match(s):
        return "", "song info tag, not sung", True
    if _TIMESTAMP.search(s):
        s = _TIMESTAMP.sub(" ", s).strip()
        notes.append("time stamp")
        if not s:
            return "", "time stamp only", True
    m = _BRACKETED.match(s)
    if m is not None and s[0] in "[\uff3b\u3010\u3014\u300a{":
        return "", f"section tag {s}", True
    p = _PAREN.match(s)
    if p is not None and _KEYWORD.match(p.group(1).strip()):
        return "", f"section tag {s}", True
    if _KEYWORD.match(s.rstrip(":\uff1a ").strip()) and len(s) < 30:
        return "", f"section label {s}", True
    lead = _LEADING_TAG.match(s)
    if lead:
        notes.append(f"tag {lead.group(0).strip()}")
        s = s[lead.end():].strip()
    if _SYMBOLS.search(s):
        s = _SYMBOLS.sub(" ", s).strip()
        notes.append("music symbols")
    s = re.sub(r"[ \t]+", " ", s).strip()
    if not s or _PUNCT_ONLY.match(s):
        return "", "no words to sing" + (f" ({line.strip()})" if line.strip() else ""), True
    return s, ("removed " + ", ".join(notes)) if notes else "", False


# --------------------------------------------------------------------------------------
# Romanising
# --------------------------------------------------------------------------------------


class CutletRomanizer:
    """cutlet (MeCab + UniDic-lite). The dictionary (~250 MB) loads on first use, which takes a second or two."""

    def __init__(self) -> None:
        self._k = None

    def _load(self):
        if self._k is None:
            import cutlet

            k = cutlet.Cutlet(system="hepburn", use_foreign_spelling=False, ensure_ascii=False)
            # its own few simplifications (東京 -> "Tokyo") are not how a song spells them; these are the
            # dictionary readings that songs almost never use
            k.exceptions = dict(READING_FIXES)
            self._k = k
        return self._k

    def romanize(self, japanese: str) -> str:
        for a, b in KANA_FIXES.items():
            japanese = japanese.replace(a, b)
        return self._load().romaji(japanese, capitalize=False)


READING_FIXES = {"私": "watashi", "明日": "ashita"}  # one MeCab token -> how it is usually sung
KANA_FIXES = {"お父さん": "おとうさん", "お母さん": "おかあさん", "お兄ちゃん": "おにいちゃん",
              "お姉ちゃん": "おねえちゃん", "お兄さん": "おにいさん", "お姉さん": "おねえさん"}  # MeCab: o-chichi-san


def _tidy_romaji(s: str) -> str:
    s = s.lower().replace("\u2019", "'")
    s = re.sub(r"\bwo\b", WO, s)
    s = re.sub(r"[^\w' ]+|_", " ", s)  # punctuation is not sung; a hyphen between words becomes a space.
    # (letters the converter could not read, e.g. a rare kanji, stay so the preview can flag them)
    return re.sub(r" +", " ", s).strip()


def romanize_line(text: str, rom: Romanizer) -> str:
    """A line with Japanese in it -> romaji. Latin words in the line are kept exactly as typed."""
    t = unicodedata.normalize("NFKC", text)
    t = _AFTER_KANA_WAVE.sub("\u30fc", t)  # あ〜 -> あー
    out: list[str] = []
    pos = 0
    for m in _JP_RUN.finditer(t):
        if m.start() > pos:
            out.append(t[pos:m.start()])
        out.append(" " + _tidy_romaji(rom.romanize(m.group(0))) + " ")
        pos = m.end()
    out.append(t[pos:])
    s = "".join(out)
    s = re.sub(r"[\u3001\u3002\u300c\u300d\u300e\u300f\u30fb\u301c\u2026\u2015\u3000]+", " ", s)  # left-over CJK marks
    return re.sub(r"\s+", " ", s).strip()


def line_warning(text: str) -> str:
    if re.search(f"[{_KANJI}]", text) or re.search(r"[^\x00-\x7f\u3041-\u3096\u30a1-\u30fa\u30fc]", text):
        return "Some characters could not be converted. Please type how this line is sung."
    return ""


def prepare_lyrics(raw: str | list[str], rom: Romanizer | None = None, *, convert: bool = True) -> PreparedLyrics:
    """Pasted text (or a list of lines) -> :class:`PreparedLyrics`. ``rom`` defaults to cutlet (only created if a
    line needs it). ``convert=False`` only cleans."""
    lines = raw.splitlines() if isinstance(raw, str) else list(raw)
    out = PreparedLyrics()
    rom = rom or CutletRomanizer()
    for line in lines:
        if not line.translate(_ZERO_WIDTH).strip():
            out.blank += 1
            continue
        text, what, removed = clean_line(line)
        if removed:
            out.lines.append(LyricLine(line.strip(), "", "removed", f"Left out: {what}"))
            continue
        if convert and contains_japanese(text):
            try:
                rm = romanize_line(text, rom)
            except Exception as e:  # a dictionary problem must not lose the lyrics
                out.lines.append(LyricLine(line.strip(), "", "converted", "Could not convert this line.",
                                           f"The Japanese converter failed ({type(e).__name__}). "
                                           "Please type how this line is sung."))
                continue
            note = "Converted to romaji" + (f" ({what})" if what else "")
            out.lines.append(LyricLine(line.strip(), rm, "converted", note, line_warning(rm)))
        elif what:
            out.lines.append(LyricLine(line.strip(), text, "cleaned", what[0].upper() + what[1:]))
        else:
            out.lines.append(LyricLine(line.strip(), text, "plain"))
    return out
