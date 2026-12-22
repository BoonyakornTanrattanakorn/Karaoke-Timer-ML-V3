"""Karaoke Mugen's spelling rules for the lyrics of a Japanese song.

From https://docs.karaokes.moe/contrib-guide/create-karaoke/ (karaoke, advanced-timing, karaoke-advanced); where the
guide leaves room, what its timers do in 24,234 Japanese scripts decides (``kugiri/output/km_words.tsv``).

Made at once, and noted on the line so the review window shows it:

* particles: ``o`` -> ``wo``, ``e`` -> ``he``, ``ha`` -> ``wa`` (the last only if the text never writes ``wa``);
* Japanese in lower case, English in CAPITALS (also what the timing model was trained on).

Only suggested, because a program cannot be sure (:class:`~kugiri.app.lyrics.Suggestion`):

* English written the Japanese way (``beddo`` -> ``BED``), found through the English word that the converter's
  dictionary gives for the katakana spelling;
* words that look like English but are also Japanese or unknown;
* the apostrophe of ``kon'ya`` / ``ren'ai``, which shows that ``n`` ends a syllable.

A song that is not mostly Japanese is left alone.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from functools import lru_cache

from kugiri.app.lyrics import LyricLine, PreparedLyrics, Suggestion, contains_japanese
from kugiri.output.english import km_words, split_english
from kugiri.output.syllabify import _parse_moras

NATIVE = 100  # a word seen this often in lower case is Japanese, whatever its katakana could mean (mai, shou)
LONG_LINE = 48  # characters; 99% of the Karaoke Mugen lines are shorter
_WORD = re.compile(r"[A-Za-z\u00c0-\u024f]+(?:['\u2019][A-Za-z\u00c0-\u024f]+)*['\u2019]?")
_PARTICLES = {"no", "to", "ni", "de", "wa", "ga", "mo", "ya", "ka", "he", "wo", "na", "yo", "ne", "e", "o"}
_KEEP_CASE = re.compile(r"[A-Z]\Z")  # a single capital: I, A, X


# --------------------------------------------------------------------------------------
# Which language is a word?
# --------------------------------------------------------------------------------------


def _low(word: str) -> str:
    return word.lower().replace("\u2019", "'").strip("'")


def is_romaji(word: str, v: bool = True) -> bool:
    """Can the word be read as Japanese mora? ``v``: also with ``v`` (``randevuu``: ``vu`` is \u30f4)."""
    s = "".join(c for c in unicodedata.normalize("NFD", _low(word)) if c == "'" or c.isalpha())
    return bool(s) and _parse_moras(re.sub(r"v(?=[aiueo])", "b", s) if v else s) is not None


def _counts(word: str) -> tuple[int, int]:
    eng, jap, _ = km_words()
    w = _low(word)
    return eng.get(w, (0, ""))[0], jap.get(w, 0)


def looks_japanese(word: str) -> bool:
    e, j = _counts(word)
    return is_romaji(word) and j >= e


def surely_english(word: str) -> bool:
    """Not readable as Japanese and used as English by Karaoke Mugen."""
    e, j = _counts(word)
    return e >= 3 and e > j and not is_romaji(word, v=False)


def is_japanese_song(lines: list[str]) -> bool:
    ws = [w for t in lines for w in _WORD.findall(t)]
    return bool(ws) and sum(looks_japanese(w) for w in ws) >= 0.5 * len(ws)


# --------------------------------------------------------------------------------------
# Loanwords
# --------------------------------------------------------------------------------------

_ROWS = {"": "\u30a2\u30a4\u30a6\u30a8\u30aa", "k": "\u30ab\u30ad\u30af\u30b1\u30b3", "g": "\u30ac\u30ae\u30b0\u30b2\u30b4",
         "s": "\u30b5\u30b7\u30b9\u30bb\u30bd", "z": "\u30b6\u30b8\u30ba\u30bc\u30be", "t": "\u30bf \u30c4\u30c6\u30c8", "d": "\u30c0 \u30c5\u30c7\u30c9",
         "n": "\u30ca\u30cb\u30cc\u30cd\u30ce", "h": "\u30cf\u30d2\u30d5\u30d8\u30db", "b": "\u30d0\u30d3\u30d6\u30d9\u30dc", "p": "\u30d1\u30d4\u30d7\u30da\u30dd",
         "m": "\u30de\u30df\u30e0\u30e1\u30e2", "y": "\u30e4 \u30e6 \u30e8", "r": "\u30e9\u30ea\u30eb\u30ec\u30ed", "l": "\u30e9\u30ea\u30eb\u30ec\u30ed", "w": "\u30ef   \u30f2"}
_KATA = {c + v: k for c, row in _ROWS.items() for v, k in zip("aiueo", row) if k != " "}
_KATA |= {"shi": "\u30b7", "chi": "\u30c1", "tsu": "\u30c4", "fu": "\u30d5", "ji": "\u30b8", "ti": "\u30c6\u30a3", "di": "\u30c7\u30a3", "she": "\u30b7\u30a7", "che": "\u30c1\u30a7",
          "je": "\u30b8\u30a7", "wi": "\u30a6\u30a3", "we": "\u30a6\u30a7", "ye": "\u30a4\u30a7", "vu": "\u30f4"}
_KATA |= {c + v: b + s for c, b in (("f", "\u30d5"), ("v", "\u30f4")) for v, s in zip("aieo", "\u30a1\u30a3\u30a7\u30a9")}
_KATA |= {c + v: b + s for c, b in (("sh", "\u30b7"), ("ch", "\u30c1"), ("j", "\u30b8"), ("ky", "\u30ad"), ("gy", "\u30ae"), ("ny", "\u30cb"), ("hy", "\u30d2"),
                                    ("by", "\u30d3"), ("py", "\u30d4"), ("my", "\u30df"), ("ry", "\u30ea"), ("dy", "\u30c7"), ("ty", "\u30c1"), ("sy", "\u30b7"), ("jy", "\u30b8"))
          for v, s in zip("auo", "\u30e3\u30e5\u30e7")}


def to_katakana(word: str) -> str | None:
    """Romaji -> the katakana a loanword would have (long vowels as \u30fc); None if it is not romaji."""
    s, out, i, last = _low(word).replace("'", ""), "", 0, ""
    while i < len(s):
        c = s[i]
        if c == last and c in "aiueo":
            out, i, last = out + "\u30fc", i + 1, ""
            continue
        hit = next((s[i:i + n] for n in (3, 2, 1) if s[i:i + n] in _KATA), None)
        if hit:
            out, i, last = out + _KATA[hit], i + len(hit), hit[-1]
        elif c == "n":
            out, i, last = out + "\u30f3", i + 1, ""
        elif s[i + 1:i + 2] == c or s[i:i + 3] == "tch":
            out, i, last = out + "\u30c3", i + 1, ""
        else:
            return None
    return out


class LoanWords:
    """Katakana -> English through the dictionary of the lyrics converter (UniDic writes ``\u30d9\u30c3\u30c9-bed``)."""

    def __init__(self) -> None:
        self._tagger = None

    def _nodes(self, kana: str) -> list[list[tuple[str, str]]]:
        if self._tagger is None:
            import fugashi
            import unidic_lite

            self._tagger = fugashi.Tagger(f'-d "{unidic_lite.DICDIR}"')
        return [[(n.surface, n.feature.lemma or "") for n in path] for path in self._tagger.nbestToNodeList(kana, 6)]

    def english(self, kana: str) -> str:
        """The English word(s), lower case, or ""."""
        eng = km_words()[0]
        for path in self._nodes(kana):
            words = [m.group(1).lower() if (m := re.search(r"-([A-Za-z]{2,})\Z", lemma)) else "" for _, lemma in path]
            if not all(words):
                continue
            if kana[-1] in "\u30c4\u30ba" and words[-1] + "s" in eng:  # \u30d5\u30eb\u30fc\u30c4: fruits, the dictionary has the singular
                words[-1] += "s"
            joined = "".join(words)
            text = joined if joined in eng else " ".join(words)
            if text != joined and any(len(s) < 3 for s, _ in path):  # short pieces fit anything: \u30b5\u30f3+\u30b9\u30fc
                continue
            if min(eng.get(w, (0, ""))[0] for w in text.split(" ")) < 3:
                continue
            # \u30b0\u30ed is not "grotesque": a short form is not the English word
            if sum(len(split_english(w)) for w in text.split(" ")) > len(kana) or len(text) > 2.2 * len(kana) + 2:
                continue
            return text
        return ""


_LOAN = LoanWords()


@lru_cache(maxsize=4096)
def loanword(word: str) -> str:
    """``beddo`` -> ``BED``; "" if the word is ordinary Japanese or its English is not known."""
    e, j = _counts(word)
    w = _low(word)
    if len(w) < 3 or e > j or j >= NATIVE:
        return ""
    tries = {w, w.replace("ou", "oo").replace("ei", "ee"), w.replace("v", "b")}
    found = ""
    for t in sorted(tries, key=lambda t: (t != w, t)):
        kana = to_katakana(t)
        # ou / ei as long vowels only in longer words: short ones are Chinese readings (shou, seiki)
        if kana and len(kana) >= (4 if t != w and "v" not in w else 2):
            try:
                found = _LOAN.english(kana)
            except Exception:  # dictionary missing or broken: no suggestion, never an error
                return ""
        if found:
            break
    # a word that Karaoke Mugen writes in Japanese more often than it writes the English one is Japanese
    if not found or j > 0.5 * min(_counts(p)[0] for p in found.split(" ")):
        return ""
    return found.upper()


# --------------------------------------------------------------------------------------
# Rules for one line
# --------------------------------------------------------------------------------------


def _swap(text: str, spans: list[tuple[int, int, str]]) -> str:
    for a, b, new in sorted(spans, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def fix_particles(text: str, ha: bool = False) -> str:
    """Particles standing alone after a Japanese word. ``ha``: this text writes the topic particle as ``ha``."""
    ms = list(_WORD.finditer(text))
    new = {"o": "wo", "e": "he"} | ({"ha": "wa"} if ha else {})
    spans = []
    for p, m in zip(ms, ms[1:]):
        w, before = m.group(0), p.group(0)
        if w in new and text[p.end():m.start()].isspace() and before.lower() != w and looks_japanese(before) \
                and len(before) + (before in ("ni", "to", "de")) > 1:
            spans.append((m.start(), m.end(), new[w]))
    return _swap(text, spans)


def fix_case(text: str) -> tuple[str, list[Suggestion]]:
    """Japanese lower case, English CAPITALS. Second value: words left for a person to decide."""
    ms = list(_WORD.finditer(text))
    words = [m.group(0) for m in ms]
    eng = [surely_english(w) or (w.isupper() and len(w) > 1 and _counts(w)[0] >= 3 and _counts(w)[1] < 20 * _counts(w)[0])
           for w in words]
    sure = list(eng)
    for _ in words:  # "you", "me", "are" are romaji too: English if an English word is next to them
        for i, w in enumerate(words):
            e, j = _counts(w)
            if not eng[i] and w.lower() not in _PARTICLES and e >= 20 and j <= 2 * e:
                eng[i] = any(eng[k] for k in (i - 1, i + 1) if 0 <= k < len(words))
    # "to", "no" between English words may be either (LOVE no STORY, NICE TO MEET): English only if the whole line is
    if any(eng) and all(e or _KEEP_CASE.match(w) or _counts(w)[0] >= 20 for e, w in zip(eng, words)) \
            and sum(eng) >= 0.6 * len(words) and not (len(words) <= 3 and any(w.lower() in _PARTICLES for w in words)):
        eng = [True] * len(words)
    spans, ask = [], []
    for m, w, e, s in zip(ms, words, eng, sure):
        if _KEEP_CASE.match(w):
            continue
        if e:
            if not w.isupper():
                spans.append((m.start(), m.end(), w.upper()))
        elif is_romaji(w) and looks_japanese(w):
            if w != w.lower():
                spans.append((m.start(), m.end(), w.lower()))
        elif not w.isupper() and re.search(r"[aeiouy]", w.lower()):
            n = _counts(w)[0]
            if not is_romaji(w) or n >= 20:
                ask.append(Suggestion(w, w.upper(), "English?" if n else "not Japanese spelling: English?"))
    return _swap(text, spans), ask


def suggest(text: str) -> list[Suggestion]:
    out: list[Suggestion] = []
    fixed = {w.replace("'", ""): w for w in km_words()[2]}
    words = _WORD.findall(text)
    for w, after in zip(words, [*words[1:], ""]):
        if w.isupper() or any(s.old == w for s in out):
            continue
        if w == "wan" and after in ("tsuu", "tuu", "TWO"):  # alone it is a dog
            out.append(Suggestion(w, "ONE", "English word"))
            continue
        if w in fixed:
            out.append(Suggestion(w, fixed[w], "shows where the n belongs"))
        elif en := loanword(w):
            out.append(Suggestion(w, en, "English word"))
    return out



# --------------------------------------------------------------------------------------
# Whole text
# --------------------------------------------------------------------------------------


def apply_guidelines(prepared: PreparedLyrics) -> PreparedLyrics:
    """Certain changes are made (and noted on the line); uncertain ones become ``LyricLine.suggestions``."""
    texts = [ln.text for ln in prepared.lines if ln.text]
    if not is_japanese_song(texts):
        return prepared
    letters = "".join(c for t in texts for c in t if c.isalpha())
    shout = sum(c.isupper() for c in letters) > 0.9 * len(letters)  # everything in capitals says nothing about English
    ws = [w for t in texts for w in _WORD.findall(t.lower())]
    ha = ws.count("ha") >= 2 and "wa" not in ws
    return replace(prepared, lines=[_line(ln, shout, ha) if ln.text and not contains_japanese(ln.text) else ln
                                    for ln in prepared.lines])


def long_warning(text: str) -> str:
    return f"Long line ({len(text)} characters). Consider splitting it in two." if len(text) > LONG_LINE else ""


def _line(ln: LyricLine, shout: bool, ha: bool) -> LyricLine:
    start = ln.text.lower() if shout else ln.text
    cased, ask = fix_case(start)
    # letters scattered with filler characters ("ki   e") are pieces of words, not particles
    text = cased if "filler" in ln.note else fix_particles(cased, ha)
    notes = (["Japanese in lower case, English in capitals"] if cased != ln.text else []) \
        + (["particles as Karaoke Mugen writes them"] if text != cased else [])
    warn = ln.warn or long_warning(text)
    sug = suggest(text)
    sug += [s for s in ask if all(s.old != x.old for x in sug)]
    note = ", ".join([x for x in [ln.note, *notes] if x])
    return replace(ln, text=text, kind="cleaned" if ln.kind == "plain" and text != ln.text else ln.kind,
                   note=note[:1].upper() + note[1:], warn=warn, suggestions=sug)


def accept(text: str, s: Suggestion) -> str:
    """``text`` with every whole-word ``s.old`` replaced by ``s.new``."""
    return re.sub(rf"(?<![\w']){re.escape(s.old)}(?![\w'])", lambda _: s.new, text)


def readings(used: list[Suggestion]) -> dict[str, str]:
    """Accepted loanwords -> how they are sung (``{"BED": "beddo"}``), for the timing."""
    return {s.new: s.old.lower() for s in used if s.new.isupper() and " " not in s.new and is_romaji(s.old, v=False)}


def accept_all(prepared: PreparedLyrics) -> PreparedLyrics:
    """Take every suggestion (command line use, where nobody can be asked)."""
    out = []
    for ln in prepared.lines:
        text = ln.text
        for s in ln.suggestions:
            text = accept(text, s)
        kind = "cleaned" if ln.kind == "plain" and text != ln.text else ln.kind
        out.append(replace(ln, text=text, kind=kind, suggestions=[]))
    return replace(prepared, lines=out)
