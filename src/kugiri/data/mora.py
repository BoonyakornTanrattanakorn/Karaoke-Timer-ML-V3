"""Karaoke Mugen syllables -> phonetic mora tokens.

Timing only depends on *sound*, so the vocabulary is phonetic (Hepburn-like), derived from
the romaji spelling, not from kana orthography (``wa`` is ``wa`` whether written は or わ).

Main API
--------
``line_to_mora(line)``      context-aware conversion of a whole :class:`~kugiri.types.Line`
``syllable_to_mora(text)``  one syllable (optionally with the next syllable for context)
``kana_to_mora(text)``      pure kana string -> tokens
``MoraStats``               counters / report helper for surveys

Conventions (see the module-level tables and ``docs`` in the final report):

* every written vowel letter is one mora: ``rou`` -> ro u, ``kaa`` -> ka a; macron / circumflex
  vowels are doubled (``kō`` -> ko o); ``ou`` is NOT normalised to ``oo``.
* ``N`` = moraic n, ``Q`` = sokuon.  ``Q`` is emitted for written geminates (``kko``, ``tchi``)
  and for a lone consonant syllable that duplicates the next syllable's onset (``t|te``).
* Kunrei spellings are mapped to the Hepburn phonetic token (si->shi, ti->chi, tu->tsu,
  hu->fu, zi->ji, di->ji, du->zu, dzu->zu, sya->sha, tya->cha, zya->ja, ...).
* Uppercase words are English by KM convention -> ``MoraGroup(mora=[], english="ROCK")``.
  Lowercase / Title-case words that cannot be parsed as romaji (``don't``, ``beau|ti|ful``)
  are English too (``english_inferred`` in the stats).
* Anything that cannot be converted -> ``ok=False`` (never raises).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from kugiri.types import Line, MoraGroup, Syllable

# --------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------

_VOWELS = "aiueo"

_PALATAL = ["ky", "gy", "ny", "hy", "by", "py", "my", "ry"]

MORA_VOCAB: list[str] = (
    list("aiueo")
    + ["ka", "ki", "ku", "ke", "ko"]
    + ["ga", "gi", "gu", "ge", "go"]
    + ["sa", "su", "se", "so"]
    + ["shi", "sha", "shu", "she", "sho"]
    + ["za", "zu", "ze", "zo"]
    + ["ji", "ja", "ju", "je", "jo"]
    + ["ta", "te", "to", "ti"]
    + ["chi", "cha", "chu", "che", "cho"]
    + ["tsu"]
    + ["da", "de", "do", "di"]
    + ["na", "ni", "nu", "ne", "no"]
    + ["ha", "hi", "he", "ho"]
    + ["fu", "fa", "fi", "fe", "fo"]
    + ["ba", "bi", "bu", "be", "bo"]
    + ["pa", "pi", "pu", "pe", "po"]
    + ["ma", "mi", "mu", "me", "mo"]
    + ["ya", "yu", "yo", "ye"]
    + ["ra", "ri", "ru", "re", "ro"]
    + ["wa", "wo", "wi", "we"]
    + [p + v for p in _PALATAL for v in "aou"]
    + ["N", "Q"]
)
vocab_index: dict[str, int] = {m: i for i, m in enumerate(MORA_VOCAB)}
assert len(vocab_index) == len(MORA_VOCAB), "duplicate token in MORA_VOCAB"

# --------------------------------------------------------------------------------------
# Romaji spelling -> token table
# --------------------------------------------------------------------------------------


def _build_table() -> dict[str, str]:
    t: dict[str, str] = {}
    for sp, ph in [("k", "k"), ("g", "g"), ("z", "z"), ("d", "d"), ("n", "n"), ("h", "h"),
                   ("b", "b"), ("p", "p"), ("m", "m"), ("r", "r"), ("l", "r"),  # "la" = scat -> ra
                   ("s", "s"), ("t", "t"), ("f", "f"), ("j", "j"), ("sh", "sh"), ("ch", "ch")]:
        for v in _VOWELS:
            t[sp + v] = ph + v
    # only the combinations that exist as tokens survive the final filter below
    for v in "aou":
        t["y" + v] = "y" + v
    t["wa"] = "wa"
    t["wo"] = "wo"
    t["tsu"] = "tsu"
    # Kunrei / Nihon-shiki -> Hepburn phonetic
    t.update({"si": "shi", "ti": "chi", "tu": "tsu", "hu": "fu", "zi": "ji", "di": "ji",
              "du": "zu", "dzu": "zu", "dzi": "ji"})
    # palatalised rows: kya gya nya hya bya pya mya rya (+ lya -> rya)
    for sp, ph in [("k", "ky"), ("g", "gy"), ("n", "ny"), ("h", "hy"), ("b", "by"),
                   ("p", "py"), ("m", "my"), ("r", "ry"), ("l", "ry")]:
        for v in "aou":
            t[sp + "y" + v] = ph + v
    # Kunrei / alternative palatal spellings -> Hepburn
    for sp, ph in [("sy", "sh"), ("shy", "sh"), ("ty", "ch"), ("cy", "ch"), ("chy", "ch"),
                   ("zy", "j"), ("jy", "j"), ("dy", "j")]:
        for v in "aou":
            t[sp + v] = ph + v if ph != "j" else "j" + v
    t["sye"] = "she"
    t["tye"] = "che"
    t["zye"] = "je"
    t["jye"] = "je"
    # keep vowel-initial entries out (vowels are handled separately)
    bad = [k for k, v in t.items() if v not in vocab_index]
    for k in bad:
        del t[k]
    return t


_TABLE = _build_table()
_MAX_KEY = max(len(k) for k in _TABLE)
_CONSONANTS = set("bcdfghjklmnpqrstvwxyz")
# bare onsets that may be timed as their own syllable before a vowel syllable ("g|a" = ga)
_ONSETS = {"k", "g", "s", "sh", "z", "j", "t", "ch", "ts", "d", "n", "h", "f", "b", "p", "m", "y",
           "r", "l", "w", "ky", "gy", "ny", "hy", "by", "py", "my", "ry", "sy", "ty", "zy", "jy",
           "dy", "cy"}
# letters that may be doubled to write a sokuon
_GEMINABLE = set("kgsztdhbpfjcrvw")

# vowel to restore when a vowel is written as an apostrophe (devoiced: des' -> de su)
_ELIDE = {"sh": "shi", "ch": "chi", "j": "ji", "t": "to", "d": "do", "h": "hi", "ts": "tsu",
          "k": "ku", "g": "gu", "s": "su", "z": "zu", "f": "fu", "b": "bu", "p": "pu",
          "m": "mu", "r": "ru", "y": "yu", "w": "wa"}

_WS = " \t\r\n\u00a0\u3000\u200b\u200c\u200d\ufeff\u2060"
# English words that happen to parse as romaji (wa-N-na) when written in lower / Title case
_ENGLISH_PARSEABLE = {"wanna", "gonna", "gotta", "gimme", "lemme", "kinda"}
_INTERJ = re.compile(r"^[AIUEO]+H?$")  # AH OH OOH UH A O ... uppercase but Japanese vowel sounds
_HOMOGLYPH = {"а": "a", "е": "e", "о": "o", "і": "i", "с": "c", "р": "p", "х": "x", "у": "y",
              "А": "A", "Е": "E", "О": "O", "І": "I", "С": "C", "Р": "P", "Х": "X", "У": "Y"}
_LONG_CHARS = {"ー", "―", "─"}  # long-vowel marks (ー, horizontal bar, box line)

# --------------------------------------------------------------------------------------
# Kana
# --------------------------------------------------------------------------------------

_KANA_BASE = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "ゐ": "i", "ゑ": "e", "を": "wo", "ん": "N",
    "ゔ": "bu",  # ヴ ~ bu (only 4 occurrences in the whole corpus)
    "ゕ": "ka", "ゖ": "ke",
}
_SMALL_VOWEL = {"ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o"}
_SMALL_YA = {"ゃ": "a", "ゅ": "u", "ょ": "o"}
_YOON_PREFIX = {"き": "ky", "ぎ": "gy", "し": "sh", "じ": "j", "ぢ": "j", "ち": "ch", "に": "ny",
                "ひ": "hy", "び": "by", "ぴ": "py", "み": "my", "り": "ry"}
# consonant kana + small vowel -> single foreign-sound token
_KANA_FOREIGN = {
    ("ふ", "ぁ"): "fa", ("ふ", "ぃ"): "fi", ("ふ", "ぇ"): "fe", ("ふ", "ぉ"): "fo",
    ("て", "ぃ"): "ti", ("で", "ぃ"): "di",
    ("う", "ぃ"): "wi", ("う", "ぇ"): "we", ("う", "ぉ"): "wo",
    ("い", "ぇ"): "ye",
    ("し", "ぇ"): "she", ("ち", "ぇ"): "che", ("じ", "ぇ"): "je", ("ぢ", "ぇ"): "je",
}
_KANA_CHARS_RE = re.compile(r"[\u3041-\u3096\u309d\u309e\u30a1-\u30f6\u30fd\u30fe]")


def _to_hiragana(ch: str) -> str:
    o = ord(ch)
    if 0x30A1 <= o <= 0x30F6:
        return chr(o - 0x60)
    if ch == "ヽ":
        return "ゝ"
    if ch == "ヾ":
        return "ゞ"
    return ch


def _is_kana(ch: str) -> bool:
    return bool(_KANA_CHARS_RE.match(ch))


def _kana_run_to_tokens(run: str) -> list[str] | None:
    """Convert a run of kana (no ー / punctuation) to tokens; None on failure."""
    h = [_to_hiragana(c) for c in run]
    out: list[str] = []
    i = 0
    n = len(h)
    while i < n:
        c = h[i]
        nxt = h[i + 1] if i + 1 < n else ""
        if c == "っ":
            out.append("Q")
            i += 1
            continue
        if c in _SMALL_VOWEL:  # stray small vowel: acts as a vowel mora
            out.append(_SMALL_VOWEL[c])
            i += 1
            continue
        if c in _SMALL_YA:  # stray small ya/yu/yo
            out.append("y" + _SMALL_YA[c])
            i += 1
            continue
        if c not in _KANA_BASE:
            return None
        if nxt in _SMALL_YA and c in _YOON_PREFIX:
            tok = _YOON_PREFIX[c] + _SMALL_YA[nxt]
            if tok not in vocab_index:
                return None
            out.append(tok)
            i += 2
            continue
        if (c, nxt) in _KANA_FOREIGN:
            out.append(_KANA_FOREIGN[(c, nxt)])
            i += 2
            continue
        out.append(_KANA_BASE[c])  # a following small vowel/ya is handled on its own turn
        i += 1
    return out


def _apply_long(tokens: list[str], prev_vowel: str | None) -> bool:
    """Append the repeat-vowel mora for a long-vowel mark. False if impossible."""
    if tokens:
        last = tokens[-1]
        if last[-1] in _VOWELS:
            tokens.append(last[-1])
            return True
        return False
    if prev_vowel:
        tokens.append(prev_vowel)
        return True
    return False


def kana_to_mora(text: str, prev_vowel: str | None = None) -> list[str] | None:
    """Convert a pure-kana string (hiragana/katakana, small kana, ッ, ー, ヴ) to mora tokens.

    Punctuation / spaces are ignored.  ``ー`` repeats the previous vowel (``prev_vowel`` is used
    if the string starts with ``ー``).  Returns ``None`` when the text contains anything that is
    not kana (kanji, latin, digits...) or a long mark that cannot be resolved.
    """
    text = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    run: list[str] = []

    def flush() -> bool:
        if run:
            toks = _kana_run_to_tokens("".join(run))
            run.clear()
            if toks is None:
                return False
            out.extend(toks)
        return True

    for ch in text:
        if ch in _LONG_CHARS:
            if not flush() or not _apply_long(out, prev_vowel):
                return None
        elif _is_kana(ch):
            run.append(ch)
        elif _is_dropped(ch):
            continue
        else:
            return None
    if not flush():
        return None
    return out


# --------------------------------------------------------------------------------------
# Character classes / analysis
# --------------------------------------------------------------------------------------


def _is_dropped(ch: str) -> bool:
    """Punctuation, symbols, whitespace, format chars: not sung -> dropped."""
    if ch in _WS:
        return True
    cat = unicodedata.category(ch)
    return cat[0] in "PSZC" or cat in ("Mn", "Mc", "Me")


@dataclass
class _Seg:
    kind: str  # latin | kana | long | hyphen | bad
    text: str = ""


@dataclass
class _Analysis:
    segs: list[_Seg] = field(default_factory=list)
    letters: str = ""  # ASCII letters, original case (for the English test)
    has_kana: bool = False
    has_bad: bool = False
    has_digit: bool = False
    has_paren: bool = False
    has_kanji: bool = False
    clean: str = ""  # cleaned text for the ``english`` field


def _analyse(text: str) -> _Analysis:
    a = _Analysis()
    text = unicodedata.normalize("NFKC", text)
    text = "".join(_HOMOGLYPH.get(c, c) for c in text)
    text = text.replace("’", "'").replace("ʼ", "'").replace("‘", "'").replace("`", "'")
    if "(" in text or ")" in text:
        a.has_paren = True
    latin: list[str] = []
    kana: list[str] = []
    clean: list[str] = []

    def flush_latin() -> None:
        if latin:
            a.segs.append(_Seg("latin", "".join(latin)))
            latin.clear()

    def flush_kana() -> None:
        if kana:
            a.segs.append(_Seg("kana", "".join(kana)))
            kana.clear()

    for ch in text:
        if ch in _LONG_CHARS:
            flush_latin()
            flush_kana()
            a.segs.append(_Seg("long"))
            continue
        if _is_kana(ch):
            flush_latin()
            kana.append(ch)
            a.has_kana = True
            clean.append(ch)
            continue
        o = ord(ch)
        if ch == "-":
            flush_latin()
            flush_kana()
            a.segs.append(_Seg("hyphen"))
            clean.append(ch)
            continue
        if ch == "'":
            if latin:
                latin.append("'")
            clean.append(ch)
            continue
        # latin letters (incl. accented): decompose, keep base, macron/circumflex double it
        if ch.isalpha() and o < 0x250 or 0x1E00 <= o <= 0x1EFF:
            d = unicodedata.normalize("NFD", ch)
            base = d[0]
            if not (base.isascii() and base.isalpha()):
                # latin letters without decomposition (ø, ß, đ ...) cannot be romaji
                flush_kana()
                a.segs.append(_Seg("bad", ch))
                a.has_bad = True
                clean.append(ch)
                continue
            flush_kana()
            a.letters += base
            marks = d[1:]
            latin.append(base.lower())
            clean.append(base)
            if "\u0304" in marks or "\u0302" in marks:  # macron / circumflex: long vowel
                if base.lower() in _VOWELS:
                    latin.append(base.lower())
            continue
        if ch.isdigit():
            flush_latin()
            flush_kana()
            a.segs.append(_Seg("bad", ch))
            a.has_bad = True
            a.has_digit = True
            clean.append(ch)
            continue
        if _is_dropped(ch) or 0x2B0 <= o <= 0x36F:
            continue  # punctuation / symbols / modifier letters; "~" = held note: no mora
        # anything else: kanji / hangul / cyrillic / other scripts
        flush_latin()
        flush_kana()
        a.segs.append(_Seg("bad", ch))
        a.has_bad = True
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" or ch == "々":
            a.has_kanji = True
        clean.append(ch)
    flush_latin()
    flush_kana()
    a.clean = re.sub(r"^[^\w']+|[^\w']+$", "", "".join(clean).strip())
    return a


# --------------------------------------------------------------------------------------
# Romaji parser
# --------------------------------------------------------------------------------------


def _parse_romaji(s: str, next_first: str, flags: list[str], is_last: bool = True) -> list[str] | None:
    """Parse one lowercase run of [a-z'] into tokens; ``next_first`` = first letters of the next
    syllable (for split sokuon / moraic m).  Returns None if unparseable."""
    out: list[str] = []
    n = len(s)
    i = 0
    nf = next_first if is_last else ""
    while i < n:
        c = s[i]
        if c == "'":
            i += 1
            continue
        if c in _VOWELS:
            out.append(c)
            i += 1
            continue
        # CV / CyV via longest match
        matched = False
        for ln in range(min(_MAX_KEY, n - i), 1, -1):
            tok = _TABLE.get(s[i:i + ln])
            if tok is not None:
                out.append(tok)
                i += ln
                matched = True
                break
        if matched:
            continue
        rest = s[i:]
        if c == "n":
            nx = s[i + 1] if i + 1 < n else ""
            if nx == "n":
                after = s[i + 2] if i + 2 < n else ""
                out.append("N")
                if after and (after in _VOWELS or after == "y"):
                    i += 1  # "nna" -> N + na
                else:
                    i += 2  # "nn" before consonant / end = a single ん
                flags.append("nn")
            elif nx == "'":
                out.append("N")
                i += 2
                flags.append("n_apostrophe")
            else:
                out.append("N")  # before a consonant / at the end
                i += 1
            continue
        if c == "m":
            nx = s[i + 1] if i + 1 < n else ""
            if i == 0 and re.fullmatch(r"m+'?", s):
                out.append("N")  # hummed "m" / "mm"
                i = n
                flags.append("hum_m")
                continue
            if nx in ("b", "p", "m"):
                out.append("N")
                i += 1
                flags.append("m_as_N")
                continue
            if i == 0 and re.fullmatch(r"m+'?", s):
                out.append("N")  # hummed "m" / "mm"
                i = n
                flags.append("hum_m")
                continue
            if re.fullmatch(r"m'?", rest) and nf[:1] in ("b", "p", "m"):
                out.append("N")
                i = n
                flags.append("m_as_N")
                continue
            return None
        if c == "h" and out and out[-1][-1] in _VOWELS and re.fullmatch(r"h+'?", rest):
            i = n  # ah / oh / uh / eh: trailing h is silent
            flags.append("silent_h")
            continue
        if c in _CONSONANTS and "'" not in rest and re.fullmatch(r"[a-z]+", rest) \
                and not any(ch in _VOWELS for ch in rest):
            # consonant-only tail: split sokuon if it duplicates the next onset
            if nf and (re.fullmatch(c + "+", rest) or rest in ("ts", "ch", "sh", "tch", "cch")):
                if nf[0] == rest[0] or (rest[0] == "t" and nf.startswith("c")):
                    out.append("Q")
                    i = n
                    flags.append("split_sokuon")
                    continue
            return None
        # devoiced vowel written as apostrophe: des' -> de su
        m = re.match(r"(sh|ch|ts|[kgszjtdhfbpmryw])'", rest)
        if m:
            out.append(_ELIDE[m.group(1)])
            i += len(m.group(0))
            flags.append("elision")
            continue
        # written geminate
        if c in _GEMINABLE and i + 1 < n and s[i + 1] == c:
            out.append("Q")
            i += 1
            flags.append("geminate")
            continue
        if c == "t" and s[i + 1:i + 3] == "ch":
            out.append("Q")
            i += 1
            flags.append("geminate")
            continue
        return None
    for tok in out:
        if tok not in vocab_index:
            return None
    return out


def _split_lead(text: str, next_join: str, flags: list[str]) -> tuple[list[str], str] | None:
    """If ``text`` ends in a bare onset that forms a CV mora with the start of ``next_join``
    (the next syllable of the same word), return (tokens of the head, onset)."""
    for ln in (3, 2, 1):
        if len(text) < ln:
            continue
        tail, head = text[-ln:], text[:-ln]
        if tail not in _ONSETS:
            continue
        if head and head[-1] not in _VOWELS:
            continue
        if tail == "n" and (head or next_join[:1] == "y"):
            continue  # in-syllable n stays ん; "n|ya" stays N + ya
        if tail == "h" and head:
            continue  # "oh|", "ah|": silent h of an interjection
        joined = tail + next_join
        if not any(len(joined[:k]) > ln and joined[:k] in _TABLE for k in (2, 3, 4)):
            continue
        toks: list[str] = []
        if head:
            h = _parse_romaji(head, "", [], is_last=False)
            if h is None:
                continue
            toks = h
        flags.append("consonant_lead")
        return toks, tail
    return None


def _first_letters(a: _Analysis | None) -> str:
    """First two lowercase latin letters of a syllable (context for split sokuon / m)."""
    if a is None:
        return ""
    for seg in a.segs:
        if seg.kind == "latin":
            return re.sub(r"[^a-z]", "", seg.text)[:2]
        if seg.kind in ("kana", "bad", "long"):
            return ""
    return ""


@dataclass
class _Result:
    tokens: list[str] | None  # None = parse failed
    kind: str  # romaji | kana | empty | kanji | fail
    flags: list[str] = field(default_factory=list)
    lead: str = ""  # onset consonant to prepend to the next syllable (``g|a``, ``it|su``)
    lead_whole: bool = False  # the syllable is only that onset: the CV mora is credited to it


def _convert(a: _Analysis, next_first: str, prev_vowel: str | None, hyphen_long: bool,
             lead: str = "", next_join: str = "") -> _Result:
    """Convert one analysed syllable.

    ``lead``: a bare onset consonant carried over from the previous syllable (``g|a`` -> ga).
    ``next_join``: first letters of the next syllable if it continues the same word; a trailing
    onset consonant here ("g" in ``g|a``, "t" in ``it|su``) is then the first half of a CV mora
    split across the two syllables: it is moved to the next syllable (``result.lead``).
    """
    flags: list[str] = []
    if a.has_paren:
        flags.append("paren")
    tokens: list[str] = []
    kind = "empty"
    segs = a.segs
    first_latin = next((k for k, sg in enumerate(segs) if sg.kind == "latin"), -1)
    last_content = max((k for k, sg in enumerate(segs) if sg.kind in ("latin", "kana")), default=-1)
    for k, sg in enumerate(segs):
        if sg.kind == "bad":
            return _Result(None, "kanji" if a.has_kanji else "fail", flags)
        if sg.kind == "latin":
            text = sg.text
            if lead and k == first_latin:
                text = lead + text
                flags.append("lead_merged")
            if next_join and k == last_content and k == len(segs) - 1:
                sp = _split_lead(text, next_join, flags)
                if sp is not None:
                    tokens.extend(sp[0])
                    return _Result(tokens, "romaji" if tokens else "empty", flags, lead=sp[1],
                                   lead_whole=not tokens and len(segs) == 1)
            toks = _parse_romaji(text, next_first, flags, is_last=(k == last_content))
            if toks is None:
                return _Result(None, "fail", flags)
            tokens.extend(toks)
            kind = "romaji"
        elif sg.kind == "kana":
            toks = _kana_run_to_tokens("".join(_to_hiragana(c) for c in sg.text))
            if toks is None:
                return _Result(None, "fail", flags)
            tokens.extend(toks)
            kind = "kana" if kind in ("empty", "kana") else kind
        elif sg.kind == "long":
            if not _apply_long(tokens, prev_vowel):
                return _Result(None, "fail", flags)
            flags.append("long_mark")
        elif sg.kind == "hyphen":
            if hyphen_long and k == len(segs) - 1 and tokens and tokens[-1][-1] in _VOWELS:
                tokens.append(tokens[-1][-1])
                flags.append("hyphen_long")
    return _Result(tokens, kind if tokens else "empty", flags)


# --------------------------------------------------------------------------------------
# Line-level API
# --------------------------------------------------------------------------------------


@dataclass
class SyllableResult:
    group: MoraGroup
    kind: str  # romaji | kana | english | english_inferred | empty | kanji | fail
    flags: list[str] = field(default_factory=list)
    text: str = ""  # raw syllable text


def _resolve_ruby(text: str) -> tuple[str, bool]:
    """KM ``base|reading`` syllables: use the reading (after '|', leading '<' stripped)."""
    if "|" not in text:
        return text, False
    base, ruby = text.split("|", 1)
    ruby = ruby.lstrip("<")
    if re.search(r"[A-Za-z\u3041-\u30ff]", ruby):
        return ruby, True
    return base, False


def _is_blank(text: str) -> bool:
    return all(c in _WS for c in text)


def _hyphen_long(raw: str, nxt_raw: str | None) -> bool:
    body = raw.rstrip(_WS)
    if not body.endswith("-"):
        return False
    if raw != raw.rstrip(_WS):
        return True  # "oh- " : hyphen then word break
    if nxt_raw is None or _is_blank(nxt_raw) or nxt_raw[0] in _WS:
        return True
    return not nxt_raw[0].isalpha()  # "BA-|DA" is a word-internal joiner, not a long vowel


def line_to_mora_detailed(line: Line) -> list[SyllableResult]:
    """Convert a line; one :class:`SyllableResult` per non-gap syllable, in order."""
    syls = line.syllables
    n = len(syls)
    eff: list[tuple[str, bool]] = []
    ana: list[_Analysis | None] = []
    blank: list[bool] = []
    for sy in syls:
        b = sy.is_gap or _is_blank(sy.text)
        blank.append(b)
        if b:
            eff.append(("", False))
            ana.append(None)
        else:
            t, r = _resolve_ruby(sy.text)
            eff.append((t, r))
            ana.append(_analyse(t))

    # next non-blank analysis for each syllable
    nxt_idx: list[int | None] = [None] * n
    nxt = None
    for k in range(n - 1, -1, -1):
        nxt_idx[k] = nxt
        if not blank[k]:
            nxt = k

    # pass 1: per-syllable conversion
    results: dict[int, _Result] = {}
    prev_vowel: str | None = None
    carry = ""
    carry_src: int | None = None
    for k in range(n):
        if blank[k]:
            carry = ""
            carry_src = None
            continue
        a = ana[k]
        assert a is not None
        j = nxt_idx[k]
        nf = _first_letters(ana[j]) if j is not None else ""
        raw_next = syls[k + 1].text if k + 1 < n else None
        hy = _hyphen_long(eff[k][0], raw_next if raw_next is None else _resolve_ruby(raw_next)[0])
        # next syllable continues this word (no whitespace in between)?
        next_join = ""
        if (j == k + 1 and syls[k].text[-1:] not in _WS and syls[j].text[:1] not in _WS
                and ana[j].segs and ana[j].segs[0].kind == "latin"
                and not eff[j][1] and not eff[k][1]):
            next_join = re.sub(r"[^a-z]", "", ana[j].segs[0].text)[:3]
        res = _convert(a, nf, prev_vowel, hy, lead=carry, next_join=next_join)
        carry_src_prev = carry_src
        if carry and carry_src is not None and res.tokens is not None:
            # "g|a": the mora "ga" starts with the consonant syllable -> credit it there
            results[carry_src].tokens = res.tokens
            results[carry_src].kind = res.kind
            res.tokens = []
            res.kind = "empty"
            res.flags.append("lead_cont")
        moved = "lead_cont" in res.flags
        carry = res.lead
        carry_src = k if res.lead_whole else None
        results[k] = res
        toks = results[carry_src_prev if moved else k].tokens
        if toks:
            lv = toks[-1][-1]
            prev_vowel = lv if lv in _VOWELS else None
        elif toks is not None and res.kind == "empty":
            pass  # punctuation-only / consonant lead: keep previous vowel context
        else:
            prev_vowel = None

    # pass 2: word-level English decision
    english: dict[int, str] = {}  # index -> kind (english | english_inferred)
    word: list[int] = []

    def close_word() -> None:
        if not word:
            return
        members = list(word)
        word.clear()
        if any(eff[k][1] for k in members):  # ruby'd words are converted from the reading
            return
        if any(ana[k].has_kana or ana[k].has_bad for k in members):  # type: ignore[union-attr]
            return
        letters = "".join(ana[k].letters for k in members)  # type: ignore[union-attr]
        if not letters:
            return
        if letters.isupper() and not _INTERJ.match(letters):
            for k in members:
                english[k] = "english"
        elif letters.lower() in _ENGLISH_PARSEABLE or (
                any(results[k].tokens is None for k in members) and len(letters) >= 2):
            for k in members:
                english[k] = "english_inferred"

    prev_open = False
    for k in range(n):
        if blank[k]:
            close_word()
            prev_open = False
            continue
        raw = syls[k].text
        if prev_open and raw[:1] in _WS:
            close_word()
        word.append(k)
        prev_open = True
        if raw[-1:] in _WS:
            close_word()
            prev_open = False
    close_word()

    out: list[SyllableResult] = []
    for k in range(n):
        if blank[k]:
            continue
        res = results[k]
        a = ana[k]
        assert a is not None
        raw = syls[k].text
        if k in english and a.clean and re.search(r"[A-Za-z]", a.clean):
            g = MoraGroup(syllable_index=k, mora=[], english=a.clean, ok=True)
            out.append(SyllableResult(g, english[k], res.flags, raw))
            continue
        if res.tokens is None:
            g = MoraGroup(syllable_index=k, mora=[], english=None, ok=False)
            out.append(SyllableResult(g, res.kind, res.flags, raw))
        else:
            g = MoraGroup(syllable_index=k, mora=list(res.tokens), english=None, ok=True)
            fl = list(res.flags)
            if eff[k][1]:
                fl.append("ruby")
            out.append(SyllableResult(g, res.kind, fl, raw))
    return out


def line_to_mora(line: Line) -> list[MoraGroup]:
    """Context-aware conversion of a line: one :class:`MoraGroup` per non-gap syllable."""
    try:
        out = []
        for r in line_to_mora_detailed(line):
            g = r.group
            g.text, g.kind, g.flags = r.text, r.kind, list(r.flags)
            out.append(g)
        return out
    except Exception:  # never raise: fall back to "failed" groups
        return [MoraGroup(syllable_index=k, mora=[], english=None, ok=False, text=s.text, kind="fail")
                for k, s in enumerate(line.syllables) if not (s.is_gap or _is_blank(s.text))]


def syllable_to_mora(text: str, next_text: str | None = None) -> MoraGroup:
    """Convert one syllable in isolation (``next_text`` gives the split-sokuon context)."""
    syls = [Syllable(text=text, start_ms=0, end_ms=0)]
    if next_text is not None:
        syls.append(Syllable(text=next_text, start_ms=0, end_ms=0))
    res = line_to_mora_detailed(Line(0, 0, 0, "", "", syls))
    if res and res[0].group.syllable_index == 0:
        return res[0].group
    return MoraGroup(syllable_index=0, mora=[], english=None, ok=True)  # blank syllable


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------

_KANA_OR_KANJI = re.compile(r"[\u3041-\u30ff\u4e00-\u9fff\u3400-\u4dbf]")


@dataclass
class MoraStats:
    """Counters for conversion surveys.  ``add_line`` converts and records in one go."""

    n_syllables: int = 0  # non-gap syllables
    kinds: Counter = field(default_factory=Counter)  # kind -> n
    flags: Counter = field(default_factory=Counter)
    tokens: Counter = field(default_factory=Counter)
    failures: Counter = field(default_factory=Counter)  # raw text -> n (ok=False)
    inferred_english: Counter = field(default_factory=Counter)
    n_cjk_syllables: int = 0  # syllables whose raw text contains kana/kanji
    n_cjk_ok: int = 0
    cjk_failures: Counter = field(default_factory=Counter)

    def add_results(self, results: list[SyllableResult]) -> None:
        for r in results:
            self.n_syllables += 1
            self.kinds[r.kind] += 1
            for f in set(r.flags):
                self.flags[f] += 1
            for t in r.group.mora:
                self.tokens[t] += 1
            if not r.group.ok:
                self.failures[r.text.strip()] += 1
            if r.kind == "english_inferred":
                self.inferred_english[r.text.strip()] += 1
            if _KANA_OR_KANJI.search(r.text):
                self.n_cjk_syllables += 1
                if r.group.ok:
                    self.n_cjk_ok += 1
                else:
                    self.cjk_failures[r.text.strip()] += 1

    def add_line(self, line: Line) -> list[MoraGroup]:
        res = line_to_mora_detailed(line)
        self.add_results(res)
        return [r.group for r in res]

    def merge(self, other: "MoraStats") -> None:
        self.n_syllables += other.n_syllables
        self.n_cjk_syllables += other.n_cjk_syllables
        self.n_cjk_ok += other.n_cjk_ok
        for name in ("kinds", "flags", "tokens", "failures", "inferred_english", "cjk_failures"):
            getattr(self, name).update(getattr(other, name))

    @property
    def n_ok(self) -> int:
        return self.n_syllables - self.kinds["fail"] - self.kinds["kanji"]

    @property
    def n_english(self) -> int:
        return self.kinds["english"] + self.kinds["english_inferred"]

    def summary(self) -> dict[str, float]:
        n = max(self.n_syllables, 1)
        return {
            "syllables": self.n_syllables,
            "ok_pct": 100 * self.n_ok / n,
            "english_pct": 100 * self.n_english / n,
            "english_upper_pct": 100 * self.kinds["english"] / n,
            "english_inferred_pct": 100 * self.kinds["english_inferred"] / n,
            "empty_pct": 100 * self.kinds["empty"] / n,
            "fail_pct": 100 * (self.kinds["fail"] + self.kinds["kanji"]) / n,
        }
