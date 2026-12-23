"""Plain lyrics -> Karaoke-Mugen-style syllable units (one unit ~ one ``\\k`` block).

Input is one string per lyric line. Romaji (Hepburn / Kunrei, macrons, ``n'``) and kana are split to
mora; English words (UPPER CASE, or anything that is not romaji) are cut as Karaoke Mugen's timers cut them
(:mod:`kugiri.output.english`; ``english="whole"`` keeps each in one unit). The concatenation of the unit texts is always exactly the input line, so nothing is lost or invented;
the whitespace that ends a word stays at the end of its last unit (KM convention: ``ki|mi |no``).

Romaji uses the mora table of :mod:`kugiri.data.mora` (``_TABLE``: CV, CyV, Kunrei spellings); the
mora sequence is cross-checked against ``mora._parse_romaji`` (:func:`check_against_mora`).
Defaults follow what the KM references do (measured on the pilot songs, see ``scripts``/the report):

* ``n_mode="attach"``    moraic n stays with the mora before it (``kan|ja``); ``"separate"`` gives ``ka|n|ja``;
* ``q_mode="attach_prev"`` a geminate is split between the two consonants, the first stays with the mora
                          before it (``kak|ka``); ``"separate"`` gives ``ka|k|ka``, ``"attach_next"`` ``ka|kka``;
                          at the start of a word it stays with the mora after it (``tte``), as KM does in 9 of 10;
* ``merge``              vowel pairs kept in one unit. KM keeps ``ou`` / ``aa`` / ``ee`` / ``uu`` together
                          more often than not and splits the rest (``ai``, ``ei``, ``oi`` ...); the default
                          is the best F1 against the pilot references.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

from kugiri.data import mora as M
from kugiri.output.english import fit_to_sounds, split_english

DEFAULT_MERGE: frozenset[str] = frozenset({"ou", "aa", "ee", "uu"})
_VOWELS = "aiueo"
_SMALL_YA = set("ゃゅょャュョ")
_SMALL_VOWEL = set("ぁぃぅぇぉァィゥェォ")


_ELISION = re.compile(r"(sh|ch|ts|[kgszjtdhfbpmryw])'")


@dataclass
class Unit:
    text: str  # raw text of the unit (includes trailing whitespace of the word)
    kind: str  # romaji | kana | english | other
    mora: list[str] = field(default_factory=list)  # phonetic mora of the unit (romaji / kana); [] otherwise
    ok: bool = True  # False: could not be parsed (kept as one unit)
    say: str = ""  # what is sung if it is not what is shown (``text``): BED sung be|d|do; see ``readings``


# --------------------------------------------------------------------------------------
# Romaji
# --------------------------------------------------------------------------------------


def _letters(word: str) -> tuple[list[tuple[str, int]], set[int]]:
    """Word -> [(lowercase ascii letter or "'", index of the original char)], and the original indices
    of chars that carry no sound (punctuation, hyphens). Macron/circumflex vowels give two letters
    that share one original index."""
    out: list[tuple[str, int]] = []
    glue: set[int] = set()
    for i, ch in enumerate(word):
        if ch in "'’‘`ʼ":
            out.append(("'", i))
            continue
        d = unicodedata.normalize("NFD", ch)
        base = d[0].lower()
        if base.isascii() and base.isalpha():
            out.append((base, i))
            if base in _VOWELS and ("\u0304" in d[1:] or "\u0302" in d[1:]):
                out.append((base, i))
        else:
            glue.add(i)
    return out, glue


def _parse_moras(s: str) -> list[tuple[int, int, str]] | None:
    """Letters of one word -> [(start, end, token)] covering every letter (None if unparseable).
    Mirrors ``mora._parse_romaji`` but keeps letter positions. Apostrophes are consumed as part of the
    mora they follow."""
    out: list[tuple[int, int, str]] = []
    n = len(s)
    i = 0
    while i < n:
        c = s[i]
        if c == "'":
            if out:
                out[-1] = (out[-1][0], i + 1, out[-1][2])
                i += 1
                continue
            return None
        if c in _VOWELS:
            out.append((i, i + 1, c))
            i += 1
            continue
        hit = None
        for ln in range(min(M._MAX_KEY, n - i), 1, -1):
            tok = M._TABLE.get(s[i:i + ln])
            if tok is not None:
                hit = (ln, tok)
                break
        if hit:
            out.append((i, i + hit[0], hit[1]))
            i += hit[0]
            continue
        m = _ELISION.match(s, i)
        if m:  # devoiced vowel written as an apostrophe: des' -> de su
            out.append((i, m.end(), M._ELIDE[m.group(1)]))
            i = m.end()
            continue
        nx = s[i + 1] if i + 1 < n else ""
        if c == "n":
            if nx == "n":
                after = s[i + 2] if i + 2 < n else ""
                if after and (after in _VOWELS or after == "y"):
                    out.append((i, i + 1, "N"))  # nna -> N + na
                    i += 1
                else:
                    out.append((i, i + 2, "N"))  # nn before a consonant / at the end: one ん
                    i += 2
            else:
                out.append((i, i + 1, "N"))
                i += 1
            continue
        if c == "m" and nx in ("b", "p", "m"):
            out.append((i, i + 1, "N"))
            i += 1
            continue
        if c == "h" and out and out[-1][2][-1] in _VOWELS and re.fullmatch(r"h+'?", s[i:]):
            out[-1] = (out[-1][0], n, out[-1][2])  # ah / oh: silent trailing h
            break
        if c in M._GEMINABLE and nx == c:
            out.append((i, i + 1, "Q"))
            i += 1
            continue
        if c == "t" and s[i + 1:i + 3] == "ch":
            out.append((i, i + 1, "Q"))
            i += 1
            continue
        return None
    return out


def _groups(moras: list[tuple[int, int, str]], n_mode: str, q_mode: str, merge: frozenset[str]) -> list[list[int]]:
    """Mora indices -> units according to the policy."""
    groups: list[list[int]] = []
    pending_q = False
    for k, (_, _, tok) in enumerate(moras):
        if tok == "Q":
            if q_mode == "attach_prev" and groups:
                groups[-1].append(k)
            elif q_mode in ("attach_next", "attach_prev"):  # nothing before it: a word that begins with "tte"
                groups.append([k])
                pending_q = True
            else:
                groups.append([k])
            continue
        if pending_q:
            groups[-1].append(k)
            pending_q = False
            continue
        if tok == "N" and n_mode == "attach" and groups:
            groups[-1].append(k)
            continue
        if tok in _VOWELS and groups:
            prev = moras[groups[-1][-1]][2]
            if prev not in ("N", "Q") and (prev[-1] + tok) in merge:
                groups[-1].append(k)
                continue
        groups.append([k])
    return groups


def split_romaji_word(word: str, *, n_mode: str = "attach", q_mode: str = "attach_prev",
                      merge: frozenset[str] = DEFAULT_MERGE) -> list[Unit] | None:
    """One whitespace-free romaji word -> units whose texts concatenate to ``word`` (None: not romaji)."""
    letters, glue = _letters(word)
    if not letters:
        return None
    s = "".join(c for c, _ in letters)
    moras = _parse_moras(s)
    if moras is None:
        return None
    groups = _groups(moras, n_mode, q_mode, merge)
    # a macron / circumflex vowel is one character for two mora: it cannot be cut, so such a unit
    # stays joined with the one before it
    fixed: list[list[int]] = []
    for g in groups:
        if fixed and letters[moras[g[0]][0]][1] == letters[moras[fixed[-1][-1]][1] - 1][1]:
            fixed[-1].extend(g)
        else:
            fixed.append(list(g))
    groups = fixed
    # original-character span of every unit: from the first letter of its first mora to just before the
    # first letter of the next unit; leading glue goes to the first unit, other glue trails the previous one
    starts = [letters[moras[g[0]][0]][1] for g in groups]
    starts[0] = 0
    out: list[Unit] = []
    for gi, g in enumerate(groups):
        a = starts[gi]
        b = starts[gi + 1] if gi + 1 < len(groups) else len(word)
        out.append(Unit(word[a:b], "romaji", [moras[k][2] for k in g]))
    return out


# --------------------------------------------------------------------------------------
# Kana
# --------------------------------------------------------------------------------------


def split_kana_word(word: str) -> list[Unit] | None:
    """Kana word -> one unit per mora: a kana plus its small ゃゅょ / foreign small vowel; っ, ん and ー are
    units of their own (long marks and punctuation that follow a kana stay with it when they cannot be
    timed on their own)."""
    w = unicodedata.normalize("NFKC", word)
    if len(w) != len(word):
        return None  # keep the exact input text: do not split strings NFKC would rewrite
    out: list[Unit] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if M._is_kana(ch) or ch in M._LONG_CHARS:
            j = i + 1
            if M._is_kana(ch) and ch not in "っッ":
                while j < n and (word[j] in _SMALL_YA or word[j] in _SMALL_VOWEL):
                    j += 1
            out.append(Unit(word[i:j], "kana"))
            i = j
        else:  # punctuation: trail the previous unit (or open the word)
            j = i + 1
            if out:
                out[-1].text += word[i:j]
            else:
                out.append(Unit(word[i:j], "other", ok=False))
            i = j
    for u in out:
        if u.kind == "kana":
            toks = M.kana_to_mora(u.text)
            u.mora, u.ok = (toks, True) if toks is not None else ([], False)
    if not any(u.kind == "kana" for u in out):
        return None
    # long mark: its text is a unit of its own but the mora of the previous vowel (resolved by kana_to_mora
    # with prev_vowel); fill in so every unit carries its mora
    pv = None
    for u in out:
        if u.kind == "kana" and not u.mora and u.text[:1] in M._LONG_CHARS and pv:
            u.mora, u.ok = [pv], True
        if u.mora:
            last = u.mora[-1][-1]
            pv = last if last in _VOWELS else None
    return out


# --------------------------------------------------------------------------------------
# Lines
# --------------------------------------------------------------------------------------

_WS_SPLIT = re.compile(r"(\s+)")


def _is_english(word: str) -> bool:
    letters = "".join(c for c in word if c.isascii() and c.isalpha())
    return len(letters) >= 2 and letters.isupper() and not M._INTERJ.match(letters)


def split_line(text: str, *, english: str = "syllables", readings: dict[str, str] | None = None, **kw) -> list[Unit]:
    """One lyric line -> units. ``english``: ``"syllables"`` or ``"whole"``.
    ``readings``: shown word -> how it is sung in romaji (``{"BED": "beddo"}``): such a word gets one unit per sung
    syllable; a unit with empty ``text`` belongs to what is shown before it. Whitespace stays at the end of the word's last unit (a leading run of
    whitespace is kept on the first unit). Lines without any sung content give ``[]``."""
    parts = _WS_SPLIT.split(text.strip("\r\n"))
    units: list[Unit] = []
    lead = ""
    for p in parts:
        if not p:
            continue
        if p.isspace():
            if units:
                units[-1].text += p
            else:
                lead += p
            continue
        core = re.sub(r"^\W+|\W+$", "", p)
        sung = split_romaji_word(readings[core], **kw) if readings and core in readings else None
        if sung:
            units.extend(replace(u, text=t, say=u.text) for u, t in zip(sung, fit_to_sounds(p, [u.text for u in sung])))
            continue
        if re.search(r"[\u3041-\u30ff]", p):
            us = split_kana_word(p)
        elif _is_english(p):
            us = None
        else:
            us = split_romaji_word(p, **kw)
        if us is None:
            kind = "english" if _is_english(p) else ("other" if not re.search(r"[A-Za-z]", p) else "english")
            pieces = split_english(p) if kind == "english" and english == "syllables" else [p]
            us = [Unit(q, kind, ok=kind == "english") for q in pieces]
        units.extend(us)
    if units and lead:
        units[0].text = lead + units[0].text
    # units made only of punctuation / whitespace carry no sound: glue them to the previous unit
    out: list[Unit] = []
    pre = ""
    for u in units:
        if u.kind == "other":
            if out:
                out[-1].text += u.text
            else:
                pre += u.text
        else:
            u.text, pre = pre + u.text, ""
            out.append(u)
    return out


def split_lyrics(lines: list[str], **kw) -> list[list[Unit]]:
    """Lyrics lines -> units per line; blank lines are dropped."""
    out = []
    for ln in lines:
        us = split_line(ln, **kw)
        if us and any(u.text.strip() for u in us):
            out.append(us)
    return out


def check_against_mora(word: str, units: list[Unit]) -> bool:
    """True if the units' mora equal what ``kugiri.data.mora`` makes of the whole word."""
    ref = M._parse_romaji(re.sub(r"[^a-z']", "", unicodedata.normalize("NFD", word.lower()).encode("ascii", "ignore").decode()), "", [])
    if ref is None:
        return False
    got = [t for u in units for t in u.mora]
    return got == ref
