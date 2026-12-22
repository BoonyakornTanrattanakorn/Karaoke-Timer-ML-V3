"""English words in a karaoke line -> syllables (``BABY`` -> ``BA|BY``).

Karaoke Mugen's timing guide: two sounds must never share one syllable, so an English word is cut like any other.
English spelling does not say where, so the cut comes from

1. ``km_words.tsv``: how Karaoke Mugen's timers cut the word most often (built by ``scripts/build_km_words.py``), else
2. :func:`guess_split`, a spelling rule for words they never had.

The pieces always join to the word as it was given (case and apostrophes kept).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

WORDS_FILE = Path(__file__).with_name("km_words.tsv")
_VOWELS = "aeiouy"
_ONSETS = set("bl br ch cl cr dr dw fl fr gl gr kl kn kr ph pl pr qu sc sh sk sl sm sn sp st sw th tr tw wh wr sch scr shr "
              "spl spr str thr".split())
# vowel pairs that are two syllables more often than one
_HIATUS = ("ia", "io", "iu", "eo", "ua", "uo", "ii")
_CONTRACTION = re.compile(r"(?<=[dstp])n't$")  # did|n't, was|n't, but don't, can't


@lru_cache(maxsize=1)
def km_words() -> tuple[dict[str, tuple[int, str]], dict[str, int], tuple[str, ...]]:
    """``(english, japanese, apostrophe)``: English word (lower case) -> (times seen, its usual cut ``ba|by``); word of the
    Japanese text -> times seen; words written with ``n'`` (``kon'ya``). Empty if the file is missing."""
    eng: dict[str, tuple[int, str]] = {}
    rom: dict[str, int] = {}
    apo: list[str] = []
    try:
        text = WORDS_FILE.read_text(encoding="utf-8")
    except OSError:
        return eng, rom, ()
    for ln in text.splitlines():
        if not ln or ln[0] == "#":
            continue
        kind, n, word = ln.split("\t")
        if kind == "E":
            eng[word.replace("|", "")] = (int(n), word)
        elif kind == "N":
            apo.append(word)
        else:
            rom[word] = int(n)
    return eng, rom, tuple(apo)


def guess_split(word: str) -> list[str]:
    """Spelling rule: one syllable per vowel group, a silent final e counts for nothing, consonants between two vowels
    go to the second one as far as a word could start with them (``wa|ter``, ``hun|gry``, ``mis|ter``)."""
    w = word.lower()
    m = _CONTRACTION.search(w)
    if m and re.search(f"[{_VOWELS}]", w[:m.start()]):
        return [*guess_split(word[:m.start()]), word[m.start():]]
    # y before a vowel is a consonant (YOU, BE|YOND)
    groups = [[g.start(), g.end()] for g in re.finditer(r"(?:[aeiou]|y(?![aeiou]))+", w)]
    groups = [g for g in groups if not (w[g[0]:g[1]] == "u" and g[0] and w[g[0] - 1] == "q")]
    split: list[list[int]] = []
    for a, b in groups:
        h = next((i for i in range(a, b - 1) if w[i:i + 2] in _HIATUS and w[i - 1:i + 3] not in ("tion", "sion")
                  and not (w[i:i + 2] == "io" and w[i - 1:i] in "ts") and not (w[i:i + 2] in ("ua", "uo", "ui") and w[i - 1:i] in "gq")), None)
        split += [[a, b]] if h is None else [[a, h + 1], [h + 1, b]]
    if len(split) > 1:
        a, b = split[-1]
        tail = w[a:]
        if tail == "e" and not re.search(r"[^aeiouy]l$", w[:a]):  # silent: MAKE, but LIT|TLE
            split.pop()
        elif re.fullmatch(r"es?'?s?|ed", tail) and tail != "e":
            before = w[:a]
            if (tail == "ed" and not re.search(r"[td]$", before)) or \
                    (tail == "es" and not re.search(r"(s|z|x|ch|sh|c|g)$", before)):
                split.pop()
    cuts = []
    for (_, b), (a, _) in zip(split, split[1:]):
        cons = w[b:a]
        k = 0
        if len(cons) > 1:
            k = len(cons) - 1
            while k > 0 and cons[k - 1:] in _ONSETS and not (k == 1 and len(cons) == 2 and cons[0] == "s"):
                k -= 1
            if cons[-1] == "l" and w[a:] == "e":  # LIT|TLE, PEO|PLE
                k = len(cons) - 2
        cuts.append(b + k)
    ends = [0, *cuts, len(word)]
    return [word[i:j] for i, j in zip(ends, ends[1:]) if j > i] or [word]


_SOUND = (("ch", "k"), ("ph", "f"), ("sh", "s"), ("th", "s"), ("wh", "w"), ("wr", "r"), ("kn", "n"), ("ts", "t"), ("c", "k"), ("q", "k"),
          ("x", "k"), ("l", "r"), ("v", "b"), ("z", "s"), ("j", "s"), ("g", "k"), ("d", "t"), ("p", "b"), ("f", "h"))


def _first_sound(piece: str) -> str:
    """Rough class of the sound a piece starts with; English and Japanese spelling of one sound give the same."""
    p = re.sub(r"[^a-z]", "", piece.lower())
    for a, b in _SOUND:
        if p.startswith(a):
            p = b + p[len(a):]
            break
    return dict(_SOUND).get(p[:1], p[:1]) if p[:1] not in "aeiou" else "a"


def fit_to_sounds(word: str, sounds: list[str]) -> list[str]:
    """``HEARTBREAK`` over the sung syllables ``haa to bu re i ku`` -> ``["HEART", "", "BREAK", "", "", ""]``: one text per
    sung syllable, "" where the piece before it goes on. The pieces are the word's usual syllables, put where they
    start with the same sound."""
    pieces = split_english(word)
    n = len(sounds)
    while len(pieces) > n:  # fewer sung syllables than pieces: the last ones share one
        pieces[-2:] = [pieces[-2] + pieces[-1]]
    m = len(pieces)
    a, b = [_first_sound(p) for p in pieces], [_first_sound(s) for s in sounds]
    # best[i][j]: score with piece i starting at sound j; the first piece starts at the first sound
    best = [[(-1.0, -1)] * n for _ in range(m)]
    best[0][0] = (0.0, -1)
    for i in range(1, m):
        for j in range(i, n):
            prev = [(best[i - 1][k][0], k) for k in range(i - 1, j) if best[i - 1][k][0] >= 0]
            if prev:
                s, k = max(prev, key=lambda t: (t[0], -t[1]))
                # same sound counts; else stay close to an even spread
                best[i][j] = (s + (2.0 if a[i] == b[j] else 0.0) + 1.0 - abs(i / m - j / n), k)
    out = [""] * n
    j = max(range(m - 1, n), key=lambda j: best[m - 1][j][0])
    for i in range(m - 1, -1, -1):
        out[j] = pieces[i]
        j = best[i][j][1]
    return out


def split_english(word: str) -> list[str]:
    """One word (punctuation around it allowed) -> its syllables; ``"".join`` of them is the word."""
    if "-" in word.strip("-"):  # OH-OH: each part on its own, the hyphen stays with the part before it
        parts = re.findall(r"[^-]*-+|[^-]+", word)
        return [p for q in parts for p in (split_english(q) if re.search(r"[A-Za-z]", q.rstrip("-")) else [q])]
    m = re.search(r"[A-Za-z\u00c0-\u024f](?:.*[A-Za-z\u00c0-\u024f])?", word)
    if not m:
        return [word]
    core = m.group(0)
    if len(core) != len(core.lower()):
        return [word]
    hit = km_words()[0].get(core.lower().replace("\u2019", "'"))
    if hit:
        out, i = [], 0
        for piece in hit[1].split("|"):
            out.append(core[i:i + len(piece)])
            i += len(piece)
    else:
        out = guess_split(core)
    out[0] = word[:m.start()] + out[0]
    out[-1] += word[m.end():]
    return out
