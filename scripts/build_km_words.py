"""Word statistics of the Karaoke Mugen lyrics -> ``src/kugiri/output/km_words.tsv``.

    python scripts/build_km_words.py --kmbase data/karaokebase --list data/ja_ass.txt

Counts single words of the hand-timed Japanese songs, nothing longer: how often an English word (in CAPITALS there) is
used and where it is cut, and how often a lower-case Japanese word is used. Used by ``kugiri.output.english`` and
``kugiri.app.guidelines``. The lyrics are CC BY-SA 4.0 (Karaoke Mugen contributors), so the word list is too.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

K = re.compile(r"\{[^}]*?\\(?:kf|ko|K|k)\d+[^}]*\}([^{]*)")
HEAD = """# Words of the Karaoke Mugen lyrics (https://karaokes.moe), made by scripts/build_km_words.py.
# Lyrics (c) the Karaoke Mugen contributors, CC BY-SA 4.0; this file is under the same licence.
# E = English word, its usual cut into syllables; J = word of the Japanese text; N = word usually misread without its n'
# kind, times seen, word
"""


def words(path: Path):
    """``(word with | at its cuts)`` of every karaoke line, punctuation at the ends removed."""
    for ln in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not ln.startswith(("Comment:", "Dialogue:")):
            continue
        f = ln.split(",", 9)
        if len(f) == 10 and f[8].strip().lower() == "karaoke":
            for w in "|".join(K.findall(f[9])).replace("\u2019", "'").split():
                w = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", re.sub(r"\|+", "|", w))
                if w:
                    yield w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kmbase", type=Path, default=Path("data/karaokebase"))
    ap.add_argument("--list", type=Path, default=Path("data/ja_ass.txt"), help="the .ass files, one path per line")
    ap.add_argument("--out", type=Path, default=Path("src/kugiri/output/km_words.tsv"))
    ap.add_argument("--min-english", type=int, default=2)
    ap.add_argument("--min-japanese", type=int, default=10)
    a = ap.parse_args()
    eng: dict[str, Counter] = defaultdict(Counter)
    jap: Counter = Counter()
    for rel in a.list.read_text(encoding="utf-8").split("\n"):
        p = a.kmbase / rel.strip()
        if not rel.strip() or not p.exists():
            continue
        for w in words(p):
            c = w.replace("|", "")
            if len(c) > 1 and c.isupper() and re.fullmatch(r"[A-Z']+", c):
                eng[c.lower()][w.lower()] += 1
            elif re.fullmatch(r"[a-z']+", c):
                jap[c] += 1
    rows = [("E", sum(c.values()), c.most_common(1)[0][0]) for c in eng.values() if sum(c.values()) >= a.min_english]
    rows += [("J", n, w) for w, n in jap.items() if n >= a.min_japanese]
    # kon'ya, ren'ai: only words that timers write with the apostrophe often enough to be the same word
    rows += [("N", n, w) for w, n in jap.items()
             if re.search(r"\wn'[aiueoy]", w) and n >= 5 and n >= 0.1 * jap[w.replace("'", "")]]
    rows.sort(key=lambda r: (r[0], -r[1], r[2]))
    a.out.write_text(HEAD + "".join(f"{k}\t{n}\t{w}\n" for k, n, w in rows), encoding="utf-8", newline="\n")
    print({k: sum(r[0] == k for r in rows) for k in "EJN"}, a.out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
