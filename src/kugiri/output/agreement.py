"""How well does :mod:`kugiri.output.syllabify` reproduce the KM syllable boundaries?

    uv run python -m kugiri.output.agreement --kids-file data/manifest/pilot_kids.txt

The reference syllables of each line are joined into plain text, the syllabifier splits that text again,
and the boundary positions (counted in non-space characters from the start of the line) are compared.
Only lines made of romaji alone (no English / kana / ruby) enter the boundary statistics, so they measure the
splitting rules; the share of such lines is reported. A second statistic checks that the mora of the
units equal what ``kugiri.data.mora`` makes of every whole romaji word.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from kugiri.config import KMBASE_DIR, MANIFEST_DIR
from kugiri.eval.run import load_reference, read_kids
from kugiri.output import syllabify as SY

POLICIES: dict[str, dict] = {
    "km (default)": {},
    "mora (n, q separate, no merge)": {"n_mode": "separate", "q_mode": "separate", "merge": frozenset()},
}


def collect(kids: list[str], kmbase: Path = KMBASE_DIR) -> list[tuple[str, set[int]]]:
    """(line text, KM boundary positions) for every line that is plain Latin text."""
    data = []
    for kid in kids:
        try:
            lines, _ = load_reference(kid, kmbase)
        except Exception:
            continue
        for ln in lines:
            syl = [s for s in ln.syllables if not s.is_gap]
            txt = "".join(s.text for s in ln.syllables)
            if not syl or "|" in txt or not re.search(r"[A-Za-z]", txt):
                continue
            if re.search(r"[^\x00-\x7f\u0100-\u017f]", txt):
                continue
            pos, bs = 0, set()
            for s in syl:
                bs.add(pos)
                pos += len(re.sub(r"\s", "", s.text))
            data.append((txt, bs))
    return data


def evaluate(data: list[tuple[str, set[int]]], **kw) -> dict[str, float]:
    tp = fp = fn = exact = n = 0
    for txt, km in data:
        us = SY.split_line(txt, **kw)
        if not us or any(u.kind != "romaji" for u in us):
            continue
        pos, bs = 0, set()
        for u in us:
            bs.add(pos)
            pos += len(re.sub(r"\s", "", u.text))
        n += 1
        tp += len(bs & km)
        fp += len(bs - km)
        fn += len(km - bs)
        exact += bs == km
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"lines": n, "lines_total": len(data), "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9), "exact_line": exact / max(n, 1)}


def mora_consistency(data: list[tuple[str, set[int]]]) -> tuple[int, int]:
    """(words checked, words whose unit mora equal ``mora._parse_romaji`` of the word)."""
    tot = ok = 0
    for txt, _ in data:
        for w in txt.split():
            if not re.fullmatch(r"[A-Za-z'\-,.!?~]+", w) or SY._is_english(w):
                continue
            us = SY.split_romaji_word(w)
            if us is None:
                continue
            tot += 1
            ok += SY.check_against_mora(w, us)
    return tot, ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kids-file", type=Path, default=MANIFEST_DIR / "pilot_kids.txt")
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    a = ap.parse_args(argv)
    data = collect(read_kids(a.kids_file), a.kmbase)
    for name, kw in POLICIES.items():
        r = evaluate(data, **kw)
        print(f"{name}: {r['lines']}/{r['lines_total']} romaji-only lines, boundary P {r['precision']:.3f} "
              f"R {r['recall']:.3f} F1 {r['f1']:.3f}, exact line {r['exact_line']:.3f}")
    tot, ok = mora_consistency(data)
    print(f"words parsed as romaji: {tot}, mora identical to kugiri.data.mora: {ok} ({100 * ok / max(tot, 1):.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
