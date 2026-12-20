"""Parse every JA kara's .ass once and print aggregate statistics.

    uv run python scripts/ass_survey.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from kugiri.config import KMBASE_DIR, MANIFEST_DIR
from kugiri.data.ass import ParsedAss, parse_ass
from kugiri.data.kmbase import ass_path, build_catalogue

KANA_KANJI = re.compile("[\u3040-\u30ff\u4e00-\u9fff]")


def survey_one(args: tuple[str, str]) -> tuple[str, ParsedAss | str]:
    kid, path = args
    try:
        return kid, parse_ass(path)
    except FileNotFoundError:
        return kid, "missing"
    except Exception as e:  # parse failure: report, don't crash the survey
        return kid, f"error: {type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    catalogue = build_catalogue(KMBASE_DIR)
    jobs = []
    for m in catalogue:
        p = ass_path(KMBASE_DIR, m)
        if p is not None:
            jobs.append((m.kid, str(p)))
    no_lyrics = len(catalogue) - len(jobs)
    if args.limit:
        jobs = jobs[: args.limit]
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(survey_one, jobs))

    missing = [k for k, r in results if r == "missing"]
    errors = [(k, r) for k, r in results if isinstance(r, str) and r != "missing"]
    parsed = {k: r for k, r in results if isinstance(r, ParsedAss)}

    issue_totals: Counter[str] = Counter()
    issue_files: Counter[str] = Counter()
    encodings: Counter[str] = Counter()
    diffs: list[int] = []
    n_fallback = n_no_lines = n_multi_style = n_extra_kana = n_extra_any = 0
    kana_kids: list[str] = []
    no_line_kids: list[str] = []
    fallback_kids: list[str] = []
    for kid, p in parsed.items():
        issue_totals.update(p.issues)
        issue_files.update(p.issues.keys())
        encodings[p.encoding] += 1
        diffs += p.k_sum_diffs_ms
        n_fallback += p.used_fallback
        n_no_lines += not p.lines
        if p.used_fallback:
            fallback_kids.append(kid)
        if not p.lines:
            no_line_kids.append(kid)
        n_multi_style += len(p.styles) > 1
        n_extra_any += bool(p.extra_text_lines)
        if any(KANA_KANJI.search(t) for *_, t in p.extra_text_lines):
            n_extra_kana += 1
            kana_kids.append(kid)

    print(f"karas in catalogue: {len(catalogue)}  without lyrics entry: {no_lyrics}")
    print(f"parsed: {len(parsed)}  missing .ass: {len(missing)}  parse errors: {len(errors)}")
    for k, r in errors[:10]:
        print("  error", k, r)
    print(f"fallback to Dialogue: {n_fallback}   parsed but zero karaoke lines: {n_no_lines}")
    print(f"files with >1 style: {n_multi_style}")
    print("encodings:", dict(encodings))
    print("issues (total occurrences / files):")
    for k, v in issue_totals.most_common():
        print(f"  {k:26s} {v:9d} / {issue_files[k]}")

    diffs.sort()
    n = len(diffs)
    exact = sum(d == 0 for d in diffs)
    print(f"\nlines: {n}; sum(\\k) - (End-Start) in ms:")
    print(f"  exactly equal: {exact} ({100 * exact / n:.1f}%)")
    print(f"  |diff| <= 50ms: {sum(abs(d) <= 50 for d in diffs)} ({100 * sum(abs(d) <= 50 for d in diffs) / n:.1f}%)")
    print(f"  k-sum shorter than line (diff<0): {sum(d < 0 for d in diffs)}   longer (diff>0): {sum(d > 0 for d in diffs)}")
    for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        print(f"  p{int(q * 100):02d}: {diffs[int(q * (n - 1))]}")
    buckets = [(-10**9, -2000), (-2000, -1000), (-1000, -500), (-500, -250), (-250, -150), (-150, -50),
               (-50, 0), (0, 1), (1, 51), (51, 150), (150, 500), (500, 2000), (2000, 10**9)]
    print("  histogram [lo, hi):")
    for lo, hi in buckets:
        c = sum(lo <= d < hi for d in diffs)
        print(f"    [{lo:>11}, {hi:>11}): {c:8d}")

    print(f"\nkaras with non-karaoke extra text lines: {n_extra_any}; containing kana/kanji: {n_extra_kana}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / "ass_survey.json"
    out.write_text(
        json.dumps(
            {"missing": missing, "errors": errors, "extra_kana_kids": kana_kids, "no_line_kids": no_line_kids,
             "fallback_kids": fallback_kids,
             "issue_totals": issue_totals, "encodings": encodings},
            indent=1,
        ),
        encoding="utf-8",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
