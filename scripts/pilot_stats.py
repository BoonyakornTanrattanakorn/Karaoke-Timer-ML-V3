"""Phase 1 stats report (proposal §5): songs, hours, mora, shares, quality, splits, pairs.

    uv run python scripts/pilot_stats.py            # prints + writes data/manifest/stats.md

Needs the manifests written by (in order) ``kugiri.data.kmbase``, ``kugiri.data.quality``,
``kugiri.data.pairs build``, ``kugiri.data.splits`` and ``kugiri.data.pairs select`` (missing
optional pieces are skipped). Metadata part = whole JA catalogue (hours = media duration from the
kara.json); pilot part = the pilot kids, with audio hours from ``fetch_state.sqlite``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kugiri.config import MANIFEST_DIR  # noqa: E402
from kugiri.data.splits import build_groups, group_stats  # noqa: E402


def read(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist() if path.exists() else []


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def describe(kids: set[str], cat: dict, qual: dict) -> dict:
    """Aggregate catalogue + quality columns over ``kids``."""
    ks = [k for k in kids if k in cat]
    q = [qual[k] for k in ks if k in qual]
    syl = sum(r["n_syl"] for r in q)
    eng = sum(r["n_english_syl"] for r in q)
    mora = sum(r["n_mora"] for r in q)
    fail = sum(r["fail_frac"] * r["n_syl"] for r in q if r["n_syl"] and r["fail_frac"] == r["fail_frac"])
    return {
        "karas": len(ks),
        "usable": sum(r["usable"] for r in q),
        "media_h": sum(cat[k]["duration_s"] for k in ks) / 3600,
        "media_gb": sum(cat[k]["media_filesize"] for k in ks) / 1e9,
        "sung_h": sum(r["sung_s"] for r in q) / 3600,
        "lines": sum(r["n_lines"] for r in q),
        "syllables": syl,
        "mora": mora,
        "mora_per_syl": mora / max(syl - eng, 1),
        "english_pct": 100 * eng / max(syl, 1),
        "fail_pct": 100 * fail / max(syl, 1),
        "fallback": sum(r["used_fallback"] for r in q),
        "blob_pct": 100 * sum(r["blob_frac"] * r["n_syl"] for r in q if r["n_syl"]) / max(syl, 1),
    }


def fmt_desc(d: dict) -> list[str]:
    return [
        f"{d['karas']:,}", f"{d['usable']:,} ({100 * d['usable'] / max(d['karas'], 1):.1f}%)",
        f"{d['media_h']:.1f}", f"{d['sung_h']:.1f}", f"{d['lines']:,}", f"{d['syllables']:,}", f"{d['mora']:,}",
        f"{d['mora_per_syl']:.2f}", f"{d['english_pct']:.1f}%", f"{d['fail_pct']:.2f}%",
    ]


DESC_HEADER = ["set", "karas", "usable", "media h", "sung h", "lines", "syllables", "mora", "mora/syl", "English", "failed"]


def quality_section(rows: list[dict]) -> list[str]:
    sc = np.array([r["score"] for r in rows])
    edges = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0001]
    hist = np.histogram(sc, bins=edges)[0]
    out = [table(["score"] + [f"{edges[i]:.2f}-{min(edges[i + 1], 1):.2f}" for i in range(len(hist))],
                 [["karas"] + [f"{h:,}" for h in hist]]), ""]
    out.append(f"median {np.median(sc):.3f}, mean {sc.mean():.3f}, p5 {np.percentile(sc, 5):.2f}; "
               f"usable (hard failures excluded, score >= 0.70): {sum(r['usable'] for r in rows):,} of {len(rows):,}")
    why = Counter()
    for r in rows:
        if not r["usable"]:
            why[r["reason"].split(",")[0].split("=")[0]] += 1
    out.append("")
    out.append("first reason among unusable: " + ", ".join(f"`{k}` {v}" for k, v in why.most_common(10)))
    return out


def audio_info(state: Path) -> dict[str, dict]:
    if not state.exists():
        return {}
    con = sqlite3.connect(state)
    try:
        return {r[0]: {"dur": r[1] or 0.0, "sr": r[2]} for r in
                con.execute("select kid, duration_s, sample_rate from files where status='extracted'")}
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_DIR)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    m = args.manifest
    out_path = args.out or m / "stats.md"

    catrows = read(m / "catalogue.parquet")
    cat = {r["kid"]: r for r in catrows}
    qrows = read(m / "quality.parquet")
    qual = {r["kid"]: r for r in qrows}
    splits = {r["kid"]: r for r in read(m / "splits.parquet")}
    psplits = {r["kid"]: r for r in read(m / "pilot_splits.parquet")}
    pairs = read(m / "pairs.parquet")
    pilot = {ln.strip() for ln in (m / "pilot_kids.txt").read_text().splitlines() if ln.strip()} \
        if (m / "pilot_kids.txt").exists() else set()
    audio = audio_info(m / "fetch_state.sqlite")

    md: list[str] = ["# Kugiri Phase 1 stats", ""]
    md += ["## Full JA catalogue (metadata + .ass)", "",
           table(DESC_HEADER, [["all"] + fmt_desc(describe(set(cat), cat, qual))]), "",
           "hours = media duration from kara.json; sung h = sum of per-line sung spans; mora = non-English "
           "phonetic mora; English = share of syllables that are English spans (no mora labels); "
           "failed = share the mora converter could not convert.", ""]
    d = describe(set(cat), cat, qual)
    md += [f"{d['fallback']:,} karas use Dialogue-line fallback; media size {d['media_gb']:.0f} GB; "
           f"blob syllables {d['blob_pct']:.3f}% of syllables.", ""]
    md += ["## Quality score", ""] + quality_section(qrows) + [""]

    if splits:
        md += ["## Splits (frozen, group-aware)", ""]
        rows = []
        for s in ("train", "val", "test"):
            kids = {k for k, r in splits.items() if r["split"] == s}
            d = describe(kids, cat, qual)
            rows.append([f"km-{s}" if s != "train" else "train"] + fmt_desc(d)
                        + [f"{len({splits[k]['group'] for k in kids}):,}"])
        md += [table(DESC_HEADER + ["groups"], rows), ""]
        g = group_stats({k: r["group"] for k, r in splits.items()})
        md += [f"{g['n_groups']:,} groups for {g['n_karas']:,} karas; size histogram "
               + ", ".join(f"{k}: {v}" for k, v in g["hist"].items()) + f"; largest {g['largest']}", ""]
    if pairs:
        ind = [r for r in pairs if r["independent"]]
        md += ["## Human-vs-human pairs", "",
               table(["candidates", "same recording", "usable", "copy-like (shifted copy)", "independent (diff. authors)",
                      "independent w/ vocals", "karas in independent pairs"],
                     [[f"{len(pairs):,}", f"{sum(r['same_recording'] for r in pairs):,}",
                       f"{sum(r['usable'] for r in pairs):,}", f"{sum(r['copy_like'] for r in pairs):,}",
                       f"{len(ind):,}", f"{sum(r['has_vocals'] for r in ind):,}",
                       f"{len({k for r in ind for k in (r['kid_a'], r['kid_b'])}):,}"]]), ""]
        if splits:
            c = Counter(splits[r["kid_a"]]["split"] for r in ind if r["kid_a"] in splits)
            md += [f"independent pairs by split of the group: {dict(c)}", ""]
        t2 = m / "t2_ceiling.json"
        if t2.exists():
            res = json.loads(t2.read_text())
            hdr = ["set", "pairs", "onsets", "MAE ms", "median ms", "P95 ms", "hit@50", "hit@100", "hit@200"]
            rows = [[k, v["n_pairs"], f"{v['n_units']:,}", f"{v['mae_ms']:.1f}", f"{v['median_abs_ms']:.0f}",
                     f"{v['p95_ms']:.0f}", f"{100 * v['hit50']:.1f}%", f"{100 * v['hit100']:.1f}%",
                     f"{100 * v['hit200']:.1f}%"] for k, v in res.items() if v.get("n_units")]
            md += ["T2 ceiling from .ass alone (label vs label, offset-corrected, matched mora onsets):", "",
                   table(hdr, rows), ""]

    if pilot:
        md += ["## Pilot", ""]
        d = describe(pilot, cat, qual)
        done = [k for k in pilot if k in audio]
        ah = sum(audio[k]["dur"] for k in done) / 3600
        md += [table(DESC_HEADER + ["audio extracted", "audio h"], [["pilot"] + fmt_desc(d) + [f"{len(done)}", f"{ah:.2f}"]]), ""]
        if done:
            sr = Counter(audio[k]["sr"] for k in done)
            md += ["audio sample rates: " + ", ".join(f"{k} Hz x{v}" for k, v in sr.most_common()), ""]
        if psplits:
            rows = []
            for s in ("train", "val", "test"):
                kids = {k for k, r in psplits.items() if r["split"] == s}
                dd = describe(kids, cat, qual)
                ahs = sum(audio[k]["dur"] for k in kids if k in audio) / 3600
                rows.append([s, f"{len(kids)}", f"{dd['usable']}", f"{dd['mora']:,}", f"{dd['media_h']:.2f}", f"{ahs:.2f}",
                             f"{len({psplits[k]['group'] for k in kids})}"])
            md += [table(["pilot split", "karas", "usable", "mora", "media h", "audio h", "groups"], rows), ""]
        if pairs:
            pk = [r for r in pairs if r["usable"] and (r["kid_a"] in pilot or r["kid_b"] in pilot)]
            md += [f"usable pairs touching a pilot kara: {len(pk)} "
                   f"(both in pilot: {sum(r['kid_a'] in pilot and r['kid_b'] in pilot for r in pk)})", ""]

    text = "\n".join(md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
