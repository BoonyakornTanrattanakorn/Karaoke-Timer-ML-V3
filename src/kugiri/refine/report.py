"""Compare Stage A, the constant-bias baseline and Stage B on the same songs.

    uv run python -m kugiri.refine.report --runs pilot_global_mix pilot_bias_mix pilot_refined_mix \\
        --labels "Stage A" "Stage A + bias" "Stage B" --splits test,val,train \\
        --out data/runs/pilot_refined_mix/summary.md

Every run is re-scored from its ``<kid>.json`` hypotheses against the KM reference (so the numbers are
the ones of ``kugiri.eval.metrics``, micro-averaged = pooled over all units of the split's songs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from kugiri.align.common import load_result
from kugiri.config import DATA_DIR, KMBASE_DIR, MANIFEST_DIR
from kugiri.eval.metrics import SongScore, aggregate
from kugiri.eval.run import load_reference, score_one

ROWS: list[tuple[str, str, bool, int]] = [
    ("onset hit ≤50 ms", "onset_hit_50", True, 1),
    ("onset hit ≤100 ms", "onset_hit_100", True, 1),
    ("onset hit ≤200 ms", "onset_hit_200", True, 1),
    ("onset MAE (ms)", "onset_mae", False, 1),
    ("onset median |err| (ms)", "onset_median_abs", False, 1),
    ("onset P95 (ms)", "onset_p95", False, 1),
    ("onset bias, + = late (ms)", "onset_bias", False, 1),
    ("onset >500 ms (count)", "onset_gt500", False, 0),
    ("T1 window (−100/+45 ms)", "t1_frac", True, 1),
    ("line-end MAE (ms)", "line_end_mae", False, 1),
    ("line-end P95 (ms)", "line_end_p95", False, 1),
    ("line-end bias (ms)", "line_end_bias", False, 1),
    ("pre-gap + line end MAE (ms)", "offset_mae_gap", False, 1),
    ("pre-gap + line end bias (ms)", "offset_bias_gap", False, 1),
    ("both-ends ≤50 ms (gap/line-end units)", "both_hit_gap_50", True, 1),
    ("both-ends ≤100 ms (gap/line-end units)", "both_hit_gap_100", True, 1),
    ("both-ends ≤200 ms (gap/line-end units)", "both_hit_gap_200", True, 1),
    ("both-ends ≤100 ms (all units)", "both_hit_all_100", True, 1),
    ("needs fix per min", "needs_fix_per_min", False, 2),
]


def score_run(run_dir: Path, kids: list[str], kmbase: Path) -> dict[str, SongScore]:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    snap = bool(cfg.get("snap_ends", True))
    out = {}
    for kid in kids:
        try:
            lines, dur = load_reference(kid, kmbase)
            res = load_result(run_dir / f"{kid}.json")
            sc = score_one(kid, lines, res, res.audio_dur_s or dur, snap)
        except Exception:
            continue
        if sc.completed:
            out[kid] = sc
    return out


def fmt(v: float, pct: bool, dec: int) -> str:
    if v is None or v != v:
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.{dec}f}"


def table(labels: list[str], scores: list[dict[str, SongScore]], kids: list[str]) -> str:
    aggs = [aggregate([s[k] for k in kids if k in s]) for s in scores]
    head = "| metric | " + " | ".join(labels) + " |"
    out = [head, "|---|" + "---:|" * len(labels)]
    for label, key, pct, dec in ROWS:
        out.append(f"| {label} | " + " | ".join(fmt(a["micro"].get(key, float("nan")), pct, dec) for a in aggs) + " |")
    return "\n".join(out)


def _cat(scores: dict[str, SongScore], ks: list[str], attr: str) -> np.ndarray:
    return np.concatenate([np.asarray(getattr(scores[k], attr)) for k in ks])


def _pooled(scores: dict[str, SongScore], ks: list[str], stat: str) -> float:
    """Pooled (micro) statistic over the songs ``ks`` (repeats allowed: bootstrap resamples)."""
    on = np.abs(_cat(scores, ks, "onset_err"))
    if stat == "onset_mae":
        return float(on.mean())
    if stat.startswith("onset_hit_"):
        return float((on <= int(stat.rsplit("_", 1)[1])).mean())
    if stat == "line_end_mae":
        return float(np.abs(_cat(scores, ks, "line_end_err")).mean())
    if stat == "both_hit_gap_100":
        m = _cat(scores, ks, "offset_mask").astype(bool)
        off = np.abs(_cat(scores, ks, "offset_err"))
        return float((np.maximum(on[m], off[m]) <= 100).mean())
    raise ValueError(stat)


STATS = [("onset MAE (ms)", "onset_mae", False), ("onset hit ≤50 ms", "onset_hit_50", True),
         ("onset hit ≤100 ms", "onset_hit_100", True), ("line-end MAE (ms)", "line_end_mae", False),
         ("both-ends ≤100 ms (gap/line-end units)", "both_hit_gap_100", True)]


def paired_bootstrap(a: dict[str, SongScore], b: dict[str, SongScore], kids: list[str], stat: str,
                     n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(B - A) of a pooled statistic with a song-level paired bootstrap 95% CI (songs resampled)."""
    rng = np.random.default_rng(seed)
    n = len(kids)
    d0 = _pooled(b, kids, stat) - _pooled(a, kids, stat)
    ds = []
    for _ in range(n_boot):
        ks = [kids[i] for i in rng.integers(0, n, n)]
        ds.append(_pooled(b, ks, stat) - _pooled(a, ks, stat))
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def _fmt_delta(d: float, pct: bool) -> str:
    return f"{100 * d:+.1f} pp" if pct else f"{d:+.1f}"


def comparison_md(labels: list[str], scored: list[dict[str, SongScore]], kids: list[str]) -> list[str]:
    """Song-level paired comparisons: Stage B vs the bias baseline (primary) and vs Stage A."""
    out: list[str] = []
    b = scored[-1]
    pairs = [(len(scored) - 2, "bias-corrected Stage A")] if len(scored) >= 3 else []
    pairs.append((0, "Stage A"))
    for ia, nm in pairs:
        a = scored[ia]
        out += ["", f"**{labels[-1]} − {labels[ia]}** ({nm}), pooled over {len(kids)} songs, paired song-level bootstrap "
                    f"(2000 resamples of songs) 95% CI; negative MAE / positive hit-rate delta = Stage B better:", "",
                "| metric | delta | 95% CI |", "|---|---:|---:|"]
        for label, st, pct in STATS:
            d, lo, hi = paired_bootstrap(a, b, kids, st)
            out.append(f"| {label} | {_fmt_delta(d, pct)} | [{_fmt_delta(lo, pct)}, {_fmt_delta(hi, pct)}] |")
        for st, nm2, lower_better in (("onset_mae", "onset MAE", True), ("line_end_mae", "line-end MAE", True)):
            x = np.array([_pooled(a, [k], st) for k in kids])
            y = np.array([_pooled(b, [k], st) for k in kids])
            out.append("")
            out.append(f"Per song, {labels[-1]} vs {labels[ia]}, {nm2}: **{int((y < x).sum())} better, "
                       f"{int((y > x).sum())} worse**, {int((y == x).sum())} equal (of {len(kids)}).")
    # per-song table
    out += ["", "Per song (onset MAE ms / line-end MAE ms):", "",
            "| song | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for k in kids:
        cells = [f"{_pooled(s, [k], 'onset_mae'):.0f} / {_pooled(s, [k], 'line_end_mae'):.0f}" for s in scored]
        out.append(f"| {k[:8]} | " + " | ".join(cells) + " |")
    return out


def split_kids(splits_file: Path) -> dict[str, list[str]]:
    import pyarrow.parquet as pq

    out: dict[str, list[str]] = {}
    for r in pq.read_table(splits_file).to_pylist():
        if r.get("usable", True):  # Off Vocal versions etc. are neither trained on nor scored
            out.setdefault(r["split"], []).append(r["kid"])
    return out


def build_report(run_names: list[str], labels: list[str], splits: list[str], runs_dir: Path, splits_file: Path,
                 kmbase: Path) -> str:
    runs = [runs_dir / n for n in run_names]
    by_split = split_kids(splits_file)
    scored = [score_run(r, sum((by_split.get(s, []) for s in splits), []), kmbase) for r in runs]
    cfgs = [json.loads((r / "run_config.json").read_text(encoding="utf-8")) for r in runs]
    md = ["# Coarse-to-fine pilot: Stage A vs constant-bias vs Stage B", ""]
    for n, l, c in zip(run_names, labels, cfgs):
        extra = {k: c[k] for k in ("method", "iters", "decode", "quantile", "monotone") if k in c}
        md.append(f"- **{l}**: run `{n}`, model `{c.get('model')}`" + (f", {extra}" if extra else ""))
    md.append("")
    md.append("Micro-averaged (pooled over units) with the metrics of `kugiri.eval.metrics`; `err = hyp − ref`, + = late. "
              "Ends of units that are not followed by a gap / line end equal the next onset, so the end metrics "
              "are on pre-gap and line-end units only.")
    for sp in splits:
        kids_all = by_split.get(sp, [])
        common = [k for k in kids_all if all(k in s for s in scored)]
        md += ["", f"## {sp}: {len(common)}/{len(kids_all)} songs", ""]
        if not common:
            md.append("(no songs scored in every run)")
            continue
        md.append(table(labels, scored, common))
        if sp == "test" and len(scored) >= 2:
            md += comparison_md(labels, scored, common)
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run names; first = Stage A, last = Stage B")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--splits", default="test")
    ap.add_argument("--splits-file", type=Path, default=MANIFEST_DIR / "pilot_splits.parquet")
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    labels = a.labels or a.runs
    if len(labels) != len(a.runs):
        ap.error("--labels must match --runs")
    md = build_report(a.runs, labels, a.splits.split(","), a.runs_dir, a.splits_file, a.kmbase)
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
