"""Before/after comparison of two runs on the usable pilot songs of chosen splits.

    uv run python -m kugiri.align.compare --base data/runs/pilot_global_mix --new data/runs/pilot_global_v2 \\
        --splits train val --out report.md

Per song both hypotheses are scored with ``kugiri.eval.metrics`` (ends snapped, flags as stored in the
run), then pooled. The 95% CI is a song-level bootstrap (songs resampled with replacement, same
resample for both runs) of ``new - base``. Only usable songs (``pilot_splits.usable``) are scored.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from kugiri.align.common import load_result
from kugiri.config import DATA_DIR, MANIFEST_DIR
from kugiri.eval.metrics import aggregate
from kugiri.eval.run import load_reference, score_one



def usable_kids(splits: list[str]) -> list[str]:
    import pyarrow.parquet as pq

    rows = pq.read_table(MANIFEST_DIR / "pilot_splits.parquet").to_pylist()
    return [r["kid"] for r in rows if r["usable"] and r["split"] in splits]


def song_stats(run: Path, kids: list[str]) -> dict[str, dict]:
    """Per song: sums needed to pool metrics exactly, plus the SongScore."""
    out = {}
    for kid in kids:
        lines, dur = load_reference(kid)
        res = load_result(run / f"{kid}.json")
        sc = score_one(kid, lines, res, res.audio_dur_s or dur)
        a = np.abs(sc.onset_err)
        out[kid] = dict(
            score=sc, n=len(a), h50=(a <= 50).sum(), h100=(a <= 100).sum(), h200=(a <= 200).sum(), abs_sum=a.sum(),
            gt200=(a > 200).sum(), gt500=(a > 500).sum(), gt100=(a > 100).sum(), nfix=sc.m["needs_fix"], minutes=sc.duration_s / 60.0,
            flagged=int(sc.flagged.sum()),
            flag_hit=int((sc.flagged & (a > 200)).sum()), unfl500=int((~sc.flagged & (a > 500)).sum()),
            mae=a.mean(),
        )
    return out


def pooled(stats: dict[str, dict], kids: list[str]) -> dict[str, float]:
    s = lambda k: float(sum(stats[x][k] for x in kids))  # noqa: E731
    n = s("n")
    return dict(
        hit50=s("h50") / n, hit100=s("h100") / n, hit200=s("h200") / n, mae=s("abs_sum") / n, gt200=s("gt200"), gt500=s("gt500"),
        nfix_min=s("nfix") / s("minutes"), fix100_min=s("gt100") / s("minutes"), flagged_frac=s("flagged") / n, unfl500=s("unfl500"),
        flag_recall=s("flag_hit") / max(s("gt200"), 1), flag_precision=s("flag_hit") / max(s("flagged"), 1),
    )


def bootstrap(base: dict, new: dict, kids: list[str], n_boot: int = 2000, seed: int = 0) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ("hit50", "hit100", "hit200", "mae", "gt200", "nfix_min", "fix100_min")}
    for _ in range(n_boot):
        pick = [kids[i] for i in rng.integers(0, len(kids), len(kids))]
        pb, pn = pooled(base, pick), pooled(new, pick)
        for k in diffs:
            diffs[k].append(pn[k] - pb[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in diffs.items()}


def fmt(k: str, v: float) -> str:
    return f"{100 * v:.1f}%" if k.startswith("hit") or k in ("flagged_frac", "flag_recall", "flag_precision") else f"{v:.1f}"


def report(base_run: Path, new_run: Path, splits: list[str], tol_ms: float = 2.0) -> str:
    kids = usable_kids(splits)
    b, n = song_stats(base_run, kids), song_stats(new_run, kids)
    pb, pn = pooled(b, kids), pooled(n, kids)
    ci = bootstrap(b, n, kids)
    macro = lambda st, k: float(np.mean([st[x][k] for x in kids]))  # noqa: E731
    lines = [
        f"### {'+'.join(splits)}: {len(kids)} usable songs, {int(sum(b[k]['n'] for k in kids))} onsets",
        "",
        f"| metric (pooled over onsets) | base `{base_run.name}` | new `{new_run.name}` | new - base | 95% CI (song bootstrap) |",
        "|---|---:|---:|---:|---:|",
    ]
    names = dict(hit50="onset hit <=50 ms", hit100="onset hit <=100 ms", hit200="onset hit <=200 ms", mae="onset MAE (ms)",
                 gt200="onsets >200 ms (count)", gt500="onsets >500 ms (count)", nfix_min="needs fix / min (>100 ms or flagged)", fix100_min="onsets >100 ms / min (flags ignored)")
    for k in ("hit50", "hit100", "hit200", "mae", "gt200", "gt500", "fix100_min", "nfix_min"):
        d = pn[k] - pb[k]
        c = ci.get(k)
        cs = f"[{fmt(k, c[0])}, {fmt(k, c[1])}]" if c and not k == "gt500" else "–"
        sign = "+" if d >= 0 else ""
        dd = f"{sign}{100 * d:.1f} pp" if k.startswith("hit") else f"{sign}{d:.1f}"
        lines.append(f"| {names[k]} | {fmt(k, pb[k])} | {fmt(k, pn[k])} | {dd} | {cs.replace('%', '') if k.startswith('hit') else cs} |")
    lines += [
        "",
        f"Per-song means (macro): MAE {macro(b, 'mae'):.1f} -> {macro(n, 'mae'):.1f} ms; "
        f"hit<=200 {100 * np.mean([b[x]['h200'] / b[x]['n'] for x in kids]):.1f}% -> {100 * np.mean([n[x]['h200'] / n[x]['n'] for x in kids]):.1f}%.",
        f"Flags (new run): {fmt('flagged_frac', pn['flagged_frac'])} of onsets flagged, recall of >200 ms onsets "
        f"{fmt('flag_recall', pn['flag_recall'])}, precision {fmt('flag_precision', pn['flag_precision'])}, unflagged >500 ms onsets {int(pn['unfl500'])} "
        f"(base: recall {fmt('flag_recall', pb['flag_recall'])}, precision {fmt('flag_precision', pb['flag_precision'])}, unflagged >500 ms {int(pb['unfl500'])}).",
        "",
    ]
    d = {k: n[k]["mae"] - b[k]["mae"] for k in kids}
    better = [k for k in kids if d[k] < -tol_ms]
    worse = [k for k in kids if d[k] > tol_ms]
    lines += [f"Songs better / worse / unchanged (onset MAE, tolerance {tol_ms:g} ms): "
              f"**{len(better)} / {len(worse)} / {len(kids) - len(better) - len(worse)}**", ""]
    lines += ["| song | onsets | MAE base | MAE new | >200 base | >200 new | hit200 base | hit200 new |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(better + worse, key=lambda x: d[x]):
        lines.append(f"| {k[:8]} | {b[k]['n']} | {b[k]['mae']:.0f} | {n[k]['mae']:.0f} | {b[k]['gt200']} | {n[k]['gt200']} | "
                     f"{100 * b[k]['h200'] / b[k]['n']:.1f}% | {100 * n[k]['h200'] / n[k]['n']:.1f}% |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=DATA_DIR / "runs" / "pilot_global_mix")
    ap.add_argument("--new", type=Path, default=DATA_DIR / "runs" / "pilot_global_v2")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    txt = report(a.base, a.new, a.splits)
    if a.out:
        a.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
