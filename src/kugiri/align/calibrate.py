"""Calibrate the line flag model and the song failure threshold on the pilot train+val songs.

    uv run python -m kugiri.align.calibrate --run data/runs/pilot_global_v2

Reads the hypotheses of a robust run (``LineInfo.feats`` are stored in every ``<kid>.json``), labels each
line against the KM reference (bad = at least one onset more than 200 ms off), cross-validates by song
(grouped folds), picks the operating threshold on the out-of-fold scores, fits the final model on all
train+val songs and writes ``flag_model.json`` next to ``flags.py`` plus a markdown report.
The test split is never read here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kugiri.align import flags
from kugiri.align.common import LineInfo, load_result
from kugiri.config import DATA_DIR, MANIFEST_DIR


def line_labels(kid: str, res, kmbase=None) -> dict[int, tuple[int, int, int]]:
    """{line_id: (n syllables, n with |onset err| > 200 ms, n with > 500 ms)} against the KM reference."""
    from kugiri.eval.run import load_reference

    lines, _ = load_reference(kid) if kmbase is None else load_reference(kid, kmbase)
    ref = {(ln.line_id, si): s.start_ms for ln in lines for si, s in enumerate(ln.syllables) if not s.is_gap}
    out: dict[int, list[int]] = {}
    for h in res.hyps:
        e = abs(h.start_ms - ref[(h.line_id, h.syl_index)])
        c = out.setdefault(h.line_id, [0, 0, 0])
        c[0] += 1
        c[1] += int(e > flags.BAD_MS)
        c[2] += int(e > 500)
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def collect(run_dir: Path, kids: list[str]):
    """Stack features of all lines of ``kids``: X, bad (0/1), n_bad_syl, n_syl, song index, line_id, n_syl>500."""
    X, y, nb, ns, song, lid, nb5 = [], [], [], [], [], [], []
    for si, kid in enumerate(kids):
        res = load_result(run_dir / f"{kid}.json")
        lab = line_labels(kid, res)
        for li in res.line_info:
            n, b, b5 = lab[li.line_id]
            X.append(li.feats), y.append(int(b > 0)), nb.append(b), ns.append(n), song.append(si), lid.append(li.line_id)
            nb5.append(b5)
    return (np.array(X), np.array(y), np.array(nb), np.array(ns), np.array(song), np.array(lid), np.array(nb5))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def pr_table(score, y, nb, ns, thresholds) -> list[dict]:
    """Line-level and syllable-level (all syllables of a flagged line are flagged) precision/recall."""
    rows = []
    for t in thresholds:
        f = score >= t
        tp = int((f & (y == 1)).sum())
        rows.append(dict(
            thr=float(t), flagged_lines=int(f.sum()), line_precision=tp / max(f.sum(), 1), line_recall=tp / max((y == 1).sum(), 1),
            syl_recall=float(nb[f].sum() / max(nb.sum(), 1)), syl_precision=float(nb[f].sum() / max(ns[f].sum(), 1)),
            flagged_syl_frac=float(ns[f].sum() / max(ns.sum(), 1)),
        ))
    return rows


def _folds(song: np.ndarray, folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    songs = np.unique(song)
    rng.shuffle(songs)
    fold_of = {s: i % folds for i, s in enumerate(songs)}
    return np.array([fold_of[s] for s in song])


def oof_scores(X, y, song, features=flags.FEATURES, folds=8, seed=0, **kw):
    """Out-of-fold boosted-tree scores; folds are made of whole songs."""
    f = _folds(song, folds, seed)
    out = np.zeros(len(y))
    for k in range(folds):
        tr = f != k
        m = flags.TreeModel({**flags.fit_gbm(X[tr], y[tr], features, **kw), "threshold": 0.5}, features)
        out[~tr] = m.score(X[~tr])
    return out


def syllable_data(run_dir: Path, kids: list[str], line_scores: np.ndarray, song: np.ndarray, lid: np.ndarray):
    """Syllable features (with the given out-of-fold line scores), |onset err| and song index, all syllables."""
    from kugiri.eval.run import load_reference

    X, err, sg = [], [], []
    for si, kid in enumerate(kids):
        res = load_result(run_dir / f"{kid}.json")
        lines, _ = load_reference(kid)
        ref = {(ln.line_id, k): s.start_ms for ln in lines for k, s in enumerate(ln.syllables) if not s.is_gap}
        m = song == si
        ls = dict(zip(lid[m].tolist(), line_scores[m].tolist()))
        X.append(flags.syllable_features(res.hyps, ls))
        err += [abs(h.start_ms - ref[(h.line_id, h.syl_index)]) for h in res.hyps]
        sg += [si] * len(res.hyps)
    return np.vstack(X), np.array(err, dtype=float), np.array(sg)


def choose_threshold(score, n_bad500, n_units, recall_goal: float = 0.9) -> float:
    """Highest threshold whose flagged units still contain at least ``recall_goal`` of the onsets more than
    500 ms off (proposal 1a: at least 90% of the hard cases caught by review markers)."""
    best = 0.0
    for t in np.linspace(0.01, 0.9, 90):
        f = score >= t
        if n_bad500[f].sum() / max(n_bad500.sum(), 1) >= recall_goal:
            best = float(t)
    return best


def fit_models(run: Path, kids: list[str], recall_goal: float = 0.9, verbose: bool = True) -> tuple[dict, dict]:
    """Fit line + syllable models on ``kids`` (thresholds from out-of-fold scores). Returns (spec, oof stats)."""
    X, y, nb, ns, song, lid, nb5 = collect(run, kids)
    sc = oof_scores(X, y, song)
    thr_line = choose_threshold(sc, nb5, ns, recall_goal)
    Xs, err, sg = syllable_data(run, kids, sc, song, lid)
    ys = (err > flags.BAD_MS).astype(float)
    y5 = (err > 500).astype(float)
    ss = oof_scores(Xs, ys, sg, flags.SYL_FEATURES, min_leaf=60)
    thr_syl = choose_threshold(ss, y5, np.ones(len(ys)), recall_goal)
    f = ss >= thr_syl
    stats = dict(
        n_songs=len(kids), n_lines=int(len(y)), n_bad_lines=int(y.sum()), n_syl=int(len(ys)), n_bad_syl=int(ys.sum()),
        line_auc=auc(sc, y), line_conf_auc=auc(-X[:, 0], y), syl_auc=auc(ss, ys), syl_conf_auc=auc(-Xs[:, 1], ys),
        line=pr_table(sc, y, nb, ns, [thr_line])[0],
        syl=dict(thr=thr_syl, flagged_frac=float(f.mean()), recall200=float(ys[f].sum() / ys.sum()),
                 recall500=float(y5[f].sum() / y5.sum()), precision200=float(ys[f].mean())),
        line_table=pr_table(sc, y, nb, ns, [0.1, 0.17, 0.25, 0.35, 0.5]),
        syl_table=[dict(thr=t, flagged_frac=float((ss >= t).mean()), recall200=float(ys[ss >= t].sum() / ys.sum()),
                        recall500=float(y5[ss >= t].sum() / y5.sum()), precision200=float(ys[ss >= t].mean()))
                   for t in (0.02, 0.04, 0.08, 0.15, 0.3)],
    )
    spec = {"line": {**flags.fit_gbm(X, y), "threshold": thr_line},
            "syllable": {**flags.fit_gbm(Xs, ys, flags.SYL_FEATURES, min_leaf=60), "threshold": thr_syl},
            "fit": dict(n_songs=len(kids), n_lines=int(len(y)), recall_goal=recall_goal,
                        label=f"bad = onset more than {flags.BAD_MS} ms off; threshold = highest with recall(>500 ms) >= goal")}
    if verbose:
        print(f"{len(kids)} songs, {len(y)} lines, {int(y.sum())} bad ({y.mean():.1%}), {int(ys.sum())} bad syllables")
        print(f"LINE     out-of-fold AUC {stats['line_auc']:.3f} (conf only {stats['line_conf_auc']:.3f}); threshold {thr_line:.2f}:",
              {k: round(float(v), 3) for k, v in stats["line"].items()})
        print(f"SYLLABLE out-of-fold AUC {stats['syl_auc']:.3f} (conf only {stats['syl_conf_auc']:.3f}); threshold {thr_syl:.3f}:", stats["syl"])
    return spec, stats


def evaluate_flags(run: Path, kids: list[str], spec: dict) -> dict:
    """Apply ``spec`` to the stored robust results of ``kids`` (unseen songs) and score the flags."""
    from kugiri.eval.run import load_reference

    model = flags.FlagModel(spec)
    nl = nbad_l = tp_l = nfl_l = 0
    ns = nbad = nbad5 = fl = tp = tp5 = unfl5_songs = 0
    fl_lines_syl = 0
    for kid in kids:
        res = flags.apply_flags(load_result(run / f"{kid}.json"), model)
        lines, _ = load_reference(kid)
        ref = {(ln.line_id, k): s.start_ms for ln in lines for k, s in enumerate(ln.syllables) if not s.is_gap}
        err = {(h.line_id, h.syl_index): abs(h.start_ms - ref[(h.line_id, h.syl_index)]) for h in res.hyps}
        bad_line = {}
        for h in res.hyps:
            bad_line[h.line_id] = bad_line.get(h.line_id, False) or err[(h.line_id, h.syl_index)] > flags.BAD_MS
        for li in res.line_info:
            nl += 1
            nbad_l += int(bad_line[li.line_id])
            tp_l += int(li.flagged and bad_line[li.line_id])
            nfl_l += int(li.flagged)
        un5 = 0
        for h in res.hyps:
            e = err[(h.line_id, h.syl_index)]
            ns += 1
            nbad += int(e > 200)
            nbad5 += int(e > 500)
            fl += int(h.flagged)
            tp += int(h.flagged and e > 200)
            tp5 += int(h.flagged and e > 500)
            un5 += int((not h.flagged) and e > 500)
        unfl5_songs += int(un5 > 0)
    return dict(
        n_songs=len(kids), n_lines=nl, n_bad_lines=nbad_l, n_flagged_lines=nfl_l, line_tp=tp_l,
        line_precision=tp_l / max(nfl_l, 1), line_recall=tp_l / max(nbad_l, 1), n_syl=ns, n_bad_syl=nbad, n_bad500=nbad5, flagged_syl=fl,
        syl_precision=tp / max(fl, 1), syl_recall200=tp / max(nbad, 1), syl_recall500=tp5 / max(nbad5, 1), flagged_frac=fl / max(ns, 1),
        songs_with_unflagged500=unfl5_songs,
    )


def main(argv: list[str] | None = None) -> int:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=DATA_DIR / "runs" / "pilot_global_v2")
    ap.add_argument("--recall-goal", type=float, default=0.9)
    ap.add_argument("--out", type=Path, default=flags.MODEL_PATH)
    ap.add_argument("--holdout-val", action="store_true", help="also fit on train only and score the flags on val")
    a = ap.parse_args(argv)
    sp = {r["kid"]: r for r in pq.read_table(MANIFEST_DIR / "pilot_splits.parquet").to_pylist()}
    use = lambda *splits: [k for k, r in sp.items() if r["usable"] and r["split"] in splits]  # noqa: E731
    if a.holdout_val:
        spec, st = fit_models(a.run, use("train"), a.recall_goal)
        print("train-only fit -> val:", evaluate_flags(a.run, use("val"), spec))
        return 0
    spec, st = fit_models(a.run, use("train", "val"), a.recall_goal)
    spec["fit"]["stats"] = st
    a.out.write_text(json.dumps(spec), encoding="utf-8")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
