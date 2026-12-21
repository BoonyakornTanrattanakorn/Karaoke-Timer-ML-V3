"""Line-level review flags and the song-level "total failure" flag for the robust aligner.

A line is **bad** when at least one of its syllable onsets is more than 200 ms off the reference
(that is what a reviewer would have to fix). ``line_features`` describes how a line was placed
(token confidence, how stretched/squeezed it is, how much vocal activity the emission shows inside
it, its neighbours); boosted trees (``flag_model.json``, fitted by ``kugiri.align.calibrate`` on the
pilot train+val songs) turn them into ``LineInfo.score`` = P(bad). Lines at or above the line
threshold get ``LineInfo.flagged``. A second small model scores every syllable (its own confidence
relative to the line, duration, neighbours, plus the line score) = P(onset > 200 ms off); syllables at
or above the syllable threshold get ``SylHyp.flagged``. Flagging syllables instead of whole lines
catches the same share of the bad onsets with half the flags (see ``summary.md`` of the run).

``song_failure`` is the whole-song flag: a song whose median syllable confidence is tiny (off-vocal
versions, wrong audio, lyrics of another song) cannot be timed at all.

Nothing here reads reference times.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from kugiri.align.common import AlignResult, LineInfo, SylHyp

FEATURES = (
    "conf",  # mean token probability of the line
    "conf_lo",  # 20th percentile of the syllable confidences
    "low_frac",  # fraction of syllables with conf < 0.1
    "log_sec_tok",  # log(seconds per token): stretched lines are large, squeezed ones small
    "max_gap_s",  # longest silence between two consecutive syllables of the line (s, capped at 20)
    "mass_tok",  # emission non-blank mass inside the line per token (is anything sung there?)
    "density",  # emission non-blank mass per frame inside the line
    "prev_conf",
    "next_conf",
    "tied",  # copy of the previous line placed on the same audio
    "dup",  # belongs to a chain of identical adjacent lines
    "rep",  # fraction of repeated syllables ("la la la", "wow wow")
    "log_ntok",
    "log_gap_before",  # log1p(seconds to the previous line)
    "log_gap_after",
    "empty_frac",  # fraction of syllables without letters (interpolated "~")
)
SYL_FEATURES = (
    "line_score", "conf", "conf_z", "log_dur_per_char", "gap_prev_s", "gap_next_s", "prev_conf", "next_conf",
    "relpos", "empty", "tied", "log_nsyl", "dt_prev_s",
)
MODEL_PATH = Path(__file__).with_name("flag_model.json")
BAD_MS = 200  # a line is bad if some onset is off by more than this
SONG_FAIL_CONF = 0.12  # median syllable conf below this = total failure: 7 off-vocal pilot songs 0.03-0.06, worst usable 0.18


def line_features(
    hyps: Sequence[Sequence[SylHyp]],
    n_tokens: Sequence[Sequence[int]],
    pnb_cum: np.ndarray,
    frame_ms: float,
    tied: set[int],
    dup: set[int],
) -> np.ndarray:
    """``[n_lines, len(FEATURES)]``. ``hyps[i]``/``n_tokens[i]``: syllables of line i and their token
    counts; ``pnb_cum``: cumulative sum of the non-blank probability per frame (length T+1)."""
    n = len(hyps)
    X = np.zeros((n, len(FEATURES)), dtype=np.float64)
    conf = np.array([_wmean([h.conf for h in hs], nt) for hs, nt in zip(hyps, n_tokens)])
    starts = [hs[0].start_ms for hs in hyps]
    ends = [max(h.end_ms for h in hs) for hs in hyps]
    T = len(pnb_cum) - 1
    for i, (hs, nt) in enumerate(zip(hyps, n_tokens)):
        sung = [(h, t) for h, t in zip(hs, nt) if t > 0]
        ntok = max(1, sum(nt))
        cs = np.array([h.conf for h, _ in sung]) if sung else np.zeros(1)
        f0 = min(max(int(starts[i] / frame_ms), 0), T)
        f1 = min(max(int(math.ceil(ends[i] / frame_ms)), f0), T)
        mass = float(pnb_cum[f1] - pnb_cum[f0])
        gaps = [(b.start_ms - a.end_ms) / 1000.0 for (a, _), (b, _) in zip(sung, sung[1:])]
        words = [h.text.strip().lower() for h in hs if h.text.strip()]
        prev_gap = (starts[i] - ends[i - 1]) / 1000.0 if i > 0 else 5.0
        next_gap = (starts[i + 1] - ends[i]) / 1000.0 if i + 1 < n else 5.0
        X[i] = (
            conf[i],
            float(np.percentile(cs, 20)),
            float(np.mean(cs < 0.1)),
            math.log(max(ends[i] - starts[i], 1) / 1000.0 / ntok),
            min(max(gaps, default=0.0), 20.0),
            mass / ntok,
            mass / max(f1 - f0, 1),
            conf[i - 1] if i > 0 else 0.5,
            conf[i + 1] if i + 1 < n else 0.5,
            float(i in tied),
            float(i in dup),
            1.0 - len(set(words)) / len(words) if words else 0.0,
            math.log(ntok),
            math.log1p(max(prev_gap, 0.0)),
            math.log1p(max(next_gap, 0.0)),
            1.0 - len(sung) / len(hs),
        )
    return X


def _wmean(vals: Sequence[float], weights: Sequence[int]) -> float:
    w = np.asarray(weights, dtype=float)
    return float(np.average(np.asarray(vals, dtype=float), weights=w)) if w.sum() > 0 else 0.0


# --------------------------------------------------------------------------------------
# Small gradient-boosted trees (numpy only): logistic loss, Newton leaves
# --------------------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_gbm(
    X: np.ndarray, y: np.ndarray, features: Sequence[str] = FEATURES, *, n_trees: int = 100, depth: int = 3,
    lr: float = 0.1, l2: float = 1.0, min_leaf: int = 40, n_bins: int = 32,
) -> dict:
    """Fit depth-limited boosted trees on binary labels ``y``. Returns a JSON-able spec for ``TreeModel``.
    On the pilot lines it beats a logistic regression on the same features (out-of-fold AUC 0.84 vs 0.80)."""
    X = np.asarray(X, dtype=np.float64)
    n, nf = X.shape
    edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)[1:-1])) for j in range(nf)]
    B = np.stack([np.searchsorted(edges[j], X[:, j], side="right") for j in range(nf)], axis=1)
    p0 = float(np.clip(y.mean(), 1e-3, 1 - 1e-3))
    base = math.log(p0 / (1 - p0))
    F = np.full(n, base)
    trees = []
    for _ in range(n_trees):
        pr = _sigmoid(F)
        g, h = pr - y, pr * (1 - pr)
        tree = {"feat": [], "thr": [], "left": [], "right": [], "val": []}
        leaf_of = np.zeros(n, dtype=np.int64)

        def build(idx: np.ndarray, d: int) -> int:
            node = len(tree["feat"])
            G, H = g[idx].sum(), h[idx].sum()
            for key, v in (("feat", -1), ("thr", 0.0), ("left", -1), ("right", -1), ("val", -lr * G / (H + l2))):
                tree[key].append(v)
            if d == 0 or len(idx) < 2 * min_leaf:
                leaf_of[idx] = node
                return node
            best = (1e-9, -1, -1)
            parent = G * G / (H + l2)
            for j in range(nf):
                m = len(edges[j]) + 1
                bg = np.bincount(B[idx, j], weights=g[idx], minlength=m).cumsum()[:-1]
                bh = np.bincount(B[idx, j], weights=h[idx], minlength=m).cumsum()[:-1]
                bc = np.bincount(B[idx, j], minlength=m).cumsum()[:-1]
                ok = (bc >= min_leaf) & (len(idx) - bc >= min_leaf)
                if not ok.any():
                    continue
                gain = bg**2 / (bh + l2) + (G - bg) ** 2 / (H - bh + l2) - parent
                gain[~ok] = -1
                k = int(np.argmax(gain))
                if gain[k] > best[0]:
                    best = (float(gain[k]), j, k)
            if best[1] < 0:
                leaf_of[idx] = node
                return node
            _, j, k = best
            left = B[idx, j] <= k
            tree["feat"][node], tree["thr"][node] = j, float(edges[j][k])
            tree["left"][node] = build(idx[left], d - 1)
            tree["right"][node] = build(idx[~left], d - 1)
            return node

        build(np.arange(n), depth)
        F += np.asarray(tree["val"])[leaf_of]
        trees.append(tree)
    return {"features": list(features), "base": base, "trees": trees}


class TreeModel:
    """Boosted trees (``fit_gbm`` output) + a decision threshold."""

    def __init__(self, spec: dict, features: Sequence[str]):
        if list(spec["features"]) != list(features):
            raise ValueError("flag model was fitted with different features")
        self.base = float(spec["base"])
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in spec["trees"]]
        self.threshold = float(spec.get("threshold", 0.5))
        self.spec = spec

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        F = np.full(len(X), self.base)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), dtype=np.int64)
            while True:
                f = t["feat"][node]
                internal = f >= 0
                if not internal.any():
                    break
                go_left = X[rows, np.where(internal, f, 0)] < t["thr"][node]
                nxt = np.where(go_left, t["left"][node], t["right"][node])
                node = np.where(internal, nxt, node)
            F += t["val"][node]
        return _sigmoid(F)


class FlagModel:
    """Line model + syllable model from ``flag_model.json``."""

    def __init__(self, spec: dict):
        self.line = TreeModel(spec["line"], FEATURES)
        self.syl = TreeModel(spec["syllable"], SYL_FEATURES)

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> "FlagModel | None":
        p = Path(path)
        if not p.exists():
            return None
        return cls(json.loads(p.read_text(encoding="utf-8")))


def syllable_features(hyps: Sequence[SylHyp], line_score: dict[int, float]) -> np.ndarray:
    """``[n_syllables, len(SYL_FEATURES)]`` in ``hyps`` order (grouped by line, as stored in the result)."""
    X = np.zeros((len(hyps), len(SYL_FEATURES)))
    k = 0
    while k < len(hyps):
        e = k
        while e < len(hyps) and hyps[e].line_id == hyps[k].line_id:
            e += 1
        hs = hyps[k:e]
        cs = np.array([h.conf for h in hs])
        mu, sd = float(cs.mean()), float(cs.std()) + 1e-3
        for i, h in enumerate(hs):
            p = hs[i - 1] if i > 0 else None
            n = hs[i + 1] if i + 1 < len(hs) else None
            dur = max((h.end_ms - h.start_ms) / 1000.0, 0.01)
            X[k + i] = (
                line_score.get(h.line_id, 0.0), h.conf, (h.conf - mu) / sd, math.log(dur / max(len(h.text.strip()), 1)),
                (h.start_ms - p.end_ms) / 1000.0 if p else 0.0, (n.start_ms - h.end_ms) / 1000.0 if n else 0.0,
                p.conf if p else 0.5, n.conf if n else 0.5, i / max(len(hs) - 1, 1), float(h.reason == "empty"),
                float(h.reason == "tied"), math.log(len(hs)),
                min(max((h.start_ms - p.start_ms) / 1000.0, 0.0), 5.0) if p else 0.0,
            )
        k = e
    return X


def song_failure(res: AlignResult) -> tuple[float, bool]:
    """(median syllable confidence, total-failure flag)."""
    sung = [h.conf for h in res.hyps if h.reason not in ("empty", "tied")]
    med = float(np.median(sung)) if sung else 0.0
    return med, bool(res.failed or med < SONG_FAIL_CONF)


def apply_flags(res: AlignResult, model: FlagModel | None) -> AlignResult:
    """Fill ``LineInfo.score/flagged``, ``SylHyp.flagged`` and the song-level fields from the stored line
    features. Idempotent; leaves the times untouched. Without a model only the song fields are set."""
    res.song_conf, res.song_failed = song_failure(res)
    if model is None or not res.line_info:
        return res
    sc = model.line.score(np.array([li.feats for li in res.line_info]))
    for li, s_ in zip(res.line_info, sc):
        li.score, li.flagged = float(s_), bool(s_ >= model.line.threshold)
    ss = model.syl.score(syllable_features(res.hyps, {li.line_id: li.score for li in res.line_info}))
    for h, s_ in zip(res.hyps, ss):
        h.flagged = bool(h.reason == "fallback" or s_ >= model.syl.threshold)
    return res
