"""From the model's frame distributions to one start and end per syllable."""

from __future__ import annotations

import numpy as np

from uika.joint.data import FRAME_MS


def window_median(logp: np.ndarray, centre: np.ndarray, half: int = 30) -> np.ndarray:
    """Median of each row's distribution inside ``centre +- half`` frames (fractional frame)."""
    n, T = logp.shape
    idx = np.clip(np.rint(centre).astype(int)[:, None] + np.arange(-half, half + 1), 0, T - 1)
    p = np.exp(np.take_along_axis(logp, idx, 1).astype(np.float64))
    c0 = np.rint(centre).astype(int)[:, None] + np.arange(-half, half + 1)
    p[(c0 < 0) | (c0 >= T)] = 0.0
    p += 1e-12
    p /= p.sum(1, keepdims=True)
    c = p.cumsum(1)
    j = (c < 0.5).sum(1)
    r = np.arange(n)
    prev = np.where(j > 0, c[r, np.maximum(j - 1, 0)], 0.0)
    return c0[r, j] - 0.5 + np.clip((0.5 - prev) / p[r, j], 0, 1)


def order_path(logp: np.ndarray, min_gap: int = 3) -> np.ndarray:
    """Best strictly increasing frames (at least ``min_gap`` apart), one per row: Viterbi."""
    n, T = logp.shape
    best = logp[0].astype(np.float64)
    back = np.zeros((n, T), np.int32)
    for i in range(1, n):
        arg = np.arange(T)
        run = np.maximum.accumulate(best)
        # position of the running maximum
        new = best >= run
        arg = np.maximum.accumulate(np.where(new, arg, 0))
        cur = np.full(T, -np.inf)
        cur[min_gap:] = run[: T - min_gap] + logp[i, min_gap:]
        back[i, min_gap:] = arg[: T - min_gap]
        best = cur
    out = np.zeros(n, np.int64)
    if not np.isfinite(best).any():
        return np.arange(n) * min_gap
    out[-1] = int(best.argmax())
    for i in range(n - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def smooth(logp: np.ndarray, k: int = 2) -> np.ndarray:
    """Log of the probability mass within ``k`` frames: picks a broad peak over a lucky spike."""
    p = np.exp(logp.astype(np.float64))
    c = np.pad(p.cumsum(1), ((0, 0), (k + 1, k)), mode="edge")
    c[:, : k + 1] = 0.0
    return np.log(np.maximum(c[:, 2 * k + 1:] - c[:, : -(2 * k + 1)], 1e-12))


def least_error(logp: np.ndarray, first: float, cap: int = 50) -> float:
    """The frame from ``first`` on with the least expected error, where a miss counts for at most ``cap`` frames."""
    p = np.exp(logp.astype(np.float64))
    p[np.arange(len(p)) < first] = 0.0
    near = np.convolve(p, cap - np.abs(np.arange(-cap, cap + 1)))[cap:-cap]
    near[np.arange(len(p)) < first] = -1.0
    return float(near.argmax())


def decode_line(ls: np.ndarray, le: np.ndarray, half: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """``ls``/``le`` [n, T] log-probs of the starts / ends of one line's syllables -> frames (fractional).
    Starts increase, ends lie between their own start and the next one. Hand timings of a line's last end vary a lot, so
    that one is placed by least expected error instead of at the peak."""
    n = len(ls)
    s = window_median(ls, order_path(smooth(ls)), half)
    s = np.maximum.accumulate(s)
    t = np.arange(ls.shape[1])
    e = np.zeros(n)
    sm = smooth(le)
    e[-1] = max(least_error(le[-1], s[-1]), s[-1])
    for i in range(n - 1):
        m = sm[i].copy()
        m[t < s[i]] = -1e9
        m[t > np.ceil(s[i + 1])] = -1e9
        e[i] = window_median(le[i:i + 1], np.array([m.argmax()]), half)[0]
        e[i] = min(max(e[i], s[i]), s[i + 1])
    return s, e


def to_ms(f: np.ndarray, f0: int) -> np.ndarray:
    return (np.asarray(f) + f0) * FRAME_MS
