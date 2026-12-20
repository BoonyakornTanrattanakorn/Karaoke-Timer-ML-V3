"""Alignment metrics for Kugiri (proposal §1a outcome tiers, §5 Phase 2).

Conventions: all times are integer ms. ``err = hyp - ref`` (positive = LATE). Reference and
hypothesis are index-aligned sequences of non-gap timed units (syllables or mora groups). If
the lengths differ the song is ``completed=False`` and contributes nothing except to the
completion rate. ``|e|`` below means absolute value.

Metric definitions (keys of ``SongScore.m`` / ``aggregate()[...]``):

- ``onset_hit_{t}``        fraction of units with |onset err| <= t ms (t in thresholds, default 50/100/200).
- ``offset_hit_all_{t}``   same for offset (end) err, over ALL units (KM ends = next start: inflated).
- ``offset_hit_gap_{t}``   same, only over offset-scored units (see ``offset_scored_mask``).
- ``both_hit_all_{t}``     fraction of units with |onset err| <= t AND |offset err| <= t (all units).
- ``both_hit_gap_{t}``     same, over offset-scored units only.
- ``onset_mae``            mean |onset err|.
- ``onset_median_abs``     median |onset err|.
- ``onset_p95``            95th percentile (linear interp.) of |onset err|.
- ``onset_bias``           signed mean onset err (positive = hypothesis late on average).
- ``onset_gt200/500/1000`` count of units with |onset err| > 200 / 500 / 1000 ms.
- ``offset_{mae,p95,bias}_{all,gap}``  MAE / P95 of |offset err| / signed mean, all vs gap-only units.
- ``t1_frac``              fraction of onsets with -early_tol <= err <= +late_tol (default -100/+45 ms).
- ``frac_le200``           fraction of onsets with |err| <= 200 ms (T1 needs >= 0.995).
- ``unflagged_gt500``      count of units with |onset err| > 500 ms that are NOT flagged (T1 needs 0).
- ``worst_unflagged_err``  max |onset err| over unflagged units (nan if no units).
- ``t1_pass``              1.0 if t1_frac >= 0.95 and frac_le200 >= 0.995 and unflagged_gt500 == 0.
- ``n_flagged``            number of flagged units.
- ``flag_recall``          of units with |onset err| > 200, fraction that are flagged (nan if none).
- ``flag_precision``       of flagged units, fraction with |onset err| > 200 (nan if none flagged).
- ``line_end_{mae,p95,bias}``  per line: err of the last non-gap unit's END; MAE / P95 of |.| / signed mean.
- ``needs_fix``            T3 proxy: count of units with |onset err| > fix_tol (default 100) OR flagged.
- ``needs_fix_frac``       needs_fix / n_units.
- ``needs_fix_per_min``    needs_fix / song minutes (duration passed in, else ref span first start..last end).
- ``n_units`` / ``n_offset_scored`` / ``n_lines``   sizes.

Offsets: KM ``\\k`` ends equal the next syllable's start, so an offset is only meaningful where a
real gap follows, or at the end of a line. ``offset_scored_mask`` marks those reference units.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from kugiri.types import Line

__all__ = [
    "TimedUnit",
    "units_from_lines",
    "offset_scored_mask",
    "SongScore",
    "score_song",
    "aggregate",
    "compare_to_human",
    "format_table",
]

NAN = float("nan")


# --------------------------------------------------------------------------- units


@dataclass
class TimedUnit:
    start_ms: int
    end_ms: int
    line_id: int
    flagged: bool = False  # hypothesis low-confidence / review marker
    gap_after: bool = False  # a real gap (is_gap syllable) follows this unit within its line


def units_from_lines(lines: list[Line], flagged: Sequence[bool] | None = None) -> list[TimedUnit]:
    """Flatten lines to non-gap TimedUnits (gaps skipped, but remembered via ``gap_after``).

    ``flagged``, if given, is aligned with the resulting non-gap unit sequence.
    """
    units: list[TimedUnit] = []
    for line in lines:
        syls = line.syllables
        for i, s in enumerate(syls):
            if s.is_gap:
                continue
            gap_after = i + 1 < len(syls) and syls[i + 1].is_gap
            units.append(TimedUnit(s.start_ms, s.end_ms, line.line_id, False, gap_after))
    if flagged is not None:
        if len(flagged) != len(units):
            raise ValueError(f"flagged has {len(flagged)} entries for {len(units)} non-gap units")
        for u, f in zip(units, flagged):
            u.flagged = bool(f)
    return units


def _line_end_indices(units: Sequence[TimedUnit]) -> list[int]:
    """Index of the last unit of each (contiguous) line_id run."""
    return [i for i in range(len(units)) if i + 1 == len(units) or units[i + 1].line_id != units[i].line_id]


def offset_scored_mask(ref: Sequence[TimedUnit]) -> np.ndarray:
    """True for reference units whose offset is meaningful: followed by a gap, or last in line."""
    mask = np.array([u.gap_after for u in ref], dtype=bool)
    for i in _line_end_indices(ref):
        mask[i] = True
    return mask


# --------------------------------------------------------------------------- core computation


def _nan_if_empty(a: np.ndarray, f) -> float:
    return float(f(a)) if a.size else NAN


def _p95(a: np.ndarray) -> float:
    return float(np.percentile(a, 95)) if a.size else NAN


def _hit(abs_err: np.ndarray, t: float) -> float:
    return float(np.mean(abs_err <= t)) if abs_err.size else NAN


def _compute(
    on: np.ndarray,
    off: np.ndarray,
    mask: np.ndarray,
    flagged: np.ndarray,
    le: np.ndarray,
    duration_s: float,
    cfg: dict[str, Any],
    n_lines: int,
) -> dict[str, float]:
    """All scalar metrics from raw arrays (shared by per-song, micro and nothing else)."""
    m: dict[str, float] = {}
    n = on.size
    aon, aoff = np.abs(on), np.abs(off)
    off_g, aoff_g, on_g = off[mask], aoff[mask], aon[mask]
    m["n_units"] = float(n)
    m["n_offset_scored"] = float(mask.sum())
    m["n_lines"] = float(n_lines)
    for t in cfg["thresholds"]:
        m[f"onset_hit_{t}"] = _hit(aon, t)
        m[f"offset_hit_all_{t}"] = _hit(aoff, t)
        m[f"offset_hit_gap_{t}"] = _hit(aoff_g, t)
        m[f"both_hit_all_{t}"] = _hit(np.maximum(aon, aoff), t)
        m[f"both_hit_gap_{t}"] = _hit(np.maximum(on_g, aoff_g), t)
    m["onset_mae"] = _nan_if_empty(aon, np.mean)
    m["onset_median_abs"] = _nan_if_empty(aon, np.median)
    m["onset_p95"] = _p95(aon)
    m["onset_bias"] = _nan_if_empty(on, np.mean)
    for t in (200, 500, 1000):
        m[f"onset_gt{t}"] = float(np.sum(aon > t))
    for tag, a, s in (("all", aoff, off), ("gap", aoff_g, off_g)):
        m[f"offset_mae_{tag}"] = _nan_if_empty(a, np.mean)
        m[f"offset_p95_{tag}"] = _p95(a)
        m[f"offset_bias_{tag}"] = _nan_if_empty(s, np.mean)
    # T1
    t1 = float(np.mean((on >= -cfg["early_tol"]) & (on <= cfg["late_tol"]))) if n else NAN
    le200 = _hit(aon, 200)
    unfl = (aon > 500) & ~flagged
    m["t1_frac"] = t1
    m["frac_le200"] = le200
    m["unflagged_gt500"] = float(unfl.sum())
    m["worst_unflagged_err"] = _nan_if_empty(aon[~flagged], np.max)
    m["t1_pass"] = float(n > 0 and t1 >= 0.95 and le200 >= 0.995 and not unfl.any())
    # flags
    bad = aon > 200
    m["n_flagged"] = float(flagged.sum())
    m["flag_recall"] = float(flagged[bad].mean()) if bad.any() else NAN
    m["flag_precision"] = float(bad[flagged].mean()) if flagged.any() else NAN
    # line ends
    ale = np.abs(le)
    m["line_end_mae"] = _nan_if_empty(ale, np.mean)
    m["line_end_p95"] = _p95(ale)
    m["line_end_bias"] = _nan_if_empty(le, np.mean)
    # T3 proxy
    fix = int(np.sum((aon > cfg["fix_tol"]) | flagged))
    m["needs_fix"] = float(fix)
    m["needs_fix_frac"] = fix / n if n else NAN
    m["needs_fix_per_min"] = fix / (duration_s / 60.0) if duration_s > 0 else NAN
    return m


# --------------------------------------------------------------------------- per-song score


@dataclass
class SongScore:
    song_id: str
    completed: bool
    n_ref: int
    n_hyp: int
    duration_s: float
    cfg: dict[str, Any]
    m: dict[str, float] = field(default_factory=dict)
    # raw arrays (empty when not completed); err = hyp - ref, ms
    onset_err: np.ndarray = field(default_factory=lambda: np.zeros(0))
    offset_err: np.ndarray = field(default_factory=lambda: np.zeros(0))
    offset_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    flagged: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    line_end_err: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __getattr__(self, name: str) -> float:
        # Only called when normal lookup fails: expose metrics as attributes (score.onset_mae).
        if name.startswith("_") or name == "m":
            raise AttributeError(name)
        try:
            return self.m[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key: str) -> float:
        return self.m[key]


def _cfg(thresholds, early_tol, late_tol, fix_tol) -> dict[str, Any]:
    return {
        "thresholds": tuple(thresholds),
        "early_tol": early_tol,
        "late_tol": late_tol,
        "fix_tol": fix_tol,
    }


def score_song(
    ref: Sequence[TimedUnit],
    hyp: Sequence[TimedUnit],
    *,
    thresholds: Sequence[int] = (50, 100, 200),
    early_tol: float = 100,
    late_tol: float = 45,
    fix_tol: float = 100,
    duration_s: float | None = None,
    song_id: str = "",
) -> SongScore:
    """Score one song. Never raises on length mismatch / empty input: returns completed=False."""
    cfg = _cfg(thresholds, early_tol, late_tol, fix_tol)
    if duration_s is None:
        duration_s = (max(u.end_ms for u in ref) - min(u.start_ms for u in ref)) / 1000.0 if ref else 0.0
    if len(ref) != len(hyp) or len(ref) == 0:
        return SongScore(song_id, False, len(ref), len(hyp), float(duration_s), cfg)

    on = np.array([h.start_ms - r.start_ms for r, h in zip(ref, hyp)], dtype=float)
    off = np.array([h.end_ms - r.end_ms for r, h in zip(ref, hyp)], dtype=float)
    mask = offset_scored_mask(ref)
    flagged = np.array([h.flagged for h in hyp], dtype=bool)
    ends = _line_end_indices(ref)
    le = off[ends]  # error of each line's last non-gap unit end
    m = _compute(on, off, mask, flagged, le, float(duration_s), cfg, len(ends))
    return SongScore(song_id, True, len(ref), len(hyp), float(duration_s), cfg, m, on, off, mask, flagged, le)


# --------------------------------------------------------------------------- aggregation


def _pool(done: list[SongScore], cfg: dict[str, Any]) -> dict[str, float]:
    cat = lambda attr, dt=float: np.concatenate([getattr(s, attr) for s in done]) if done else np.zeros(0, dtype=dt)  # noqa: E731
    m = _compute(
        cat("onset_err"),
        cat("offset_err"),
        cat("offset_mask", bool),
        cat("flagged", bool),
        cat("line_end_err"),
        float(sum(s.duration_s for s in done)),
        cfg,
        int(sum(s.m["n_lines"] for s in done)),
    )
    m.pop("t1_pass")  # per-song criterion; pooled version is meaningless
    return m


def _macro(done: list[SongScore]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not done:
        return out
    for k in done[0].m:
        vals = np.array([s.m[k] for s in done], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[k] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else NAN
    return out


def aggregate(scores: list[SongScore]) -> dict:
    """Micro (pooled over units) + macro (mean of per-song) metrics over completed songs.

    Counts (``*_gt*``, ``unflagged_gt500``, ``needs_fix``) are sums under micro, per-song means
    under macro. Incomplete songs are excluded from both and only lower ``completion_rate``.
    """
    n = len(scores)
    done = [s for s in scores if s.completed]
    if done:
        cfg = done[0].cfg
        if any(s.cfg != cfg for s in done):
            raise ValueError("cannot aggregate scores computed with different tolerances/thresholds")
    else:
        cfg = _cfg((50, 100, 200), 100, 45, 100)

    per_song = []
    for s in scores:
        row: dict[str, Any] = {"song_id": s.song_id, "completed": s.completed, "n_ref": s.n_ref, "n_hyp": s.n_hyp}
        row.update(s.m)
        per_song.append(row)

    ranked = sorted(
        (r for r in per_song if r["completed"]),
        key=lambda r: (r["unflagged_gt500"], r["onset_p95"]),
        reverse=True,
    )
    return {
        "n_songs": n,
        "n_completed": len(done),
        "completion_rate": len(done) / n if n else NAN,
        "t1_song_pass_rate": float(np.mean([s.m["t1_pass"] for s in done])) if done else NAN,
        "micro": _pool(done, cfg),
        "macro": _macro(done),
        "worst_songs": ranked[:10],
        "per_song": per_song,
        "cfg": cfg,
    }


# --------------------------------------------------------------------------- T2: model vs human


def _mae_p95(abs_e: np.ndarray) -> tuple[float, float]:
    return float(np.mean(abs_e)), float(np.percentile(abs_e, 95))


def _boot_stats(abs_e: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = abs_e[idx]
    return s.mean(axis=1), np.percentile(s, 95, axis=1)


def compare_to_human(
    model_errors: Sequence[float],
    human_errors: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    paired: bool = False,
    chunk_elems: int = 20_000_000,
) -> dict:
    """T2 check. Inputs: signed onset errors (ms) of model-vs-label and of human-vs-human.

    Reports MAE and P95 of |err| for each, and a seeded bootstrap 95% CI (percentile) of
    ``model - human`` for both. ``paired=True`` resamples the same indices for both (requires
    equal length, i.e. the same units); otherwise the two sets are resampled independently.
    ``pass`` = model MAE <= human MAE AND model P95 <= human P95 (point estimates, per §1a);
    ``significantly_better`` = upper CI bound of both differences < 0.
    """
    a = np.abs(np.asarray(model_errors, dtype=float))
    b = np.abs(np.asarray(human_errors, dtype=float))
    if a.size == 0 or b.size == 0:
        raise ValueError("model_errors and human_errors must be non-empty")
    if paired and a.size != b.size:
        raise ValueError("paired=True requires equal-length inputs")
    rng = np.random.default_rng(seed)
    mae_a, p95_a = _mae_p95(a)
    mae_b, p95_b = _mae_p95(b)

    d_mae: list[np.ndarray] = []
    d_p95: list[np.ndarray] = []
    per = max(1, chunk_elems // max(a.size, b.size))
    done = 0
    while done < n_boot:
        k = min(per, n_boot - done)
        ia = rng.integers(0, a.size, size=(k, a.size))
        ib = ia if paired else rng.integers(0, b.size, size=(k, b.size))
        ma, pa = _boot_stats(a, ia)
        mb, pb = _boot_stats(b, ib)
        d_mae.append(ma - mb)
        d_p95.append(pa - pb)
        done += k
    d_mae_all, d_p95_all = np.concatenate(d_mae), np.concatenate(d_p95)
    ci = lambda d: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))  # noqa: E731
    ci_mae, ci_p95 = ci(d_mae_all), ci(d_p95_all)
    return {
        "n_model": int(a.size),
        "n_human": int(b.size),
        "model": {"mae": mae_a, "p95": p95_a},
        "human": {"mae": mae_b, "p95": p95_b},
        "diff": {"mae": mae_a - mae_b, "p95": p95_a - p95_b},
        "diff_ci95": {"mae": ci_mae, "p95": ci_p95},
        "pass": bool(mae_a <= mae_b and p95_a <= p95_b),
        "significantly_better": bool(ci_mae[1] < 0 and ci_p95[1] < 0),
        "n_boot": n_boot,
        "seed": seed,
        "paired": paired,
    }


# --------------------------------------------------------------------------- reporting


def _f(v: float, pct: bool = False, dec: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.{dec}f}"


def format_table(agg: dict) -> str:
    """Compact markdown summary of ``aggregate()`` output."""
    th = agg["cfg"]["thresholds"]
    mi, ma = agg["micro"], agg["macro"]
    rows: list[tuple[str, str, bool, int]] = []  # (label, key, pct, decimals)
    for t in th:
        rows.append((f"onset hit ≤{t} ms", f"onset_hit_{t}", True, 1))
    for t in th:
        rows.append((f"both-ends hit ≤{t} ms (gap/line-end)", f"both_hit_gap_{t}", True, 1))
    for t in th:
        rows.append((f"both-ends hit ≤{t} ms (all)", f"both_hit_all_{t}", True, 1))
    rows += [
        ("onset MAE (ms)", "onset_mae", False, 1),
        ("onset median |err| (ms)", "onset_median_abs", False, 1),
        ("onset P95 (ms)", "onset_p95", False, 1),
        ("onset bias, + = late (ms)", "onset_bias", False, 1),
        ("onset >200 ms", "onset_gt200", False, 2),
        ("onset >500 ms", "onset_gt500", False, 2),
        ("onset >1000 ms", "onset_gt1000", False, 2),
        ("T1 window (−100/+45)", "t1_frac", True, 1),
        ("within 200 ms", "frac_le200", True, 2),
        ("unflagged >500 ms", "unflagged_gt500", False, 2),
        ("flag recall (>200 ms)", "flag_recall", True, 1),
        ("flag precision", "flag_precision", True, 1),
        ("offset MAE gap-only (ms)", "offset_mae_gap", False, 1),
        ("line-end MAE (ms)", "line_end_mae", False, 1),
        ("line-end P95 (ms)", "line_end_p95", False, 1),
        ("line-end bias (ms)", "line_end_bias", False, 1),
        ("needs fix (count)", "needs_fix", False, 2),
        ("needs fix / min", "needs_fix_per_min", False, 2),
    ]
    out = [
        f"**Songs:** {agg['n_completed']}/{agg['n_songs']} completed "
        f"({_f(agg['completion_rate'], True)}); T1 song pass rate {_f(agg['t1_song_pass_rate'], True)}",
        "",
        "| metric | micro | macro |",
        "|---|---:|---:|",
    ]
    for label, key, pct, dec in rows:
        out.append(f"| {label} | {_f(mi.get(key, NAN), pct, dec)} | {_f(ma.get(key, NAN), pct, dec)} |")
    if agg["worst_songs"]:
        out += ["", "Worst songs (unflagged >500 ms, then onset P95):", "", "| song | unflagged>500 | P95 (ms) | MAE (ms) |", "|---|---:|---:|---:|"]
        for r in agg["worst_songs"]:
            out.append(f"| {r['song_id']} | {int(r['unflagged_gt500'])} | {_f(r['onset_p95'])} | {_f(r['onset_mae'])} |")
    return "\n".join(out)
