"""Per-song check for references that are shifted (or drift) as a whole against their audio.

    uv run python -m kugiri.data.ref_offset --run-name pilot_global_mix
    uv run python -m kugiri.data.ref_offset --run-dir data/runs/some_run --out data/manifest/ref_offset.parquet

Some Karaoke Mugen timings are late or early by a constant (song 057604aa: about +110 ms against
the audio), or slide over the song (frame-rate mix-ups). Training on them teaches the refiner a
wrong offset. This module compares Stage A hypotheses (any run directory made by ``kugiri.eval.run``
or ``kugiri.refine.infer``: ``<kid>.json`` per song) with the KM reference and writes one row per song.
**For cleaning TRAINING data only**; do not use it to move or drop test songs.

Method, per song (all times in ms)
----------------------------------
1. ``d = hyp onset - reference onset`` for every non-gap syllable that is not flagged and has CTC
   confidence >= ``--min-conf`` (0.2; flagged / zero-confidence runs fall back to all unflagged).
2. Robust centre: the densest 100 ms window of ``d`` (mode-like), then the median of the points within
   +-150 ms of it (inliers). Songs where Stage A is simply wrong (alignment lost) have no such cluster:
   ``inlier_frac < 0.5`` or ``n < 20`` -> ``reliable = False``, no verdict (``quality.parquet`` is the
   tool for those).
3. Stage A is not unbiased and the bias depends on the sound class (vowel onsets are timed differently
   from stops or fricatives), so the per-song offset is taken after subtracting a per-class bias: for
   each onset class the pooled median of ``d - (song offset)`` over all reliable songs, plus the global
   median song offset. A song heavy in vowel-initial mora then does not look shifted.
4. ``offset_ms`` = median of ``d - class_bias`` over the inliers, minus the median over reliable songs,
   so 0 means "as aligned as the typical song". **Positive: the reference is early for the audio**
   (Stage A hears the syllable later than the label): add ``offset_ms`` to reference times to correct.
   ``spread_ms`` = 1.4826 * MAD of the inliers; ``slope_ms_per_min`` = Theil-Sen slope of ``d`` over the
   reference time; ``drift_ms`` = slope * (time span of the inliers); ``spread_detrended_ms`` = the
   spread left after removing that line (a real linear drift shrinks it, scattered Stage A errors do not).
5. Thresholds come from the distribution over reliable songs: ``shift_thr = max(--min-shift-ms,
   k * sigma_bulk)`` with ``sigma_bulk`` = 1.4826 * MAD of ``offset_ms`` over reliable songs (the usual
   per-song error of the estimator + aligner), likewise ``drift_thr``. A song is ``suspicious`` if it is
   reliable and (|offset| >= shift_thr and |offset| > 3 standard errors, or |drift| >= drift_thr and the
   line removes >= 15% of the spread). ``severity`` is ``strong`` from 2 x shift_thr (offset) and
   ``moderate`` below that: training can drop strong ones, and correct (or just down-weight) moderate
   ones, ideally only when ``spread_ms`` is small (<= ~50 ms) so the offset is well determined.
   The chosen values and a sensitivity table are printed and stored in ``<out>.summary.json``.

Output columns of the parquet: ``kid, offset_ms, spread_ms, slope_ms_per_min, drift_ms, n, suspicious``
plus ``offset_raw_ms`` (no class correction, not recentred), ``n_cand``, ``inlier_frac``, ``reliable``,
``spread_detrended_ms``, ``flag`` (``shift`` / ``drift`` / ``shift+drift`` / ``unreliable`` / ``error: ...`` /
empty), ``severity`` (``strong`` / ``moderate`` / empty), ``duration_s``.
The summary also lists suspicious songs per split when split files are given (never modified).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.config import DATA_DIR, KMBASE_DIR, MANIFEST_DIR

MAX_WORKERS = 4
CLASSES = ("V", "stop", "fric", "nasal", "liquid", "glide", "N", "Q", "other")
CLS_INDEX = {c: i for i, c in enumerate(CLASSES)}
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

# estimator constants
DENSE_WINDOW_MS = 100.0
INLIER_TOL_MS = 150.0
MIN_N = 20
MIN_INLIER_FRAC = 0.5
DRIFT_MIN_GAIN = 0.85  # detrended spread must be <= this x spread for a drift flag
SE_FACTOR = 3.0  # offset must exceed this many standard errors of the median
THEIL_SEN_MAX_PTS = 300


# ---------------------------------------------------------------------------- sound classes


def mora_class(token: str | None) -> str:
    """Onset class of the first mora token of a syllable (``None`` / English / failed -> ``other``)."""
    if not token:
        return "other"
    if token == "N":
        return "N"
    if token == "Q":
        return "Q"
    if token[0] in "aiueo":
        return "V"
    if token.startswith(("ch", "ts", "sh")):
        return "fric"
    if token[0] in "kgtdpb":
        return "stop"
    if token[0] in "szjhf":
        return "fric"
    if token[0] in "nm":
        return "nasal"
    if token[0] == "r":
        return "liquid"
    if token[0] in "yw":
        return "glide"
    return "other"


# ---------------------------------------------------------------------------- pure estimators


def densest_center(x: np.ndarray, window: float = DENSE_WINDOW_MS) -> float:
    """Median of the ``window``-wide stretch of sorted ``x`` that holds the most points."""
    xs = np.sort(np.asarray(x, dtype=float))
    hi = np.searchsorted(xs, xs + window, side="right")
    k = int(np.argmax(hi - np.arange(len(xs))))
    return float(np.median(xs[k:hi[k]]))


def robust_center(x: np.ndarray, tol: float = INLIER_TOL_MS) -> tuple[float, np.ndarray]:
    """(centre, inlier mask): densest window, then median of the points within ``tol`` of it, twice."""
    c = densest_center(x)
    inl = np.abs(x - c) <= tol
    for _ in range(2):
        if not inl.any():
            break
        c = float(np.median(x[inl]))
        inl = np.abs(x - c) <= tol
    return c, inl


def mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def theil_sen_slope(t: np.ndarray, y: np.ndarray, max_pts: int = THEIL_SEN_MAX_PTS) -> float:
    """Median pairwise slope dy/dt (y units per t unit); ``t`` need not be sorted. nan if < 3 points."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 3:
        return float("nan")
    if len(t) > max_pts:  # even subsample over time: O(max_pts^2) pairs
        o = np.argsort(t, kind="stable")
        sel = o[np.linspace(0, len(t) - 1, max_pts).astype(int)]
        t, y = t[sel], y[sel]
    dt = t[None, :] - t[:, None]
    dy = y[None, :] - y[:, None]
    iu = np.triu_indices(len(t), 1)
    dt, dy = dt[iu], dy[iu]
    ok = dt > 1e-9
    if not ok.any():
        return float("nan")
    return float(np.median(dy[ok] / dt[ok]))


@dataclass
class SongSamples:
    """Compact per-syllable arrays of one song (aligned, non-gap syllables in scoring order)."""

    kid: str
    d: np.ndarray  # float32: hyp onset - reference onset, ms
    t: np.ndarray  # float32: reference onset, ms
    conf: np.ndarray  # float32
    flagged: np.ndarray  # bool
    cls: np.ndarray  # int8 index into CLASSES
    duration_s: float = float("nan")
    error: str = ""


def candidate_mask(s: SongSamples, min_conf: float) -> np.ndarray:
    m = ~s.flagged & np.isfinite(s.d)
    if s.conf.size and float(s.conf[m].max(initial=0.0)) > 0.0:  # runs without confidence: take all unflagged
        m &= s.conf >= min_conf
    return m


def raw_estimate(s: SongSamples, min_conf: float = 0.2) -> dict[str, Any]:
    """Pass 1: raw (no class correction) robust offset of one song."""
    m = candidate_mask(s, min_conf)
    n_cand = int(m.sum())
    out: dict[str, Any] = {"n_cand": n_cand, "offset_raw_ms": float("nan"), "inlier_frac": 0.0, "n": 0,
                           "reliable": False, "inl_idx": np.zeros(0, dtype=np.int64)}
    if n_cand < MIN_N:
        return out
    idx = np.flatnonzero(m)
    c, inl = robust_center(s.d[idx].astype(float))
    out.update(offset_raw_ms=c, inlier_frac=float(inl.mean()), n=int(inl.sum()), inl_idx=idx[inl])
    out["reliable"] = out["inlier_frac"] >= MIN_INLIER_FRAC and out["n"] >= MIN_N
    return out


def class_bias(samples: list[SongSamples], raws: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
    """Per-class Stage A bias (ms, length ``len(CLASSES)``) and the global song-offset median.

    Pooled median of ``d - (song raw offset)`` per class over the inliers of reliable songs, plus the
    median raw offset: robust to a few shifted songs, independent of song composition."""
    rel = [(s, r) for s, r in zip(samples, raws) if r["reliable"]]
    if not rel:
        return np.zeros(len(CLASSES)), 0.0
    g = float(np.median([r["offset_raw_ms"] for _, r in rel]))
    pools: list[list[np.ndarray]] = [[] for _ in CLASSES]
    for s, r in rel:
        idx = r["inl_idx"]
        x = s.d[idx].astype(float) - r["offset_raw_ms"]
        for ci in np.unique(s.cls[idx]):
            pools[int(ci)].append(x[s.cls[idx] == ci])
    bias = np.full(len(CLASSES), g)
    for ci, p in enumerate(pools):
        if p:
            v = np.concatenate(p)
            if len(v) >= 50:  # rare classes keep the global bias
                bias[ci] = g + float(np.median(v))
    return bias, g


def song_estimate(s: SongSamples, bias: np.ndarray, min_conf: float = 0.2) -> dict[str, Any]:
    """Pass 2: class-corrected offset, spread, slope, drift of one song (before re-centring)."""
    raw = raw_estimate(s, min_conf)
    out: dict[str, Any] = {"offset_ms": float("nan"), "spread_ms": float("nan"), "slope_ms_per_min": float("nan"),
                           "drift_ms": float("nan"), "spread_detrended_ms": float("nan"), "n": raw["n"], "n_cand": raw["n_cand"],
                           "offset_raw_ms": raw["offset_raw_ms"], "inlier_frac": raw["inlier_frac"],
                           "reliable": False, "se_ms": float("nan")}
    if raw["n_cand"] < MIN_N:
        return out
    idx = np.flatnonzero(candidate_mask(s, min_conf))
    x = s.d[idx].astype(float) - bias[s.cls[idx]]
    c, inl = robust_center(x)
    xi, ti = x[inl], s.t[idx][inl].astype(float)
    n = int(inl.sum())
    out.update(n=n, inlier_frac=float(inl.mean()), offset_ms=c)
    out["reliable"] = out["inlier_frac"] >= MIN_INLIER_FRAC and n >= MIN_N
    if n:
        sp = mad_sigma(xi)
        out["spread_ms"] = sp
        out["se_ms"] = 1.2533 * sp / math.sqrt(n)
        slope = theil_sen_slope(ti, xi)  # ms per ms
        out["slope_ms_per_min"] = slope * 60000.0 if slope == slope else float("nan")
        out["drift_ms"] = slope * float(ti.max() - ti.min()) if slope == slope else float("nan")
        if slope == slope:
            res = xi - slope * ti
            out["spread_detrended_ms"] = mad_sigma(res)
    return out


@dataclass
class Thresholds:
    center_ms: float  # median offset over reliable songs (subtracted from offset_ms)
    sigma_ms: float  # robust sigma of offset_ms over reliable songs
    shift_ms: float
    drift_sigma_ms: float
    drift_ms: float
    k: float
    min_shift_ms: float
    min_drift_ms: float
    n_reliable: int


def choose_thresholds(est: list[dict[str, Any]], *, k: float = 4.0, min_shift_ms: float = 40.0,
                      min_drift_ms: float = 60.0) -> Thresholds:
    """Thresholds from the distribution of per-song estimates (reliable songs only)."""
    rel = [e for e in est if e["reliable"]]
    if len(rel) < 5:
        return Thresholds(0.0, float("nan"), min_shift_ms, float("nan"), min_drift_ms, k, min_shift_ms, min_drift_ms, len(rel))
    off = np.array([e["offset_ms"] for e in rel])
    center = float(np.median(off))
    sig = mad_sigma(off)
    dr = np.array([e["drift_ms"] for e in rel if e["drift_ms"] == e["drift_ms"]])
    dsig = mad_sigma(dr) if dr.size else float("nan")
    drift_thr = max(min_drift_ms, k * dsig) if dsig == dsig else min_drift_ms
    return Thresholds(center, sig, max(min_shift_ms, k * sig), dsig, drift_thr, k, min_shift_ms, min_drift_ms, len(rel))


def verdict(e: dict[str, Any], thr: Thresholds) -> tuple[bool, str]:
    """(suspicious, flag text) for one song estimate whose offset is already re-centred."""
    if not e["reliable"]:
        return False, "unreliable"
    flags = []
    off = abs(e["offset_ms"])
    if off >= thr.shift_ms and off > SE_FACTOR * e["se_ms"]:
        flags.append("shift")
    if (e["drift_ms"] == e["drift_ms"] and abs(e["drift_ms"]) >= thr.drift_ms
            and e["spread_detrended_ms"] <= DRIFT_MIN_GAIN * e["spread_ms"]):
        flags.append("drift")
    return bool(flags), "+".join(flags)


# ---------------------------------------------------------------------------- IO

_WORKER_CFG: dict[str, Any] = {}


def _init_worker(kmbase: str) -> None:
    _WORKER_CFG["kmbase"] = Path(kmbase)


def load_samples(kid: str, run_dir: Path, kmbase: Path) -> SongSamples:
    """Hypothesis + reference of one kid -> :class:`SongSamples` (``error`` set instead of raising)."""
    from kugiri.align.common import load_result
    from kugiri.data.mora import line_to_mora
    from kugiri.eval.run import load_reference

    empty = np.zeros(0, dtype=np.float32)
    bad = SongSamples(kid, empty, empty, empty, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int8))
    try:
        lines, dur = load_reference(kid, kmbase)
        res = load_result(Path(run_dir) / f"{kid}.json")
    except Exception as e:
        bad.error = f"{type(e).__name__}: {e}"
        return bad
    bad.duration_s = float(res.audio_dur_s or dur or float("nan"))
    if res.failed:
        bad.error = f"Stage A failed: {res.error}"
        return bad
    by_line = {ln.line_id: ln for ln in lines}
    first_tok: dict[tuple[int, int], str | None] = {}
    for ln in lines:
        try:
            for g in line_to_mora(ln):
                first_tok[(ln.line_id, g.syllable_index)] = g.mora[0] if g.mora else None
        except Exception:
            pass
    d, t, c, f, cl = [], [], [], [], []
    for h in res.hyps:
        ln = by_line.get(h.line_id)
        if ln is None or h.syl_index >= len(ln.syllables) or ln.syllables[h.syl_index].is_gap:
            bad.error = "hypotheses do not match the reference syllables"
            return bad
        ref = ln.syllables[h.syl_index].start_ms
        d.append(h.start_ms - ref)
        t.append(ref)
        c.append(h.conf)
        f.append(h.flagged)
        cl.append(CLS_INDEX[mora_class(first_tok.get((h.line_id, h.syl_index)))])
    return SongSamples(kid, np.array(d, np.float32), np.array(t, np.float32), np.array(c, np.float32),
                       np.array(f, bool), np.array(cl, np.int8), bad.duration_s)


def _load_job(job: tuple[str, str]) -> SongSamples:
    return load_samples(job[0], Path(job[1]), _WORKER_CFG["kmbase"])


def list_kids(run_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(run_dir).glob("*.json") if _UUID.match(p.stem))


def read_split_file(path: Path | None) -> dict[str, str]:
    if path is None or not Path(path).exists():
        return {}
    import pyarrow.parquet as pq

    return {r["kid"]: r["split"] for r in pq.read_table(path, columns=["kid", "split"]).to_pylist()}


def compute(run_dir: Path, kids: list[str], *, kmbase: Path = KMBASE_DIR, workers: int = 2, min_conf: float = 0.2,
            k: float = 4.0, min_shift_ms: float = 40.0, min_drift_ms: float = 60.0,
            progress: bool = False) -> tuple[list[dict[str, Any]], Thresholds, np.ndarray, float]:
    """Rows (one dict per kid, in ``kids`` order), thresholds, per-class bias, global median offset."""
    workers = max(1, min(int(workers), MAX_WORKERS))
    jobs = [(kid, str(run_dir)) for kid in kids]
    if workers == 1 or len(jobs) < 8:
        _init_worker(str(kmbase))
        samples = [_load_job(j) for j in jobs]
    else:
        with Pool(workers, initializer=_init_worker, initargs=(str(kmbase),)) as pool:
            samples = []
            for i, s in enumerate(pool.imap(_load_job, jobs, chunksize=8), 1):
                samples.append(s)
                if progress and i % 500 == 0:
                    print(f"  loaded {i}/{len(jobs)}", flush=True)
    ok = [s for s in samples if not s.error]
    raws = [raw_estimate(s, min_conf) for s in ok]
    bias, g = class_bias(ok, raws)
    est = {s.kid: song_estimate(s, bias, min_conf) for s in ok}
    thr = choose_thresholds(list(est.values()), k=k, min_shift_ms=min_shift_ms, min_drift_ms=min_drift_ms)
    rows = []
    for s in samples:
        if s.error:
            rows.append(_row(s.kid, None, False, f"error: {s.error}", s.duration_s))
            continue
        e = dict(est[s.kid])
        e["offset_ms"] = e["offset_ms"] - thr.center_ms
        sus, flag = verdict(e, thr)
        sev = ""
        if sus:
            strong = abs(e["offset_ms"]) >= 2 * thr.shift_ms
            sev = "strong" if strong else "moderate"
        rows.append(_row(s.kid, e, sus, flag, s.duration_s, sev))
    return rows, thr, bias, g


def _row(kid: str, e: dict[str, Any] | None, sus: bool, flag: str, duration_s: float,
         severity: str = "") -> dict[str, Any]:
    nan = float("nan")
    e = e or {}
    return {"kid": kid, "offset_ms": e.get("offset_ms", nan), "spread_ms": e.get("spread_ms", nan),
            "slope_ms_per_min": e.get("slope_ms_per_min", nan), "drift_ms": e.get("drift_ms", nan),
            "n": int(e.get("n", 0)), "suspicious": bool(sus), "offset_raw_ms": e.get("offset_raw_ms", nan),
            "spread_detrended_ms": e.get("spread_detrended_ms", nan), "severity": severity,
            "n_cand": int(e.get("n_cand", 0)), "inlier_frac": float(e.get("inlier_frac", 0.0)),
            "reliable": bool(e.get("reliable", False)), "flag": flag,
            "duration_s": float(duration_s) if duration_s == duration_s else nan}


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    tmp.replace(path)


def sensitivity(rows: list[dict[str, Any]], levels=(30, 40, 50, 60, 75, 100, 150)) -> dict[str, int]:
    rel = [r for r in rows if r["reliable"]]
    return {f">={x}ms": sum(abs(r["offset_ms"]) >= x for r in rel) for x in levels}


def summarise(rows: list[dict[str, Any]], thr: Thresholds, bias: np.ndarray, g: float,
              splits: dict[str, dict[str, str]]) -> dict[str, Any]:
    rel = [r for r in rows if r["reliable"]]
    off = np.array([r["offset_ms"] for r in rel])
    out: dict[str, Any] = {
        "n_songs": len(rows), "n_reliable": len(rel), "n_unreliable": sum(r["flag"] == "unreliable" for r in rows),
        "n_error": sum(r["flag"].startswith("error") for r in rows),
        "n_suspicious": sum(r["suspicious"] for r in rows),
        "global_bias_ms": g, "class_bias_ms": {c: round(float(b), 1) for c, b in zip(CLASSES, bias)},
        "thresholds": {k: (None if isinstance(v, float) and v != v else v) for k, v in thr.__dict__.items()},
        "offset_percentiles": {str(p): float(np.percentile(off, p)) for p in (1, 5, 25, 50, 75, 95, 99)} if off.size else {},
        "sensitivity_reliable_songs_abs_offset": sensitivity(rows),
        "suspicious_kids": [r["kid"] for r in rows if r["suspicious"]],
        "by_split": {},
    }
    for name, mp in splits.items():
        tab: dict[str, dict[str, Any]] = {}
        for r in rows:
            sp = mp.get(r["kid"], "?")
            t = tab.setdefault(sp, {"n": 0, "suspicious": 0, "unreliable": 0, "kids": []})
            t["n"] += 1
            t["unreliable"] += r["flag"] == "unreliable"
            if r["suspicious"]:
                t["suspicious"] += 1
                t["kids"].append(r["kid"])
        out["by_split"][name] = tab
    return out


def format_summary(s: dict[str, Any]) -> str:
    t = s["thresholds"]
    lines = [
        f"songs {s['n_songs']}: reliable {s['n_reliable']}, unreliable (Stage A lost / too few) {s['n_unreliable']}, "
        f"error {s['n_error']}; suspicious {s['n_suspicious']}",
        f"global Stage A bias (median hyp-ref) {s['global_bias_ms']:.1f} ms; per class: {s['class_bias_ms']}",
        f"offset_ms over reliable songs (percentiles): {{{', '.join(f'{k}%: {v:.0f}' for k, v in s['offset_percentiles'].items())}}}",
        f"sigma_bulk {t['sigma_ms']:.1f} ms -> shift threshold max({t['min_shift_ms']:.0f}, {t['k']:g} x sigma) = "
        f"{t['shift_ms']:.1f} ms; drift sigma {t['drift_sigma_ms']} -> drift threshold {t['drift_ms']:.1f} ms",
        f"songs with |offset| over a level (reliable only): {s['sensitivity_reliable_songs_abs_offset']}",
    ]
    for name, tab in s["by_split"].items():
        lines.append(f"by split [{name}]: " + ", ".join(
            f"{sp}: {v['suspicious']}/{v['n']} suspicious ({v['unreliable']} unreliable)" for sp, v in sorted(tab.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-name", help="run directory name under data/runs")
    g.add_argument("--run-dir", type=Path)
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "ref_offset.parquet")
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    ap.add_argument("--kids-file", type=Path, default=None, help="restrict to these kids (default: all in the run)")
    ap.add_argument("--splits", type=Path, nargs="*", default=[MANIFEST_DIR / "splits.parquet", MANIFEST_DIR / "pilot_splits.parquet"],
                    help="split parquet files used ONLY for the per-split report")
    ap.add_argument("--workers", type=int, default=2, help=f"processes (max {MAX_WORKERS})")
    ap.add_argument("--min-conf", type=float, default=0.2)
    ap.add_argument("--k", type=float, default=4.0, help="threshold = max(floor, k x robust sigma of the bulk)")
    ap.add_argument("--min-shift-ms", type=float, default=40.0)
    ap.add_argument("--min-drift-ms", type=float, default=60.0)
    a = ap.parse_args(argv)
    run_dir = a.run_dir or (a.runs_dir / a.run_name)
    kids = list_kids(run_dir)
    if a.kids_file:
        from kugiri.eval.run import read_kids

        want = set(read_kids(a.kids_file))
        kids = [k for k in kids if k in want]
    if not kids:
        print(f"no <kid>.json hypotheses in {run_dir}", file=sys.stderr)
        return 1
    rows, thr, bias, glob = compute(run_dir, kids, kmbase=a.kmbase, workers=a.workers, min_conf=a.min_conf, k=a.k,
                                    min_shift_ms=a.min_shift_ms, min_drift_ms=a.min_drift_ms, progress=True)
    write_rows(rows, a.out)
    splits = {p.name: read_split_file(p) for p in a.splits if Path(p).exists()}
    summ = summarise(rows, thr, bias, glob, splits)
    summ["run_dir"] = str(run_dir)
    a.out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(format_summary(summ))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
