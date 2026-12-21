"""Per-kara label-quality score from the parsed ``.ass`` + mora conversion (proposal §4.5).

    uv run python -m kugiri.data.quality                 # all JA karas -> manifest/quality.parquet
    uv run python -m kugiri.data.quality --sample 2000   # quick look
    uv run python -m kugiri.data.quality --rescore       # re-apply thresholds to the stored raw signals

Two stages, kept separate so thresholds can be re-calibrated without re-parsing 25k files:

1. :func:`compute_signals` -> flat dict of raw signals (counts, fractions, rates). Pure function of
   a :class:`~kugiri.data.ass.ParsedAss` (+ the media duration from the catalogue).
2. :func:`score_signals` -> ``(score, usable, reason)``.

Scoring (simple on purpose)
---------------------------
Every *soft* signal ``s`` has a ramp ``(lo, hi, w)`` in :data:`RAMPS`:
``penalty = clip((s - lo) / (hi - lo), 0, 1)`` and ``score = prod(1 - w * penalty)``. So a signal
below ``lo`` costs nothing, at ``hi`` or above it costs the full weight ``w``. ``lo``/``hi`` were
set from the distribution over the whole JA catalogue (``lo`` ~ where the bulk of "normal" karas
ends, ``hi`` ~ clearly broken; see the calibration comment next to :data:`RAMPS`).

*Hard* failures (:func:`hard_failures`) force ``usable = False`` regardless of the score: no
karaoke lines, parse error, off-vocal version, too few syllables, lyrics running far past the end of the media,
or (almost) all syllables failing mora conversion. Otherwise ``usable = score >= USABLE_SCORE``.
``reason`` lists the hard failures then the soft signals with the largest penalty
(``name=value``), ``"ok"`` if nothing was penalised.

Signals (all per kara; "syl" = non-gap syllable, one ``\\k`` block)
-------------------------------------------------------------------
``blob_frac``       share of syl that are blobs: a non-English syllable with >= 4 mora, an English
                    one with >= 12 letters, or any with >= 3 mora lasting >= 3 s. Word-level timing
                    instead of syllable timing: boundaries inside are unknown.
``zero_dur_frac``   share of syl with duration 0 (incl. clamped negative ``\\k``).
``neg_dur_frac``    negative ``\\k`` values per syl (clamped to 0 by the parser).
``overlap_line_frac`` lines whose first sung syllable starts > 500 ms before the previous same-style
                    line's last sung syllable ended (gap/lead-in syllables ignored, unlike the
                    parser's ``overlapping_lines`` issue which uses the line Start incl. lead-in).
``ksum_over_frac``  lines whose ``sum(\\k)`` exceeds the line's End-Start by > 300 ms (syllables
                    run past the line end).
``ksum_under_frac`` lines whose ``sum(\\k)`` is short by > 4 s (timing stops long before End).
``fail_frac``       share of syl the mora converter could not handle (``ok=False``).
``english_frac``    share of syl that are English spans (no mora labels for them).
``fast_frac``       share of timed syl faster than 20 mora/s (<50 ms per mora).
``line_rate_fast_frac`` share of lines (>= 3 mora) sung faster than 14 mora/s.
``median_rate``     median mora/s over lines; also flagged when very low (< 1.5).
``used_fallback``   1.0 if no ``Comment ... karaoke`` lines existed and Dialogue lines were used.
                    Mostly legacy-format files with good timing: soft penalty only.
``const_line_frac`` share of lines (>= 5 syl) whose syllable durations are all within 20 ms of each
                    other: evenly-split ("lazy") timing.
``coverage``        sung time (sum of line sung spans) / media duration; very low = lyrics cover a
                    sliver of the song.
``beyond_media_s``  how far the last syllable ends past the media duration (>0 = mismatch).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.config import KMBASE_DIR, MANIFEST_DIR
from kugiri.data.ass import ParsedAss, parse_ass
from kugiri.data.mora import line_to_mora

# KM "Off Vocal" version tag: the recording has no lead vocal, so there is nothing to align.
OFF_VOCAL_TAG = "c0cc87b9-55b9-40f0-878a-fbb9e34c151e"

# ---------------------------------------------------------------------------- thresholds
# Calibrated on the 24,698 JA karas (see report): lo ~ roughly the 85-95th percentile of the
# signal (normal timing sits below it), hi ~ clearly pathological; w = how much a fully
# penalised signal can cost. USABLE_SCORE ~ the point where several signals are mildly bad or
# one is badly bad.
RAMPS: dict[str, tuple[float, float, float]] = {
    # signal:               lo,    hi,   weight
    "blob_frac": (0.10, 0.50, 0.70),
    "zero_dur_frac": (0.05, 0.30, 0.50),
    "neg_dur_frac": (0.00, 0.05, 0.30),
    "overlap_line_frac": (0.10, 0.60, 0.40),
    "ksum_over_frac": (0.10, 0.50, 0.30),
    "ksum_under_frac": (0.10, 0.50, 0.30),
    "fail_frac": (0.02, 0.20, 0.80),
    "english_frac": (0.30, 0.80, 0.40),
    "fast_frac": (0.03, 0.20, 0.50),
    "line_rate_fast_frac": (0.05, 0.30, 0.50),
    "median_rate_low": (1.5, 0.5, 0.40),  # inverted ramp: smaller is worse
    "used_fallback": (0.0, 1.0, 0.15),
    "const_line_frac": (0.30, 0.90, 0.60),
    "coverage_low": (0.30, 0.05, 0.50),  # inverted ramp
    "beyond_media_s": (2.0, 20.0, 0.60),
}
USABLE_SCORE = 0.70
MIN_SYLLABLES = 20
BLOB_MORA = 4
BLOB_ENGLISH_LETTERS = 12
BLOB_LONG_MORA = 3
BLOB_LONG_MS = 3000
FAST_MORA_PER_S = 20.0
LINE_FAST_MORA_PER_S = 14.0
CONST_TOL_MS = 20
CONST_MIN_SYL = 5
OVERLAP_MS = 500
KSUM_OVER_MS = 300
KSUM_UNDER_MS = -4000
HARD_BEYOND_MEDIA_S = 60.0
HARD_FAIL_FRAC = 0.5


# ---------------------------------------------------------------------------- stage 1: raw signals


def empty_signals() -> dict[str, Any]:
    return {
        "n_lines": 0, "n_syl": 0, "n_gap": 0, "n_mora": 0, "n_english_syl": 0,
        "first_start_s": float("nan"), "last_end_s": float("nan"), "sung_s": 0.0,
        "used_fallback": False, "no_lines": True, "parse_error": "",
        "blob_frac": float("nan"), "max_syl_mora": 0, "mean_mora_per_syl": float("nan"),
        "zero_dur_frac": float("nan"), "neg_dur_frac": float("nan"),
        "overlap_line_frac": float("nan"), "ksum_over_frac": float("nan"),
        "ksum_under_frac": float("nan"), "ksum_median_abs_ms": float("nan"),
        "fail_frac": float("nan"), "english_frac": float("nan"),
        "fast_frac": float("nan"), "line_rate_fast_frac": float("nan"), "median_rate": float("nan"),
        "const_line_frac": float("nan"), "coverage": float("nan"), "beyond_media_s": 0.0,
        "duration_s": float("nan"),
    }


def _frac(a: float, b: float) -> float:
    return a / b if b else float("nan")


def compute_signals(parsed: ParsedAss, duration_s: float | None = None) -> dict[str, Any]:
    """Raw quality signals for one parsed kara (never raises on empty input)."""
    sig = empty_signals()
    sig["used_fallback"] = bool(parsed.used_fallback)
    sig["duration_s"] = float(duration_s) if duration_s else float("nan")
    lines = parsed.lines
    sig["n_lines"] = len(lines)
    if not lines:
        return sig
    sig["no_lines"] = False

    n_syl = n_gap = n_mora = n_eng = n_fail = n_blob = 0
    n_fast = n_timed = n_const_lines = n_const_eligible = n_rate_lines = n_rate_fast = 0
    max_mora = 0
    line_rates: list[float] = []
    sung = 0.0
    spans: list[tuple[int, int, str]] = []  # (first sung start, last sung end, style)
    for line in lines:
        syls = line.syllables
        sung_syls = [s for s in syls if not s.is_gap]
        if sung_syls:
            spans.append((sung_syls[0].start_ms, sung_syls[-1].end_ms, line.style))
        n_gap += sum(s.is_gap for s in syls)
        groups = line_to_mora(line)
        line_mora = 0
        durs: list[int] = []
        for g in groups:
            s = syls[g.syllable_index]
            dur = s.end_ms - s.start_ms
            n_syl += 1
            durs.append(dur)
            nm = len(g.mora)
            is_eng = g.english is not None or g.kind in ("english", "english_inferred")
            if is_eng:
                n_eng += 1
                letters = sum(c.isalpha() for c in (g.english or g.text))
                blob = letters >= BLOB_ENGLISH_LETTERS
            else:
                line_mora += nm
                n_mora += nm
                blob = nm >= BLOB_MORA or (nm >= BLOB_LONG_MORA and dur >= BLOB_LONG_MS)
                if dur > 0 and nm:
                    n_timed += 1
                    if nm / (dur / 1000.0) > FAST_MORA_PER_S:
                        n_fast += 1
                max_mora = max(max_mora, nm)
            if not g.ok:
                n_fail += 1
            n_blob += blob
        span = (syls[-1].end_ms - line.start_ms) / 1000.0
        sung += max(span, 0.0)
        if line_mora >= 3 and span > 0:
            r = line_mora / span
            line_rates.append(r)
            n_rate_lines += 1
            n_rate_fast += r > LINE_FAST_MORA_PER_S
        if len(durs) >= CONST_MIN_SYL:
            n_const_eligible += 1
            if min(durs) > 0 and max(durs) - min(durs) <= CONST_TOL_MS:
                n_const_lines += 1

    n_lines = len(lines)
    n_overlap = 0
    prev_end: dict[str, int] = {}
    for st, en, style in sorted(spans):
        if style in prev_end and st < prev_end[style] - OVERLAP_MS:
            n_overlap += 1
        prev_end[style] = max(prev_end.get(style, en), en)
    diffs = np.asarray(parsed.k_sum_diffs_ms or [0], dtype=float)
    first = min(ln.start_ms for ln in lines)
    last = max(ln.syllables[-1].end_ms for ln in lines)
    iss: Counter[str] = parsed.issues
    sig.update(
        n_syl=n_syl, n_gap=n_gap, n_mora=n_mora, n_english_syl=n_eng,
        first_start_s=first / 1000.0, last_end_s=last / 1000.0, sung_s=sung,
        blob_frac=_frac(n_blob, n_syl), max_syl_mora=max_mora,
        mean_mora_per_syl=_frac(n_mora, max(n_syl - n_eng, 0)),
        zero_dur_frac=_frac(iss["zero_duration_syllable"], n_syl),
        neg_dur_frac=_frac(iss["negative_duration"], n_syl),
        overlap_line_frac=_frac(n_overlap, n_lines),
        ksum_over_frac=float(np.mean(diffs > KSUM_OVER_MS)),
        ksum_under_frac=float(np.mean(diffs < KSUM_UNDER_MS)),
        ksum_median_abs_ms=float(np.median(np.abs(diffs))),
        fail_frac=_frac(n_fail, n_syl), english_frac=_frac(n_eng, n_syl),
        fast_frac=_frac(n_fast, n_timed),
        line_rate_fast_frac=_frac(n_rate_fast, n_rate_lines),
        median_rate=float(np.median(line_rates)) if line_rates else float("nan"),
        const_line_frac=_frac(n_const_lines, n_const_eligible),
    )
    if duration_s and duration_s > 0:
        sig["coverage"] = sung / duration_s
        sig["beyond_media_s"] = max(0.0, last / 1000.0 - duration_s)
    return sig


def analyse_file(path: str | Path, duration_s: float | None = None) -> dict[str, Any]:
    """parse_ass + compute_signals; a missing/unparseable file yields ``parse_error`` set."""
    try:
        parsed = parse_ass(path)
    except FileNotFoundError:
        sig = empty_signals()
        sig["parse_error"] = "missing_ass"
        return sig
    except Exception as e:  # noqa: BLE001 - one bad file must not kill a 25k run
        sig = empty_signals()
        sig["parse_error"] = f"{type(e).__name__}: {e}"[:200]
        return sig
    return compute_signals(parsed, duration_s)


# ---------------------------------------------------------------------------- stage 2: score


def _ramp(x: float, lo: float, hi: float) -> float:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _soft_value(sig: dict[str, Any], name: str) -> float:
    if name == "median_rate_low":
        return sig["median_rate"]
    if name == "coverage_low":
        return sig["coverage"]
    if name == "used_fallback":
        return float(sig["used_fallback"])
    return sig[name]


def hard_failures(sig: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if sig.get("off_vocal"):
        out.append("off_vocal")
    if sig.get("parse_error"):
        out.append("parse_error")
    if sig.get("no_lines") and not sig.get("parse_error"):
        out.append("no_karaoke_lines")
    elif not sig.get("no_lines"):
        if sig["n_syl"] < MIN_SYLLABLES:
            out.append("too_few_syllables")
        if sig["beyond_media_s"] > HARD_BEYOND_MEDIA_S:
            out.append("lyrics_beyond_media")
        if not math.isnan(sig["fail_frac"]) and sig["fail_frac"] > HARD_FAIL_FRAC:
            out.append("mora_conversion_failed")
    return out


def score_signals(sig: dict[str, Any], ramps: dict[str, tuple[float, float, float]] | None = None,
                  usable_score: float = USABLE_SCORE) -> tuple[float, bool, str]:
    """``(score in [0,1], usable, reason)`` from raw signals (see module docstring)."""
    ramps = ramps or RAMPS
    hard = hard_failures(sig)
    if sig.get("no_lines"):
        return 0.0, False, ",".join(hard)
    score = 1.0
    pens: list[tuple[float, str]] = []
    for name, (lo, hi, w) in ramps.items():
        v = _soft_value(sig, name)
        p = _ramp(v, lo, hi)
        if p > 0:
            score *= 1.0 - w * p
            pens.append((w * p, f"{name}={v:.2f}"))
    pens.sort(reverse=True)
    reasons = hard + [t for c, t in pens if c >= 0.1][:3]
    usable = not hard and score >= usable_score
    return float(score), usable, ",".join(reasons) if reasons else "ok"


def off_vocal_kids(catalogue: list[dict[str, Any]]) -> set[str]:
    """Kids of catalogue rows tagged as off-vocal versions."""
    return {r["kid"] for r in catalogue if OFF_VOCAL_TAG in (r.get("versions") or [])}


def quality_row(kid: str, sig: dict[str, Any]) -> dict[str, Any]:
    score, usable, reason = score_signals(sig)
    return {"kid": kid, **sig, "score": score, "usable": usable, "reason": reason}


# ---------------------------------------------------------------------------- catalogue run


def _work(args: tuple[str, str, float]) -> dict[str, Any]:
    kid, path, duration = args
    return {"kid": kid, **analyse_file(path, duration)}


def compute_catalogue(
    rows: list[dict[str, Any]], base_dir: Path = KMBASE_DIR, workers: int = 8, progress: bool = True
) -> list[dict[str, Any]]:
    """Raw signals for catalogue rows (dicts with kid, lyrics_filename, duration_s)."""
    jobs = [
        (r["kid"], str(Path(base_dir) / "lyrics" / r["lyrics_filename"]) if r.get("lyrics_filename") else "",
         float(r.get("duration_s") or 0))
        for r in rows
    ]
    t0 = time.time()
    out: list[dict[str, Any]] = []
    if workers <= 1:
        it = map(_work, jobs)
        pool = None
    else:
        pool = Pool(workers)
        it = pool.imap(_work, jobs, chunksize=64)
    try:
        for i, r in enumerate(it, 1):
            out.append(r)
            if progress and i % 2500 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def write_quality(rows: list[dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def read_quality(path: Path = MANIFEST_DIR / "quality.parquet") -> dict[str, dict[str, Any]]:
    import pyarrow.parquet as pq

    return {r["kid"]: r for r in pq.read_table(path).to_pylist()}


def distribution_report(rows: list[dict[str, Any]]) -> str:
    """Percentile table of every soft signal + score summary (used for calibration)."""
    out: list[str] = []
    n = len(rows)
    out.append(f"karas: {n}   usable: {sum(r['usable'] for r in rows)} ({100 * sum(r['usable'] for r in rows) / max(n, 1):.1f}%)")
    sc = np.array([r["score"] for r in rows])
    out.append("score percentiles 5/25/50/75/95: " + " / ".join(f"{np.percentile(sc, p):.2f}" for p in (5, 25, 50, 75, 95)))
    out.append("score histogram (0.1 bins): " + " ".join(str(int(c)) for c in np.histogram(sc, bins=np.linspace(0, 1, 11))[0]))
    out.append(f"{'signal':22s}{'p50':>8s}{'p75':>8s}{'p90':>8s}{'p95':>8s}{'p99':>8s}{'max':>9s}")
    names = ["blob_frac", "zero_dur_frac", "neg_dur_frac", "overlap_line_frac", "ksum_over_frac",
             "ksum_under_frac", "ksum_median_abs_ms", "fail_frac", "english_frac", "fast_frac",
             "line_rate_fast_frac", "median_rate", "const_line_frac", "coverage", "beyond_media_s",
             "mean_mora_per_syl", "max_syl_mora"]
    for nm in names:
        a = np.array([r[nm] for r in rows if r[nm] is not None and not np.isnan(r[nm])], dtype=float)
        if not a.size:
            continue
        q = np.percentile(a, [50, 75, 90, 95, 99])
        out.append(f"{nm:22s}" + "".join(f"{v:8.3f}" for v in q) + f"{a.max():9.2f}")
    reasons = Counter()
    for r in rows:
        if not r["usable"]:
            reasons[r["reason"].split(",")[0].split("=")[0]] += 1
    out.append("first reason among unusable: " + ", ".join(f"{k}:{v}" for k, v in reasons.most_common(12)))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=KMBASE_DIR)
    ap.add_argument("--catalogue", type=Path, default=MANIFEST_DIR / "catalogue.parquet")
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "quality.parquet")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=0, help="only a random sample of N karas (does not overwrite --out)")
    ap.add_argument("--rescore", action="store_true", help="re-apply thresholds to the signals stored in --out")
    args = ap.parse_args(argv)

    cat = pq.read_table(args.catalogue).to_pylist()
    off = off_vocal_kids(cat)
    if args.rescore:
        stored = pq.read_table(args.out).to_pylist()
        rows = []
        for r in stored:
            sig = {k: v for k, v in r.items() if k not in ("kid", "score", "usable", "reason")}
            rows.append(quality_row(r["kid"], {**sig, "off_vocal": r["kid"] in off}))
    else:
        if args.sample:
            import random

            cat = random.Random(0).sample(cat, min(args.sample, len(cat)))
        raw = compute_catalogue(cat, args.base, args.workers)
        rows = [quality_row(r["kid"], {**{k: v for k, v in r.items() if k != "kid"}, "off_vocal": r["kid"] in off})
                for r in raw]
    print(distribution_report(rows))
    if not args.sample:
        write_quality(rows, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
