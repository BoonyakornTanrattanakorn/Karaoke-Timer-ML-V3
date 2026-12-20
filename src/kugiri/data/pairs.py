"""Human-vs-human pairs (proposal §4.8): karas that are two timings of the same performance.

    uv run python -m kugiri.data.pairs build              # -> manifest/pairs.parquet
    uv run python -m kugiri.data.pairs select             # -> manifest/pilot_pairs_to_fetch.txt + T2 ceiling

Order of the pipeline: ``quality`` -> ``pairs build`` -> ``splits`` -> ``pairs select``.

Candidates (:func:`candidate_pairs`)
    ``parent``        one kara is the other's ``parents`` entry
    ``sibling``       both list the same parent
    ``title_singer``  same normalised title and a shared singer tag (versions of a song, covers by
                      the same singer, duplicate timings)
    ``title_series``  same normalised title and same ``Series - TYPE`` head (duplicate timings)

Same recording? (:func:`classify_pair`)  Version tags split into *length* tags (``Full``, ``Short``;
    these may differ: Short is a cut of Full, the overlap is the same audio) and *recording* tags
    (``Off Vocal``, ``Cover``, ``Acoustic``, ``Alternative``, ``Dance``, ``Metal``; they must be equal on
    both sides). ``Cover``/``Acoustic``/``Alternative``/``Dance``/``Metal`` additionally need identical
    non-empty singer sets (two different people covering one song are different performances); other
    pairs only fail if both singer sets are non-empty and disjoint. Off-vocal pairs are "same
    recording" but have no vocals (``has_vocals=False``) so they never go into the audio T2 set.
    All of this is a *likely* same recording: the lyric match below is the evidence, not the tags.

Lyric match (:func:`match_pair`)
    Each kara is flattened to a mora-token sequence (English / failed syllables dropped); tokens
    inside a multi-mora syllable get interpolated times, but only the first token of a syllable
    group carries a real onset. 1) vote for the media offset ``t_B - t_A`` over *all* equal-token
    pairs (100 ms histogram, smoothed); 2) for each of the top peaks take the longest monotonic
    chain of equal tokens whose offset lies within +-1.5 s of the peak (longest increasing
    subsequence); keep the peak with the longest chain; 3) re-chain around the median of the real
    onset differences with +-1 s. ``offset_ms`` is that median (positive: B's media is later),
    ``offset_mad_ms`` the median absolute deviation of the onset differences around it (a first
    human-vs-human disagreement figure), ``drift_ms`` last-third minus first-third median (speed
    or cut mismatch), ``n_matched_lines`` lines of A with >= 60% of their tokens in the chain,
    ``match_frac`` chain length / min(len A, len B).

``copy_like``: usable and ``offset_mad_ms < COPY_MAD_MS`` (a shifted copy of the same timing, MAD of
a few ms or exactly 0: KM re-uses one timing for several media). ``independent``: usable, not
``copy_like``, both authors known and disjoint: the pairs a T2 human-vs-human estimate may use.

``usable`` = same recording (per tags) and both karas usable (quality) and ``n_matched_lines >=
MIN_MATCHED_LINES`` and ``match_frac >= MIN_MATCH_FRAC`` and ``offset_mad_ms <= MAX_MAD_MS`` and
``|drift_ms| <= MAX_DRIFT_MS``.  ``reason`` says what failed otherwise.

T2 ceiling (:func:`ceiling`): the matched real onsets of A are the reference, those of B minus
``offset_ms`` the hypothesis, scored with :func:`kugiri.eval.metrics.score_song`. Caveats: the median
offset removes any *systematic* timer bias (optimistic), matches farther than 1 s from the offset
are not counted (censoring, optimistic P95), only mora onsets known to both timers count.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.config import KMBASE_DIR, MANIFEST_DIR
from kugiri.data.ass import parse_ass
from kugiri.data.kmbase import load_tags
from kugiri.data.mora import line_to_mora
from kugiri.data.splits import normalise, parse_songname, song_key
from kugiri.eval.metrics import TimedUnit, score_song

MIN_MATCHED_LINES = 8
MIN_MATCH_FRAC = 0.5
MAX_MAD_MS = 150.0
MAX_DRIFT_MS = 250.0
MAX_KEY_MEMBERS = 30
COPY_MAD_MS = 10.0
WINDOW1_MS = 1500
WINDOW2_MS = 1000
LINE_MATCH_FRAC = 0.6

RECORDING_TAGS = {"off vocal", "cover", "acoustic", "alternative", "dance", "metal"}
PERFORMER_TAGS = {"cover", "acoustic", "alternative", "dance", "metal"}  # need identical singers
LENGTH_TAGS = {"full", "short"}


# ---------------------------------------------------------------------------- candidates


def candidate_pairs(rows: list[dict[str, Any]]) -> dict[tuple[str, str], set[str]]:
    """``{(kid_a, kid_b): {link kinds}}`` with ``kid_a < kid_b``; see the module docstring."""
    by_kid = {r["kid"]: r for r in rows}
    out: dict[tuple[str, str], set[str]] = defaultdict(set)

    def add(a: str, b: str, kind: str) -> None:
        if a != b and a in by_kid and b in by_kid:
            out[(min(a, b), max(a, b))].add(kind)

    children: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        for pa in r.get("parents") or []:
            add(r["kid"], pa, "parent")
            children[pa].append(r["kid"])
    for ks in children.values():
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                add(a, b, "sibling")
    by_ts: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_head: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        tk = song_key(r.get("songname") or "")
        if len(tk) < 3:
            continue
        for s in r.get("singers") or []:
            by_ts[(tk, s)].append(r["kid"])
        head = normalise(parse_songname(r["songname"])["head"])
        if head:
            by_head[(tk, head)].append(r["kid"])
    for kind, groups in (("title_singer", by_ts), ("title_series", by_head)):
        for ks in groups.values():
            if 1 < len(ks) <= MAX_KEY_MEMBERS:
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        add(a, b, kind)
    return dict(out)


def version_names(row: dict[str, Any], tag_names: dict[str, str]) -> set[str]:
    return {tag_names.get(v, v).casefold() for v in row.get("versions") or []}


def classify_pair(a: dict[str, Any], b: dict[str, Any], tag_names: dict[str, str]) -> dict[str, Any]:
    """Same-recording decision from version tags + singers, plus author relation."""
    va, vb = version_names(a, tag_names), version_names(b, tag_names)
    ra, rb = va & RECORDING_TAGS, vb & RECORDING_TAGS
    sa, sb = set(a.get("singers") or []), set(b.get("singers") or [])
    aa, ab = set(a.get("authors") or []), set(b.get("authors") or [])
    same, why = True, ""
    if ra != rb:
        same, why = False, f"recording_tag_mismatch:{'+'.join(sorted(ra)) or '-'}!={'+'.join(sorted(rb)) or '-'}"
    elif ra & PERFORMER_TAGS and (sa != sb or not sa):
        same, why = False, "cover_like_different_singers"
    elif sa and sb and not (sa & sb):
        same, why = False, "different_singers"
    fmt = lambda v: "+".join(sorted(v & (RECORDING_TAGS | LENGTH_TAGS))) or "tv"  # noqa: E731
    return {
        "same_recording": same,
        "has_vocals": "off vocal" not in (ra | rb),
        "same_author": bool(aa & ab),
        "author_known": bool(aa and ab),
        "version_a": fmt(va),
        "version_b": fmt(vb),
        "reason": why,
    }


# ---------------------------------------------------------------------------- tokens + matching


class KaraTokens:
    """Mora token sequence of one kara with times; see module docstring."""

    def __init__(self, tokens: list[str], times: np.ndarray, first: np.ndarray, line_id: np.ndarray,
                 n_lines: int):
        self.tokens, self.times, self.first, self.line_id, self.n_lines = tokens, times, first, line_id, n_lines


def kara_tokens(path: str | Path) -> KaraTokens | None:
    try:
        parsed = parse_ass(path)
    except Exception:  # noqa: BLE001
        return None
    toks: list[str] = []
    times: list[float] = []
    first: list[bool] = []
    lid: list[int] = []
    for line in parsed.lines:
        for g in line_to_mora(line):
            if g.english is not None or not g.ok or not g.mora:
                continue
            s = line.syllables[g.syllable_index]
            n = len(g.mora)
            for k, m in enumerate(g.mora):
                toks.append(m)
                times.append(s.start_ms + (s.end_ms - s.start_ms) * k / n)
                first.append(k == 0)
                lid.append(line.line_id)
    return KaraTokens(toks, np.asarray(times, float), np.asarray(first, bool), np.asarray(lid, int), len(parsed.lines))


def _by_token(tokens: list[str]) -> dict[str, np.ndarray]:
    d: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tokens):
        d[t].append(i)
    return {t: np.asarray(v, int) for t, v in d.items()}


def _offset_peaks(a: KaraTokens, b: KaraTokens, ia: dict, ib: dict, max_peaks: int = 3) -> list[float]:
    """Candidate offsets (ms) from a 100 ms histogram of t_B - t_A over all equal-token pairs."""
    chunks = []
    for t, ja in ia.items():
        jb = ib.get(t)
        if jb is None:
            continue
        chunks.append((b.times[jb][None, :] - a.times[ja][:, None]).ravel())
    if not chunks:
        return []
    d = np.concatenate(chunks)
    lo = np.floor(d.min() / 100.0)
    bins = np.floor(d / 100.0).astype(np.int64) - int(lo)
    h = np.bincount(bins).astype(float)
    sm = np.convolve(h, np.ones(7), mode="same")  # +-300 ms
    peaks: list[float] = []
    top = sm.max()
    sm = sm.copy()
    for _ in range(max_peaks):
        i = int(sm.argmax())
        if sm[i] < max(0.3 * top, 3):
            break
        peaks.append((i + lo) * 100.0 + 50.0)
        sm[max(0, i - 30): i + 31] = 0  # +-3 s
    return peaks


def _chain(a: KaraTokens, b: KaraTokens, ib: dict, offset: float, window: float) -> list[tuple[int, int]]:
    """Longest monotonic chain of equal tokens with |t_B - t_A - offset| <= window."""
    cands: list[tuple[int, int]] = []
    for i, t in enumerate(a.tokens):
        jb = ib.get(t)
        if jb is None:
            continue
        d = b.times[jb] - a.times[i] - offset
        for j in jb[np.abs(d) <= window][::-1]:  # descending j per i: strict chain uses each i once
            cands.append((i, int(j)))
    if not cands:
        return []
    tails: list[int] = []  # smallest j ending a chain of length k+1
    tail_idx: list[int] = []
    prev = [-1] * len(cands)
    for n, (_, j) in enumerate(cands):
        k = bisect.bisect_left(tails, j)
        if k == len(tails):
            tails.append(j)
            tail_idx.append(n)
        else:
            tails[k] = j
            tail_idx[k] = n
        prev[n] = tail_idx[k - 1] if k else -1
    out = []
    n = tail_idx[-1]
    while n != -1:
        out.append(cands[n])
        n = prev[n]
    return out[::-1]


def match_pair(a: KaraTokens, b: KaraTokens) -> dict[str, Any]:
    """Lyric match of two karas -> offset estimate and quality (see module docstring)."""
    res: dict[str, Any] = {
        "n_tokens_a": len(a.tokens), "n_tokens_b": len(b.tokens), "n_lines_a": a.n_lines, "n_lines_b": b.n_lines,
        "n_chain": 0, "n_units": 0, "n_matched_lines": 0, "match_frac": 0.0,
        "offset_ms": float("nan"), "offset_mad_ms": float("nan"), "drift_ms": float("nan"),
        "_chain": [],
    }
    if len(a.tokens) < 10 or len(b.tokens) < 10:
        return res
    ia, ib = _by_token(a.tokens), _by_token(b.tokens)
    best: list[tuple[int, int]] = []
    best_off = 0.0
    for c in _offset_peaks(a, b, ia, ib):
        ch = _chain(a, b, ib, c, WINDOW1_MS)
        if len(ch) > len(best):
            best, best_off = ch, c

    def real_diffs(ch):
        return np.array([b.times[j] - a.times[i] for i, j in ch if a.first[i] and b.first[j]], float)

    d = real_diffs(best)
    if d.size < 5:
        return res
    off = float(np.median(d))
    best = _chain(a, b, ib, off, WINDOW2_MS)
    d = real_diffs(best)
    if d.size < 5:
        return res
    off = float(np.median(d))
    mad = float(np.median(np.abs(d - off)))
    ch_t = np.array([a.times[i] for i, j in best if a.first[i] and b.first[j]])
    order = np.argsort(ch_t)
    third = max(d.size // 3, 1)
    dd = d[order]
    drift = float(np.median(dd[-third:]) - np.median(dd[:third]))
    hit = Counter(int(a.line_id[i]) for i, _ in best)
    tot = Counter(int(x) for x in a.line_id)
    n_lines = sum(1 for ln, n in tot.items() if hit[ln] / n >= LINE_MATCH_FRAC)
    res.update(n_chain=len(best), n_units=int(d.size), n_matched_lines=n_lines,
               match_frac=len(best) / min(len(a.tokens), len(b.tokens)),
               offset_ms=off, offset_mad_ms=mad, drift_ms=drift, _chain=best)
    return res


def pair_usable(cls: dict[str, Any], m: dict[str, Any], usable_a: bool, usable_b: bool) -> tuple[bool, str]:
    if not cls["same_recording"]:
        return False, cls["reason"]
    if not (usable_a and usable_b):
        return False, "label_quality"
    if m["n_matched_lines"] < MIN_MATCHED_LINES:
        return False, f"few_matched_lines={m['n_matched_lines']}"
    if m["match_frac"] < MIN_MATCH_FRAC:
        return False, f"low_match_frac={m['match_frac']:.2f}"
    if m["offset_mad_ms"] > MAX_MAD_MS:
        return False, f"offset_inconsistent_mad={m['offset_mad_ms']:.0f}"
    if abs(m["drift_ms"]) > MAX_DRIFT_MS:
        return False, f"offset_drift={m['drift_ms']:.0f}"
    return True, ""


def matched_units(a: KaraTokens, b: KaraTokens, chain: list[tuple[int, int]], offset_ms: float):
    """(ref, hyp) TimedUnit lists over the matched real onsets; hyp = B shifted back by the offset."""
    ref, hyp = [], []
    for i, j in chain:
        if a.first[i] and b.first[j]:
            ta, tb = int(round(a.times[i])), int(round(b.times[j] - offset_ms))
            ref.append(TimedUnit(ta, ta, int(a.line_id[i])))
            hyp.append(TimedUnit(tb, tb, int(a.line_id[i])))
    return ref, hyp


# ---------------------------------------------------------------------------- build


def _ass(base: Path, row: dict[str, Any]) -> Path | None:
    return Path(base) / "lyrics" / row["lyrics_filename"] if row.get("lyrics_filename") else None


def _component_job(args: tuple) -> list[dict[str, Any]]:
    base, rows_by_kid, pairs, tag_names, usable = args
    cache: dict[str, KaraTokens | None] = {}

    def tok(k: str) -> KaraTokens | None:
        if k not in cache:
            p = _ass(base, rows_by_kid[k])
            cache[k] = kara_tokens(p) if p else None
        return cache[k]

    out = []
    for (ka, kb), kinds in pairs:
        ra, rb = rows_by_kid[ka], rows_by_kid[kb]
        cls = classify_pair(ra, rb, tag_names)
        row: dict[str, Any] = {
            "kid_a": ka, "kid_b": kb, "relation": "+".join(sorted(kinds)), **{k: cls[k] for k in (
                "same_recording", "has_vocals", "same_author", "author_known", "version_a", "version_b")},
            "duration_a": float(ra.get("duration_s") or 0), "duration_b": float(rb.get("duration_s") or 0),
        }
        m: dict[str, Any] | None = None
        if cls["same_recording"] and usable.get(ka) and usable.get(kb):
            ta, tb = tok(ka), tok(kb)
            if ta is not None and tb is not None:
                m = match_pair(ta, tb)
        if m is None:
            m = match_pair(KaraTokens([], np.zeros(0), np.zeros(0, bool), np.zeros(0, int), 0),
                           KaraTokens([], np.zeros(0), np.zeros(0, bool), np.zeros(0, int), 0))
        ok, why = pair_usable(cls, m, bool(usable.get(ka)), bool(usable.get(kb)))
        row.update({k: v for k, v in m.items() if not k.startswith("_")})
        row["usable"] = ok
        row["reason"] = why
        # (near) identical timing = one timing derived from / copied from the other: not independent
        row["copy_like"] = bool(ok and m["offset_mad_ms"] < COPY_MAD_MS)
        row["independent"] = bool(ok and not row["copy_like"] and cls["author_known"] and not cls["same_author"])
        out.append(row)
    return out


def _components(pairs: dict[tuple[str, str], set[str]]) -> list[list[tuple[tuple[str, str], set[str]]]]:
    p: dict[str, str] = {}

    def find(x: str) -> str:
        while p.setdefault(x, x) != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for a, b in pairs:
        p[find(a)] = find(b)
    comps: dict[str, list] = defaultdict(list)
    for (a, b), kinds in sorted(pairs.items()):
        comps[find(a)].append(((a, b), kinds))
    return list(comps.values())


def build_pairs(rows: list[dict[str, Any]], usable: dict[str, bool], tag_names: dict[str, str],
                base: Path = KMBASE_DIR, workers: int = 8, only_kids: set[str] | None = None) -> list[dict[str, Any]]:
    by_kid = {r["kid"]: r for r in rows}
    cands = candidate_pairs(rows)
    if only_kids is not None:
        cands = {k: v for k, v in cands.items() if k[0] in only_kids or k[1] in only_kids}
    comps = _components(cands)
    jobs = [(base, {k: by_kid[k] for pr, _ in c for k in pr}, c, tag_names, usable) for c in comps]
    out: list[dict[str, Any]] = []
    t0 = time.time()
    if workers <= 1:
        it = map(_component_job, jobs)
        pool = None
    else:
        pool = Pool(workers)
        it = pool.imap_unordered(_component_job, jobs, chunksize=4)
    try:
        for i, res in enumerate(it, 1):
            out.extend(res)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} components ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    out.sort(key=lambda r: (r["kid_a"], r["kid_b"]))
    return out


# ---------------------------------------------------------------------------- T2 ceiling


def _ceiling_job(args: tuple) -> dict[str, Any] | None:
    base, ra, rb, offset = args
    pa, pb = _ass(base, ra), _ass(base, rb)
    if pa is None or pb is None:
        return None
    a, b = kara_tokens(pa), kara_tokens(pb)
    if a is None or b is None:
        return None
    m = match_pair(a, b)
    if not m["_chain"]:
        return None
    ref, hyp = matched_units(a, b, m["_chain"], m["offset_ms"])
    sc = score_song(ref, hyp, song_id=f"{ra['kid'][:8]}~{rb['kid'][:8]}")
    if not sc.completed:
        return None
    return {"kid_a": ra["kid"], "kid_b": rb["kid"], "onset_err": sc.onset_err}


def ceiling(pair_rows: list[dict[str, Any]], by_kid: dict[str, dict[str, Any]], base: Path = KMBASE_DIR,
            workers: int = 8) -> dict[str, float]:
    """Label-vs-label onset disagreement over ``pair_rows`` (|err| in ms, pooled over matched onsets)."""
    jobs = [(base, by_kid[r["kid_a"]], by_kid[r["kid_b"]], r["offset_ms"]) for r in pair_rows]
    with Pool(workers) as pool:
        res = [r for r in pool.imap(_ceiling_job, jobs, chunksize=2) if r]
    return summarise_errors([r["onset_err"] for r in res])


def summarise_errors(errs: list[np.ndarray]) -> dict[str, float]:
    if not errs:
        return {"n_pairs": 0, "n_units": 0}
    e = np.concatenate(errs)
    ae = np.abs(e)
    per_pair_mae = np.array([np.abs(x).mean() for x in errs])
    return {
        "n_pairs": len(errs), "n_units": int(e.size), "mae_ms": float(ae.mean()),
        "median_abs_ms": float(np.median(ae)), "p95_ms": float(np.percentile(ae, 95)),
        "hit50": float((ae <= 50).mean()), "hit100": float((ae <= 100).mean()), "hit200": float((ae <= 200).mean()),
        "macro_mae_ms": float(per_pair_mae.mean()), "bias_ms": float(e.mean()),
        "gt500": int((ae > 500).sum()),
    }


def format_ceiling(name: str, c: dict[str, float]) -> str:
    if not c.get("n_units"):
        return f"{name}: no pairs"
    return (f"{name}: {c['n_pairs']} pairs, {c['n_units']} onsets | MAE {c['mae_ms']:.1f} ms (macro {c['macro_mae_ms']:.1f}), "
            f"median {c['median_abs_ms']:.0f}, P95 {c['p95_ms']:.0f} ms | hit@50 {100 * c['hit50']:.1f}%  "
            f"hit@100 {100 * c['hit100']:.1f}%  hit@200 {100 * c['hit200']:.1f}%")


# ---------------------------------------------------------------------------- selection


def extracted_kids(state_path: Path) -> set[str]:
    import sqlite3

    if not state_path.exists():
        return set()
    con = sqlite3.connect(state_path)
    try:
        return {r[0] for r in con.execute("select kid from files where status='extracted'")}
    finally:
        con.close()


def select_fetch_pairs(pairs: list[dict[str, Any]], by_kid: dict[str, dict[str, Any]],
                       split_of: dict[str, str] | None = None, group_of: dict[str, str] | None = None,
                       have_audio: set[str] | None = None, n: int = 40, min_lines: int = 15,
                       max_duration_s: float = 480.0) -> list[dict[str, Any]]:
    """Pick ~n usable different-author pairs with vocals: cheapest first, one pair per song group,
    km-test/km-val groups preferred (their audio is then never trained on), no kid used twice."""
    have_audio = have_audio or set()
    split_of = split_of or {}
    group_of = group_of or {}

    def cost(r: dict[str, Any]) -> int:
        return sum(by_kid[k]["media_filesize"] for k in (r["kid_a"], r["kid_b"]) if k not in have_audio)

    cands = [r for r in pairs
             if r["independent"] and r["has_vocals"]
             and r["n_matched_lines"] >= min_lines
             and max(by_kid[r["kid_a"]]["duration_s"], by_kid[r["kid_b"]]["duration_s"]) <= max_duration_s]
    rank = lambda r: (0 if split_of.get(r["kid_a"]) in ("test", "val") else 1, cost(r), r["kid_a"])  # noqa: E731
    cands.sort(key=rank)
    chosen: list[dict[str, Any]] = []
    used_kids: set[str] = set()
    used_groups: set[str] = set()
    for r in cands:
        g = group_of.get(r["kid_a"], r["kid_a"])
        if r["kid_a"] in used_kids or r["kid_b"] in used_kids or g in used_groups:
            continue
        chosen.append(r)
        used_kids.update((r["kid_a"], r["kid_b"]))
        used_groups.add(g)
        if len(chosen) >= n:
            break
    return chosen


# ---------------------------------------------------------------------------- CLI


def _load(args: argparse.Namespace):
    import pyarrow.parquet as pq

    rows = pq.read_table(args.catalogue).to_pylist()
    usable = {r["kid"]: bool(r["usable"]) for r in pq.read_table(args.quality, columns=["kid", "usable"]).to_pylist()}
    tids = sorted({v for r in rows for v in r["versions"]})
    tags = load_tags(args.base, tids)
    tag_names = {t: (v["i18n"].get("eng") or v["name"]) for t, v in tags.items()}
    return rows, usable, tag_names


def _write(rows: list[dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def summary(pairs: list[dict[str, Any]]) -> str:
    out = [f"candidate pairs: {len(pairs)}",
           f"  same_recording: {sum(r['same_recording'] for r in pairs)}",
           f"  usable: {sum(r['usable'] for r in pairs)}  (different author: "
           f"{sum(r['usable'] and r['author_known'] and not r['same_author'] for r in pairs)}, same author: "
           f"{sum(r['usable'] and r['same_author'] for r in pairs)}, unknown author: "
           f"{sum(r['usable'] and not r['author_known'] for r in pairs)})",
           f"  usable with vocals: {sum(r['usable'] and r['has_vocals'] for r in pairs)}",
           f"  copy_like (shifted copies): {sum(r['copy_like'] for r in pairs)}",
           f"  independent (not copy_like, different known authors): {sum(r['independent'] for r in pairs)}"
           f" (with vocals: {sum(r['independent'] and r['has_vocals'] for r in pairs)})"]
    ks = {k for r in pairs if r["usable"] for k in (r["kid_a"], r["kid_b"])}
    out.append(f"  karas in a usable pair: {len(ks)}")
    rel = Counter(r["relation"] for r in pairs if r["usable"])
    out.append("  usable by relation: " + ", ".join(f"{k}:{v}" for k, v in rel.most_common(8)))
    vv = Counter(f"{r['version_a']}|{r['version_b']}" for r in pairs if r["usable"])
    out.append("  usable by versions: " + ", ".join(f"{k}:{v}" for k, v in vv.most_common(8)))
    why = Counter(r["reason"].split("=")[0].split(":")[0] for r in pairs if not r["usable"])
    out.append("  why not usable: " + ", ".join(f"{k or '-'}:{v}" for k, v in why.most_common(10)))
    u = [r for r in pairs if r["usable"]]
    if u:
        mad = np.array([r["offset_mad_ms"] for r in u])
        out.append(f"  usable offset MAD ms p25/50/75/90: " + "/".join(f"{np.percentile(mad, p):.0f}" for p in (25, 50, 75, 90)))
    return "\n".join(out)


def cmd_build(args: argparse.Namespace) -> None:
    rows, usable, tag_names = _load(args)
    t0 = time.time()
    pairs = build_pairs(rows, usable, tag_names, args.base, args.workers)
    print(f"matched in {time.time() - t0:.0f}s")
    _write(pairs, args.out)
    print(summary(pairs))
    print(f"wrote {args.out}")


def cmd_select(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    rows, usable, _ = _load(args)
    by_kid = {r["kid"]: r for r in rows}
    pairs = pq.read_table(args.out).to_pylist()
    split_of: dict[str, str] = {}
    group_of: dict[str, str] = {}
    if args.splits.exists():
        for r in pq.read_table(args.splits).to_pylist():
            split_of[r["kid"]] = r["split"]
            group_of[r["kid"]] = r["group"]
    have = extracted_kids(MANIFEST_DIR / "fetch_state.sqlite")
    chosen = select_fetch_pairs(pairs, by_kid, split_of, group_of, have, n=args.n)
    lines = []
    for r in chosen:
        lines += [f"karaokes/{r['kid_a']}.kara.json", f"karaokes/{r['kid_b']}.kara.json"]
    args.fetch_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mb = sum(by_kid[k]["media_filesize"] for r in chosen for k in (r["kid_a"], r["kid_b"]) if k not in have) / 1e6
    n_ev = sum(split_of.get(r["kid_a"]) in ("test", "val") for r in chosen)
    print(f"selected {len(chosen)} pairs ({len(lines)} kids; {n_ev} in km-test/val groups; "
          f"{mb:.0f} MB of full media to fetch) -> {args.fetch_list}")

    du = [r for r in pairs if r["independent"]]
    su = [r for r in pairs if r["usable"] and r["same_author"] and not r["copy_like"]]
    res = {
        "selected": ceiling(chosen, by_kid, args.base, args.workers),
        "independent": ceiling(du, by_kid, args.base, args.workers),
        "independent_vocals": ceiling([r for r in du if r["has_vocals"]], by_kid, args.base, args.workers),
        "usable_same_author_noncopy": ceiling(su, by_kid, args.base, args.workers),
    }
    for name, c in res.items():
        print(format_ceiling(name, c))
    (args.out.parent / "t2_ceiling.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=["build", "select"], default="build")
    ap.add_argument("--base", type=Path, default=KMBASE_DIR)
    ap.add_argument("--catalogue", type=Path, default=MANIFEST_DIR / "catalogue.parquet")
    ap.add_argument("--quality", type=Path, default=MANIFEST_DIR / "quality.parquet")
    ap.add_argument("--splits", type=Path, default=MANIFEST_DIR / "splits.parquet")
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "pairs.parquet")
    ap.add_argument("--fetch-list", type=Path, default=MANIFEST_DIR / "pilot_pairs_to_fetch.txt")
    ap.add_argument("--n", type=int, default=40, help="pairs to select")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    (cmd_select if args.cmd == "select" else cmd_build)(args)


if __name__ == "__main__":
    main()
