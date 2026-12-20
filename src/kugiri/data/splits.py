"""Group-aware song splits (proposal §4.7): ``km-test`` / ``km-val`` / ``train``, frozen once.

    uv run python -m kugiri.data.splits                       # full catalogue + pilot
    uv run python -m kugiri.data.splits --seed 0 --n-test 300 --n-val 200

Reads ``manifest/catalogue.parquet`` + ``quality.parquet`` (+ ``pairs.parquet`` if present),
writes ``manifest/splits.parquet`` (kid, split, group, group_size, usable) and
``manifest/pilot_splits.parquet`` (same columns, only the pilot kids).

Grouping (union-find; a *group* is never split across train/val/test)
---------------------------------------------------------------------
Strong links, applied without any size limit:

1. ``parents``: a kara and its parent (KM's own "this is a version of that") are one group, so
   two children of the same parent are too (the parent may be outside the JA catalogue).
2. same normalised song title **and** a shared singer tag (:func:`song_key`). Title keys shared by
   more than ``MAX_KEY_MEMBERS`` karas are ignored (generic titles such as "Opening").

Weak link, applied afterwards and *size-capped*:

3. a shared ``series`` tag (franchise: all songs of an anime / game, same voice cast and style).
   Series are applied smallest first and a merge is skipped when the merged group would exceed
   ``MAX_GROUP`` karas. Without the cap the series links chain through cover/parent links into
   one 4,059-kara component (Project SEKAI / Love Live covers of vocaloid songs link whole
   franchises together); with it the largest group stays at ``MAX_GROUP``. Franchises bigger than
   the cap end up in several groups, which is a tolerable leak (same franchise, different songs).

Selection
---------
* ``km-test`` / ``km-val`` are drawn (seeded shuffle) only from groups where *every* member is
  ``usable`` (quality.parquet) and that have at most ``MAX_EVAL_GROUP`` karas, so big franchises
  never dominate the evaluation sets. A group is taken whole; the target counts karas.
* If ``pairs.parquet`` exists, ``PAIR_FRAC`` of each target is first filled with groups that contain
  a usable different-author pair (:mod:`kugiri.data.pairs`), so that the human-vs-human T2 ceiling
  can be measured on songs the model never trains on.
* Everything else (including unusable karas) is ``train``; filter on ``usable`` when training.
* Pilot: the 200 pilot kids, same groups (computed on the full catalogue), ~150/25/25, groups intact.
"""

from __future__ import annotations

import argparse
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from kugiri.config import MANIFEST_DIR

MAX_GROUP = 300
MAX_EVAL_GROUP = 25
MAX_KEY_MEMBERS = 30
PAIR_FRAC = 0.25

_VERS_RE = re.compile(r"\s~\s[^~]*\bVers\.?\s*$")
_NORM_RE = re.compile(r"[\W_]+")


def normalise(s: str) -> str:
    """Case/accent/punctuation-insensitive form: ``Kyôshoku Sôkô!`` -> ``kyoshokusoko``."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return _NORM_RE.sub("", s.casefold())


def parse_songname(songname: str) -> dict[str, str]:
    """Split a KM songname ``LANGS - Series - TYPE - Title ~ Version Vers`` into parts.

    Returns ``{"title", "head", "version_text"}``: the title with the version suffix removed, the
    ``Series - TYPE`` part (may be empty) and the suffix text (``Full Off Vocal Vers`` ...).
    """
    m = _VERS_RE.search(songname)
    version_text = ""
    if m:
        version_text = songname[m.start():].strip(" ~").strip()
        songname = songname[: m.start()]
    parts = songname.split(" - ", 3)
    if len(parts) == 4:
        return {"title": parts[3], "head": f"{parts[1]} - {parts[2]}", "version_text": version_text}
    return {"title": parts[-1], "head": "", "version_text": version_text}


def song_key(songname: str) -> str:
    """Normalised title (no series/type/version): the thing two timings of one song share."""
    return normalise(parse_songname(songname)["title"])


# ---------------------------------------------------------------------------- grouping


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}
        self.size: dict[str, int] = {}  # catalogue members per root

    def add(self, x: str, weight: int = 0) -> None:
        if x not in self.p:
            self.p[x] = x
            self.size[x] = weight

    def find(self, x: str) -> str:
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: str, b: str, cap: int | None = None) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if cap is not None and self.size[ra] + self.size[rb] > cap:
            return False
        if self.size[ra] < self.size[rb] or (self.size[ra] == self.size[rb] and rb < ra):
            ra, rb = rb, ra
        self.p[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def build_groups(rows: Iterable[dict[str, Any]], max_group: int = MAX_GROUP,
                 max_key_members: int = MAX_KEY_MEMBERS) -> dict[str, str]:
    """kid -> group id (the smallest kid of the group). See the module docstring for the rules."""
    rows = sorted(rows, key=lambda r: r["kid"])
    uf = _UF()
    for r in rows:
        uf.add(r["kid"], 1)
    # 1. parents
    for r in rows:
        for pa in r.get("parents") or []:
            uf.add(pa, 0)
            uf.union(r["kid"], pa)
    # 2. same normalised title + shared singer
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in rows:
        tk = song_key(r.get("songname") or "")
        if len(tk) < 3:
            continue
        for s in r.get("singers") or []:
            by_key[(tk, s)].append(r["kid"])
    for members in by_key.values():
        if 1 < len(members) <= max_key_members:
            for k in members[1:]:
                uf.union(members[0], k)
    # 3. series, smallest first, size-capped
    by_series: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        for s in r.get("series") or []:
            by_series[s].append(r["kid"])
    for s in sorted(by_series, key=lambda s: (len(by_series[s]), s)):
        roots = sorted({uf.find(k) for k in by_series[s]}, key=lambda x: (uf.size[x], x))
        if len(roots) < 2:
            continue
        acc = roots[0]
        for r in roots[1:]:
            if uf.union(acc, r, cap=max_group):
                acc = uf.find(acc)
            else:
                acc = r
    members: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        members[uf.find(r["kid"])].append(r["kid"])
    return {k: min(ks) for ks in members.values() for k in ks}


def group_stats(groups: dict[str, str]) -> dict[str, Any]:
    sizes = Counter(groups.values())
    vals = sorted(sizes.values(), reverse=True)
    hist = Counter()
    for v in vals:
        hist["1" if v == 1 else "2" if v == 2 else "3-5" if v <= 5 else "6-10" if v <= 10
             else "11-25" if v <= 25 else "26-100" if v <= 100 else ">100"] += 1
    return {"n_karas": len(groups), "n_groups": len(vals), "singletons": hist["1"],
            "largest": vals[:10], "hist": {k: hist[k] for k in ("1", "2", "3-5", "6-10", "11-25", "26-100", ">100")}}


# ---------------------------------------------------------------------------- assignment


def _draw(order: list[str], members: dict[str, list[str]], eligible: set[str], target: int,
          taken: set[str], weight: dict[str, int] | None = None) -> list[str]:
    """Take groups from ``order`` (already shuffled) until ``target`` karas; never overshoot."""
    chosen: list[str] = []
    n = 0
    for g in order:
        if n >= target:
            break
        if g not in eligible or g in taken:
            continue
        w = len(members[g]) if weight is None else weight[g]
        if n + w > target:
            continue
        chosen.append(g)
        taken.add(g)
        n += w
    return chosen


def assign_splits(
    rows: list[dict[str, Any]],
    usable: dict[str, bool],
    n_test: int = 300,
    n_val: int = 200,
    seed: int = 0,
    groups: dict[str, str] | None = None,
    priority_kids: set[str] | None = None,
    max_eval_group: int = MAX_EVAL_GROUP,
    pair_frac: float = PAIR_FRAC,
    only_kids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return ``[{kid, split, group, group_size, usable}]`` for ``rows`` (or ``only_kids``).

    ``priority_kids``: karas whose group should be preferred for test/val (``pair_frac`` of each
    target is drawn from such groups first). With ``only_kids`` the grouping still comes from all
    of ``rows`` but only groups intersecting ``only_kids`` are split (pilot mode: the targets are
    then counts of pilot kids).
    """
    groups = groups or build_groups(rows)
    members: dict[str, list[str]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["kid"]):
        if only_kids is None or r["kid"] in only_kids:
            members[groups[r["kid"]]].append(r["kid"])
    eligible = {g for g, ks in members.items()
                if len(ks) <= max_eval_group and all(usable.get(k, False) for k in ks)}
    prio_groups = {groups[k] for k in (priority_kids or set()) if k in groups} & eligible
    rng = random.Random(seed)
    order = sorted(members)
    rng.shuffle(order)
    taken: set[str] = set()
    split_of: dict[str, str] = {}
    for name, target in (("test", n_test), ("val", n_val)):
        first = _draw(order, members, prio_groups, int(round(target * pair_frac)), taken)
        got = sum(len(members[g]) for g in first)
        rest = _draw(order, members, eligible, target - got, taken)
        for g in first + rest:
            for k in members[g]:
                split_of[k] = name
    out = []
    for g, ks in members.items():
        for k in ks:
            out.append({"kid": k, "split": split_of.get(k, "train"), "group": g,
                        "group_size": len(members[g]), "usable": bool(usable.get(k, False))})
    out.sort(key=lambda d: d["kid"])
    return out


def read_pair_priority(path: Path) -> set[str]:
    """Kids that appear in a usable different-author pair (empty set if no pairs file)."""
    if not path.exists():
        return set()
    import pyarrow.parquet as pq

    out: set[str] = set()
    for r in pq.read_table(path).to_pylist():
        if r["usable"] and not r["same_author"]:
            out.add(r["kid_a"])
            out.add(r["kid_b"])
    return out


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def format_group_report(stats: dict[str, Any], groups: dict[str, str], rows: list[dict[str, Any]]) -> str:
    sizes = Counter(groups.values())
    by_kid = {r["kid"]: r for r in rows}
    out = [f"groups: {stats['n_groups']} for {stats['n_karas']} karas ({stats['singletons']} singletons)",
           "size histogram: " + ", ".join(f"{k}: {v}" for k, v in stats["hist"].items()),
           f"largest groups: {stats['largest']}", "largest groups (sample song):"]
    for g, n in sizes.most_common(5):
        out.append(f"  {n:5d}  {by_kid[g]['songname'][:90]}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalogue", type=Path, default=MANIFEST_DIR / "catalogue.parquet")
    ap.add_argument("--quality", type=Path, default=MANIFEST_DIR / "quality.parquet")
    ap.add_argument("--pairs", type=Path, default=MANIFEST_DIR / "pairs.parquet")
    ap.add_argument("--pilot-kids", type=Path, default=MANIFEST_DIR / "pilot_kids.txt")
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "splits.parquet")
    ap.add_argument("--pilot-out", type=Path, default=MANIFEST_DIR / "pilot_splits.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--max-group", type=int, default=MAX_GROUP)
    ap.add_argument("--max-eval-group", type=int, default=MAX_EVAL_GROUP)
    ap.add_argument("--pair-frac", type=float, default=PAIR_FRAC, help="0 = ignore pairs.parquet")
    args = ap.parse_args(argv)

    rows = pq.read_table(args.catalogue).to_pylist()
    usable = {r["kid"]: bool(r["usable"]) for r in pq.read_table(args.quality, columns=["kid", "usable"]).to_pylist()}
    groups = build_groups(rows, max_group=args.max_group)
    prio = read_pair_priority(args.pairs) if args.pair_frac > 0 else set()
    print(format_group_report(group_stats(groups), groups, rows))
    print(f"pair-priority kids: {len(prio)}")

    full = assign_splits(rows, usable, args.n_test, args.n_val, args.seed, groups, prio,
                         args.max_eval_group, args.pair_frac)
    write_rows(full, args.out)
    c = Counter(r["split"] for r in full)
    print(f"splits: {dict(c)}  -> {args.out}")
    print("  usable per split:", {s: sum(r["usable"] for r in full if r["split"] == s) for s in c})

    pilot = {ln.strip() for ln in args.pilot_kids.read_text().splitlines() if ln.strip()}
    pil = assign_splits(rows, usable, 25, 25, args.seed, groups, None, args.max_eval_group, 0.0, only_kids=pilot)
    write_rows(pil, args.pilot_out)
    pc = Counter(r["split"] for r in pil)
    print(f"pilot splits: {dict(pc)}  ({len(pilot)} pilot kids)  -> {args.pilot_out}")
    pg = Counter(r["group_size"] for r in pil)
    print(f"  pilot group sizes (within pilot): {dict(sorted(pg.items()))}")


if __name__ == "__main__":
    main()
