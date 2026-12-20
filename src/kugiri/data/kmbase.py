"""Read the Karaoke Mugen base (kara.json + tag.json) into KaraMeta records and a Parquet catalogue.

    uv run python -m kugiri.data.kmbase --out data/manifest/catalogue.parquet
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from kugiri.config import KMBASE_DIR, LANG_JPN, MANIFEST_DIR
from kugiri.types import KaraMeta


def load_kara(path: str | Path) -> KaraMeta:
    """Parse one `*.kara.json`. Raises ValueError if it has no media entry."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    data = doc["data"]
    medias = doc.get("medias") or []
    if not medias:
        raise ValueError(f"{path}: no medias")
    media = next((m for m in medias if m.get("default")), medias[0])
    lyrics = media.get("lyrics") or []
    lyric = next((ly for ly in lyrics if ly.get("default")), lyrics[0] if lyrics else None)
    tags = data.get("tags", {})
    return KaraMeta(
        kid=data["kid"],
        songname=data.get("songname", ""),
        media_filename=media["filename"],
        media_filesize=int(media.get("filesize", 0)),
        duration_s=float(media.get("duration", 0)),
        lyrics_filename=lyric["filename"] if lyric else None,
        langs=list(tags.get("langs", [])),
        series=list(tags.get("series", [])),
        singers=list(tags.get("singers", [])),
        authors=list(tags.get("authors", [])),
        songtypes=list(tags.get("songtypes", [])),
        versions=list(tags.get("versions", [])),
        parents=list(data.get("parents", [])),
        year=data.get("year"),
        modified_at=data.get("modified_at"),
    )


def _kara_paths(base_dir: Path) -> list[Path]:
    return sorted((Path(base_dir) / "karaokes").glob("*.kara.json"))


def iter_karas(base_dir: Path = KMBASE_DIR, lang: str | None = LANG_JPN) -> Iterator[KaraMeta]:
    """Yield every kara (optionally only those carrying language tag id `lang`), sorted by file name."""
    for path in _kara_paths(base_dir):
        meta = load_kara(path)
        if lang is None or lang in meta.langs:
            yield meta


def load_tags(base_dir: Path = KMBASE_DIR, tids: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """Map full tid -> {"name", "types", "i18n"}.

    Tag files are named `<name>.<first 8 hex of tid>.tag.json`; pass `tids` to read only those.
    """
    wanted = {t[:8] for t in tids} if tids is not None else None
    out: dict[str, dict[str, Any]] = {}
    for path in (Path(base_dir) / "tags").glob("*.tag.json"):
        short = path.name[: -len(".tag.json")].rsplit(".", 1)[-1]
        if wanted is not None and short not in wanted:
            continue
        with open(path, encoding="utf-8") as f:
            tag = json.load(f)["tag"]
        out[tag["tid"]] = {"name": tag.get("name", ""), "types": tag.get("types", []), "i18n": tag.get("i18n", {})}
    return out


def tag_label(tags: dict[str, dict[str, Any]], tid: str) -> str:
    """Human-readable tag name: English i18n if present, else the tag's own name, else the tid."""
    t = tags.get(tid)
    if t is None:
        return tid
    return t["i18n"].get("eng") or t["name"] or tid


def build_catalogue(
    base_dir: Path = KMBASE_DIR, lang: str | None = LANG_JPN, workers: int = 16
) -> list[KaraMeta]:
    """Load all matching karas (threaded: the files are many and tiny)."""
    with ThreadPoolExecutor(workers) as pool:
        metas = pool.map(load_kara, _kara_paths(base_dir))
        return [m for m in metas if lang is None or lang in m.langs]


def ass_path(base_dir: Path, meta: KaraMeta) -> Path | None:
    return Path(base_dir) / "lyrics" / meta.lyrics_filename if meta.lyrics_filename else None


def write_catalogue(
    path: str | Path,
    catalogue: list[KaraMeta] | None = None,
    base_dir: Path = KMBASE_DIR,
    lang: str | None = LANG_JPN,
) -> list[KaraMeta]:
    """Write the catalogue to Parquet (KaraMeta columns + `ass_exists`). Returns the catalogue."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if catalogue is None:
        catalogue = build_catalogue(base_dir, lang)
    rows = []
    for m in catalogue:
        p = ass_path(base_dir, m)
        rows.append({**asdict(m), "ass_exists": bool(p and p.exists())})
    names = [f.name for f in fields(KaraMeta)] + ["ass_exists"]
    table = pa.Table.from_pylist(rows) if rows else pa.table({n: [] for n in names})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return catalogue


def summarize(catalogue: list[KaraMeta], base_dir: Path = KMBASE_DIR) -> str:
    """Text summary of the catalogue (counts, size, hours, version/author tops)."""
    n_missing = 0
    for m in catalogue:
        p = ass_path(base_dir, m)
        if p is None or not p.exists():
            n_missing += 1
    version_counts = Counter(t for m in catalogue for t in m.versions)
    author_counts = Counter(t for m in catalogue for t in m.authors)
    top_v = version_counts.most_common(20)
    top_a = author_counts.most_common(10)
    tags = load_tags(base_dir, [t for t, _ in top_v + top_a])

    out = [
        f"karas:                 {len(catalogue)}",
        f"total media size:      {sum(m.media_filesize for m in catalogue) / 1e9:.1f} GB",
        f"total duration:        {sum(m.duration_s for m in catalogue) / 3600:.1f} h",
        f"with parents:          {sum(bool(m.parents) for m in catalogue)}",
        f"with version tags:     {sum(bool(m.versions) for m in catalogue)}",
        f"missing .ass (or none): {n_missing}",
        "top 20 version tags:",
        *[f"  {c:6d}  {tag_label(tags, t)}" for t, c in top_v],
        "top 10 authors:",
        *[f"  {c:6d}  {tag_label(tags, t)}" for t, c in top_a],
    ]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=KMBASE_DIR)
    ap.add_argument("--out", type=Path, default=MANIFEST_DIR / "catalogue.parquet")
    ap.add_argument("--lang", default=LANG_JPN, help="language tag id; 'all' for no filter")
    args = ap.parse_args()
    lang = None if args.lang == "all" else args.lang
    catalogue = write_catalogue(args.out, base_dir=args.base, lang=lang)
    print(f"wrote {args.out}")
    print(summarize(catalogue, args.base))


if __name__ == "__main__":
    main()
