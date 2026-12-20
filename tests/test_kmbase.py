from __future__ import annotations

import json
from pathlib import Path

import pytest

from kugiri.config import KMBASE_DIR, LANG_JPN
from kugiri.data.kmbase import build_catalogue, iter_karas, load_kara, load_tags, summarize, tag_label, write_catalogue

JA_TID = LANG_JPN
EN_TID = "11111111-aaaa-bbbb-cccc-000000000001"
VER_TID = "22222222-aaaa-bbbb-cccc-000000000002"


def _kara(kid: str, langs: list[str], **extra) -> dict:
    data = {
        "kid": kid,
        "songname": f"song {kid}",
        "tags": {"langs": langs, "authors": ["a1"], **extra.pop("tags", {})},
        "year": 2010,
        "modified_at": "2025-01-01T00:00:00.000Z",
        **extra,
    }
    return {
        "medias": [
            {"default": False, "filename": "other.mp4", "filesize": 1, "duration": 1, "lyrics": []},
            {
                "default": True,
                "filename": f"{kid}.mp4",
                "filesize": 1_000_000,
                "duration": 90,
                "lyrics": [
                    {"default": False, "filename": "alt.ass", "version": "Alt"},
                    {"default": True, "filename": f"{kid}.ass", "version": "Default"},
                ],
            },
        ],
        "data": data,
    }


@pytest.fixture()
def base(tmp_path: Path) -> Path:
    (tmp_path / "karaokes").mkdir()
    (tmp_path / "tags").mkdir()
    (tmp_path / "lyrics").mkdir()
    k1 = _kara("k1", [JA_TID], parents=["k2"], tags={"versions": [VER_TID]})
    k2 = _kara("k2", [JA_TID, EN_TID])
    k3 = _kara("k3", [EN_TID])
    for k in (k1, k2, k3):
        kid = k["data"]["kid"]
        (tmp_path / "karaokes" / f"{kid}.kara.json").write_text(json.dumps(k), encoding="utf-8")
    (tmp_path / "lyrics" / "k1.ass").write_text("[Events]\n", encoding="utf-8")  # k2 has no .ass
    tag = {"tag": {"tid": VER_TID, "name": "full", "types": [14], "i18n": {"eng": "Full", "jpn": "フル"}}}
    (tmp_path / "tags" / "full.22222222.tag.json").write_text(json.dumps(tag), encoding="utf-8")
    other = {"tag": {"tid": JA_TID, "name": "jpn", "types": [5], "i18n": {}}}
    (tmp_path / "tags" / "jpn.4dcf9614.tag.json").write_text(json.dumps(other), encoding="utf-8")
    return tmp_path


def test_load_kara_uses_default_media_and_lyrics(base: Path):
    m = load_kara(base / "karaokes" / "k1.kara.json")
    assert m.kid == "k1" and m.media_filename == "k1.mp4" and m.media_filesize == 1_000_000
    assert m.lyrics_filename == "k1.ass" and m.duration_s == 90.0
    assert m.langs == [JA_TID] and m.parents == ["k2"] and m.versions == [VER_TID]
    assert m.authors == ["a1"] and m.series == [] and m.year == 2010


def test_iter_karas_filters_by_language(base: Path):
    assert [m.kid for m in iter_karas(base)] == ["k1", "k2"]
    assert [m.kid for m in iter_karas(base, lang=None)] == ["k1", "k2", "k3"]
    assert [m.kid for m in build_catalogue(base)] == ["k1", "k2"]


def test_load_tags(base: Path):
    tags = load_tags(base)
    assert set(tags) == {VER_TID, JA_TID}
    assert tags[VER_TID] == {"name": "full", "types": [14], "i18n": {"eng": "Full", "jpn": "フル"}}
    assert set(load_tags(base, [VER_TID])) == {VER_TID}
    assert tag_label(tags, VER_TID) == "Full" and tag_label(tags, JA_TID) == "jpn"
    assert tag_label(tags, "unknown") == "unknown"


def test_write_catalogue_parquet_roundtrip(base: Path, tmp_path: Path):
    pq = pytest.importorskip("pyarrow.parquet")
    out = tmp_path / "out" / "cat.parquet"
    cat = write_catalogue(out, base_dir=base)
    table = pq.read_table(out).to_pylist()
    assert [r["kid"] for r in table] == ["k1", "k2"]
    assert table[0]["versions"] == [VER_TID] and table[0]["parents"] == ["k2"]
    assert [r["ass_exists"] for r in table] == [True, False]
    assert len(cat) == 2
    text = summarize(cat, base)
    assert "karas:                 2" in text and "missing .ass (or none): 1" in text and "Full" in text


@pytest.mark.skipif(not (KMBASE_DIR / "karaokes").exists(), reason="karaokebase not downloaded")
def test_real_kara():
    path = KMBASE_DIR / "karaokes" / "000740e9-e3d0-4ce9-b029-437b9ef500fd.kara.json"
    if not path.exists():
        pytest.skip("sample kara not present")
    m = load_kara(path)
    assert LANG_JPN in m.langs and m.lyrics_filename == "000740e9-e3d0-4ce9-b029-437b9ef500fd.ass"
