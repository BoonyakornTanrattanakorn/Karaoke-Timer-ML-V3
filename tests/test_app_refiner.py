"""Which Stage B model is used: explicit setting, downloaded copy, local data folder, or none."""

from pathlib import Path

import pytest

from kugiri.app import refiner as RF
from kugiri.app.manifest import FileSpec, RefinerSpec
from kugiri.app.store import Settings, load_settings, save_settings


def spec(url=True, local_dir="refine/pilot_v2") -> RefinerSpec:
    model = FileSpec("model.pt", "https://x.invalid/model.pt" if url else None, "ab" * 32 if url else None, 5 if url else None)
    cfg = FileSpec("infer_config.json", "https://x.invalid/c.json" if url else None, "cd" * 32 if url else None, 2 if url else None,
                   required=False)
    return RefinerSpec("t", (model, cfg), local_dir)


def put(p: Path, n: int = 5) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)
    return p


def test_nothing_available_says_so_plainly(tmp_path):
    c = RF.resolve_refiner(tmp_path / "home", spec(url=False), data_dir=tmp_path / "data")
    assert c.path is None and c.source == "none" and not c.available
    assert "not available yet" in c.note and "first stage only" in c.note


def test_local_data_folder_is_the_last_resort(tmp_path):
    local = put(tmp_path / "data" / "refine" / "pilot_v2" / "model.pt")
    c = RF.resolve_refiner(tmp_path / "home", spec(), data_dir=tmp_path / "data")
    assert (c.path, c.source) == (local, "local")


def test_downloaded_copy_beats_local(tmp_path):
    s = spec()
    home = tmp_path / "home"
    put(tmp_path / "data" / "refine" / "pilot_v2" / "model.pt")
    d = RF.refiner_dir(home, s)
    put(d / "model.pt", 5)
    put(d / "infer_config.json", 2)  # the optional files do not matter for the choice
    c = RF.resolve_refiner(home, s, data_dir=tmp_path / "data")
    assert (c.path, c.source) == (d / "model.pt", "downloaded")


def test_downloaded_copy_of_the_wrong_size_is_ignored(tmp_path):
    s = spec()
    put(RF.refiner_dir(tmp_path, s) / "model.pt", 3)
    assert RF.resolve_refiner(tmp_path, s, data_dir=tmp_path / "nodata").source == "none"


def test_explicit_setting_wins_over_everything(tmp_path):
    s = spec()
    mine = put(tmp_path / "mine.pt")
    put(RF.refiner_dir(tmp_path, s) / "model.pt")
    put(tmp_path / "data" / "refine" / "pilot_v2" / "model.pt")
    c = RF.resolve_refiner(tmp_path, s, str(mine), data_dir=tmp_path / "data")
    assert (c.path, c.source) == (mine, "setting")


def test_missing_explicit_file_falls_through_with_a_note(tmp_path):
    local = put(tmp_path / "data" / "refine" / "pilot_v2" / "model.pt")
    c = RF.resolve_refiner(tmp_path, spec(), str(tmp_path / "gone.pt"), data_dir=tmp_path / "data")
    assert c.path == local and "was not found" in c.note and "gone.pt" in c.note


def test_a_new_model_in_the_manifest_gets_its_own_folder(tmp_path):
    a = spec()
    b = RefinerSpec("t2", (FileSpec("model.pt", "https://x.invalid/m2.pt", "ef" * 32, 5),), "")
    assert RF.refiner_dir(tmp_path, a) != RF.refiner_dir(tmp_path, b)
    put(RF.refiner_dir(tmp_path, a) / "model.pt")
    put(RF.refiner_dir(tmp_path, a) / "infer_config.json", 2)
    assert RF.resolve_refiner(tmp_path, a, data_dir=tmp_path / "x").available
    assert not RF.resolve_refiner(tmp_path, b, data_dir=tmp_path / "x").available  # switching = new key, new download


def test_precedence_of_option_environment_and_settings(monkeypatch):
    monkeypatch.delenv(RF.ENV_REFINER, raising=False)
    assert RF.explicit_setting("from-settings") == "from-settings"
    monkeypatch.setenv(RF.ENV_REFINER, "from-env")
    assert RF.explicit_setting("from-settings") == "from-env"
    assert RF.explicit_setting("from-settings", "from-cli") == "from-cli"


def test_settings_file_round_trip_and_damage(tmp_path):
    save_settings(Settings("cpu", "C:/m.pt", "C:/songs"), tmp_path)
    assert load_settings(tmp_path) == Settings("cpu", "C:/m.pt", "C:/songs")
    (tmp_path / "settings.json").write_text("{not json", encoding="utf-8")
    assert load_settings(tmp_path) == Settings()
    (tmp_path / "settings.json").write_text('{"device": "tpu", "refiner_path": 5, "other": "x"}', encoding="utf-8")
    assert load_settings(tmp_path).device == "auto"
    assert load_settings(tmp_path / "nowhere") == Settings()


def test_app_home_can_be_overridden(monkeypatch, tmp_path):
    from kugiri.app import store

    monkeypatch.setenv("KUGIRI_APP_HOME", str(tmp_path / "h"))
    assert store.app_home() == tmp_path / "h"
    monkeypatch.delenv("KUGIRI_APP_HOME")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(store.sys, "platform", "win32")
    assert store.app_home() == tmp_path / "local" / "Kugiri"
