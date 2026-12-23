"""Settings file: new fields, old files, damaged values, and the title that is never remembered."""

import json
import sys
from dataclasses import fields

from uika.app import store


def test_round_trip_keeps_every_field(tmp_path):
    s = store.Settings("gpu", "m.pt", "D:/music", True, False, "on", "a", "b", "c", "me, myself", "e", "f", "g")
    store.save_settings(s, tmp_path)
    assert store.load_settings(tmp_path) == s
    data = json.loads(store.settings_path(tmp_path).read_text(encoding="utf-8"))
    assert "title" not in data and data["timing_by"] == "me, myself" and data["show_details"] is True


def test_an_old_settings_file_without_the_new_keys_loads(tmp_path):
    store.settings_path(tmp_path).write_text(json.dumps({"device": "cpu", "refiner_path": "x.pt", "last_dir": "E:/"}),
                                             encoding="utf-8")
    s = store.load_settings(tmp_path)
    assert (s.device, s.refiner_path, s.last_dir) == ("cpu", "x.pt", "E:/")
    assert s.show_details is False and s.timing_by == "" and s.original_script == ""  # nothing is made up


def test_unknown_and_bad_values_do_not_crash(tmp_path):
    p = store.settings_path(tmp_path)
    p.write_text(json.dumps({"device": "quantum", "show_details": "yes", "timing_by": 5, "synch_point": None,
                             "updated_by": ["x"], "future_key": 1, "last_dir": "ok"}), encoding="utf-8")
    s = store.load_settings(tmp_path)
    assert s.device == "auto" and s.show_details is False and s.timing_by == "" and s.updated_by == ""
    assert s.last_dir == "ok"
    for junk in ("[]", "null", "not json", '"str"', "{"):
        p.write_text(junk, encoding="utf-8")
        assert store.load_settings(tmp_path) == store.Settings()
    p.unlink()
    assert store.load_settings(tmp_path) == store.Settings()


def test_text_is_capped_and_the_defaults_are_empty():
    s = store.Settings(timing_by="x" * 5000).normalised()
    assert len(s.timing_by) == store.MAX_TEXT
    d = store.Settings()
    assert d.km_rules is True  # the one switch that starts on
    assert all(getattr(d, f.name) in ("", False, "auto") for f in fields(d) if f.name != "km_rules")


def test_script_props_carry_the_remembered_fields_and_the_given_title():
    s = store.Settings(timing_by="T", original_script="O", update_details="U")
    p = s.script_props("Song title")
    assert (p.title, p.original_timing, p.original_script, p.update_details) == ("Song title", "T", "O", "U")
    assert s.script_props().title == ""


def test_the_guidelines_switch_is_on_by_default_and_is_stored(tmp_path):
    store.settings_path(tmp_path).write_text(json.dumps({"device": "cpu"}), encoding="utf-8")
    assert store.load_settings(tmp_path).km_rules is True  # a file from before the setting
    store.save_settings(store.Settings(km_rules=False), tmp_path)
    assert store.load_settings(tmp_path).km_rules is False
    store.settings_path(tmp_path).write_text(json.dumps({"km_rules": "no"}), encoding="utf-8")
    assert store.load_settings(tmp_path).km_rules is True  # a damaged value: back to the default


def test_models_and_settings_of_the_old_name_are_taken_over(tmp_path, monkeypatch):
    monkeypatch.delenv(store.ENV_HOME, raising=False)
    home, old = tmp_path / "Uika", tmp_path / ("Kugiri" if sys.platform == "win32" else "kugiri")
    (old / "models" / "aligner").mkdir(parents=True)
    (old / "settings.json").write_text("old", encoding="utf-8")
    home.mkdir()
    (home / "settings.json").write_text("new", encoding="utf-8")
    store.adopt_old_home(home)
    assert (home / "models" / "aligner").is_dir() and not (old / "models").exists()
    assert (home / "settings.json").read_text(encoding="utf-8") == "new"  # what is already there stays


def test_the_models_folder_is_in_the_app_folder_until_the_user_chooses(tmp_path):
    assert store.models_dir(tmp_path) == tmp_path / "models"
    store.save_settings(store.Settings(models_dir=str(tmp_path / "elsewhere")), tmp_path)
    assert store.models_dir(tmp_path) == tmp_path / "elsewhere"


def test_a_folder_with_other_things_in_it_gets_a_folder_of_its_own(tmp_path):
    assert store.models_folder_for(tmp_path / "not there yet") == tmp_path / "not there yet"
    assert store.models_folder_for(tmp_path) == tmp_path  # empty
    (tmp_path / "aligner").mkdir()
    assert store.models_folder_for(tmp_path) == tmp_path  # only models
    (tmp_path / "holiday.jpg").write_bytes(b"x")
    assert store.models_folder_for(tmp_path) == tmp_path / store.MODELS_DIR_NAME
    (tmp_path / store.MODELS_DIR_NAME).mkdir()
    (tmp_path / store.MODELS_DIR_NAME / "note.txt").write_text("x")
    assert store.models_folder_for(tmp_path / store.MODELS_DIR_NAME) == tmp_path / store.MODELS_DIR_NAME
