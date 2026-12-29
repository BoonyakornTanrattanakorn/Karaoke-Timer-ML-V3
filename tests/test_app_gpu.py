""""Try harder" is on by default where a graphics card makes it a matter of seconds."""

import json
import subprocess
import types

import pytest

from uika.app import gpu, store

ASK = gpu.fast_gpu  # the real one: conftest.py replaces it for every test


@pytest.mark.parametrize("answer, ok", [("8192, 8.6\n", True), ("6144, 7.5\n", True), ("6138, 7.5", True),
                                        ("4096, 8.6", False), ("11264, 6.1", False), ("4096, 8.6\n24576, 8.9", False),
                                        ("", False), ("[N/A], [N/A]", False), ("NVIDIA-SMI has failed", False)])
def test_which_cards_are_fast_enough(answer, ok):
    assert gpu.good_enough(answer) is ok


def test_no_driver_or_a_broken_one_means_no(monkeypatch):
    monkeypatch.setattr(gpu, "cpu_build", lambda: False)

    def ask(which, run):
        ASK.cache_clear()
        monkeypatch.setattr(gpu.shutil, "which", lambda n: which)
        monkeypatch.setattr(gpu.subprocess, "run", run)
        return ASK()

    def slow(*a, **k):
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    try:
        assert ask(None, slow) is False
        assert ask("nvidia-smi", slow) is False
        assert ask("nvidia-smi", lambda *a, **k: types.SimpleNamespace(returncode=9, stdout="8192, 8.6")) is False
        assert ask("nvidia-smi", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="8192, 8.6")) is True
        monkeypatch.setattr(gpu, "cpu_build", lambda: True)  # the card is there, but this version cannot use it
        assert ask("nvidia-smi", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="8192, 8.6")) is False
    finally:
        ASK.cache_clear()


def test_the_users_choice_wins_over_the_card(monkeypatch):
    for card in (True, False):
        monkeypatch.setattr(gpu, "fast_gpu", lambda card=card: card)
        assert store.Settings().wants_harder() is card
        assert store.Settings(harder="on").wants_harder() is True
        assert store.Settings(harder="off").wants_harder() is False
        assert store.Settings(device="cpu").wants_harder() is False  # the card is not used
        assert store.Settings().wants_harder("cpu") is False
        assert store.Settings(device="cpu").wants_harder("gpu") is card


def test_settings_from_when_it_was_a_yes_or_no(tmp_path):
    def load(**data):
        store.settings_path(tmp_path).write_text(json.dumps(data), encoding="utf-8")
        return store.load_settings(tmp_path).harder

    assert load(try_harder=True) == "on"
    assert load(try_harder=False) == "auto"  # it was off without anyone choosing it
    assert load(try_harder=True, harder="off") == "off"
    assert load(harder="maybe") == "auto"
