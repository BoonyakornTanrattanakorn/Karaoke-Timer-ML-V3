"""The parts that differ between Windows, Linux and macOS: the bundled ffmpeg and the sound player."""

import subprocess
import sys
import types
from pathlib import Path

import pytest

from kugiri.app import ffmpeg as FF
from kugiri.app import fixlines as FL
from kugiri.app.manifest import load_manifest
from kugiri.output import adapter


def fake_package(monkeypatch, answer):
    def get():
        if isinstance(answer, Exception):
            raise answer
        return str(answer)

    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", types.SimpleNamespace(get_ffmpeg_exe=get))


def test_the_bundled_ffmpeg_is_the_last_resort(tmp_path, monkeypatch):
    exe = tmp_path / "ffmpeg-linux"
    exe.write_bytes(b"x")
    fake_package(monkeypatch, exe)
    monkeypatch.setattr(adapter, "FFMPEG_DEFAULT", tmp_path / "none")
    spec = load_manifest().ffmpeg
    monkeypatch.setattr(FF.shutil, "which", lambda n: None)
    assert FF.find_ffmpeg(tmp_path, spec) == exe and adapter.find_ffmpeg() == str(exe)
    own = tmp_path / "tools" / "ffmpeg" / spec.version / FF.EXE_NAME
    own.parent.mkdir(parents=True)
    own.write_bytes(b"x")
    assert FF.find_ffmpeg(tmp_path, spec) == own


@pytest.mark.parametrize("answer", [RuntimeError("No ffmpeg exe could be found"), Path("/not/there")])
def test_no_bundled_ffmpeg(monkeypatch, answer):
    fake_package(monkeypatch, answer)
    assert adapter.bundled_ffmpeg() is None
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)  # not installed
    assert adapter.bundled_ffmpeg() is None


@pytest.mark.parametrize("platform,have,want", [
    ("darwin", {"afplay"}, ["afplay"]), ("linux", {"aplay", "paplay"}, ["paplay"]), ("linux", {"aplay"}, ["aplay", "-q"]),
    ("linux", set(), None)])
def test_which_sound_player_is_used(monkeypatch, platform, have, want):
    monkeypatch.setattr(FL.sys, "platform", platform)
    monkeypatch.setattr(FL.shutil, "which", lambda n: n if n in have else None)
    assert FL.Player.command() == want and FL.Player.available() == (want is not None)


@pytest.mark.parametrize("card", [False, True])
def test_no_cuda_question_reaches_the_driver_without_a_card(monkeypatch, card):
    """On Windows without the NVIDIA driver PyTorch crashes on it (seen on GitHub's Windows machines)."""
    torch = pytest.importorskip("torch")
    from transformers.utils.import_utils import is_cuda_stream_capturing

    from kugiri.align.nextfire import no_cuda_guard

    asked = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: bool(asked.append(1)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: card)
    no_cuda_guard()
    assert is_cuda_stream_capturing() is False and bool(asked) is card


def test_play_and_stop_with_a_command_line_player(tmp_path, monkeypatch):
    monkeypatch.setattr(FL.sys, "platform", "linux")
    monkeypatch.setattr(FL.Player, "command", staticmethod(lambda: [sys.executable, "-c", "import time; time.sleep(60)"]))

    def fake_run(cmd, **_kw):
        Path(cmd[-1]).write_bytes(b"0" * 2000)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(FL.subprocess, "run", fake_run)
    p = FL.Player(tmp_path / "s.mp3", tmp_path / "ffmpeg")
    p.play(5000)
    first = p._proc
    assert first.poll() is None and p.position() >= 5000
    p.play(9000)  # the first one stops
    assert first.poll() is not None and p._proc.poll() is None
    second = p._proc
    p.close()
    assert second.poll() is not None and p.position() is None
