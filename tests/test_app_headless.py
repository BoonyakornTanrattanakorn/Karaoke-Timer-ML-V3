"""``python -m kugiri.app --song ... --lyrics ... --out ...`` without a window: argument handling, setup, exit codes."""

import sys
import types
from pathlib import Path

import pytest
from apphelp import make_manifest

from kugiri.app import headless as H
from kugiri.app import provision as PV
from kugiri.app import worker as W
from kugiri.app.__main__ import main as app_main


@pytest.fixture
def ready(monkeypatch, tmp_path):
    """An app folder in which everything is already installed, and a fake engine."""
    monkeypatch.setattr(sys, "platform", "win32")  # the ffmpeg of the download list is a Windows build
    home = tmp_path / "home"
    aligner = {"config.json": b"{}", "vocab.json": b"{}"}
    m = make_manifest("http://127.0.0.1:1", aligner, b"zip")
    d = PV.aligner_dir(home, m)
    d.mkdir(parents=True)
    for n, b in aligner.items():
        (d / n).write_bytes(b)
    monkeypatch.setattr("kugiri.app.ffmpeg.EXE_NAME", "ffmpeg.exe")
    monkeypatch.setattr("kugiri.app.ffmpeg.bundled_ffmpeg", lambda: None)
    exe = home / "tools" / "ffmpeg" / "1.0" / "ffmpeg.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"x")
    monkeypatch.setenv("KUGIRI_APP_HOME", str(home))
    monkeypatch.delenv("KUGIRI_REFINER", raising=False)
    monkeypatch.setattr(H, "load_manifest", lambda: m)
    monkeypatch.setattr("kugiri.app.ffmpeg.shutil.which", lambda n: None)
    monkeypatch.setattr("kugiri.config.DATA_DIR", tmp_path / "nodata")
    calls = []

    class FakeEngine:
        def run(self, job, *, post, cancel):
            calls.append(job)
            post(W.Msg("stage", {"index": 1, "total": 5, "text": "Starting up"}))
            job.out.write_text("ass", encoding="utf-8")
            return W.Result(job.out, 4, False, "cpu", ["Fine timing was not applied."], {})

    monkeypatch.setattr(H, "Engine", FakeEngine)
    song = tmp_path / "s.flac"
    song.write_bytes(b"x")
    lyr = tmp_path / "l.txt"
    lyr.write_text("[Chorus]\nki mi no na ma e\n[00:01.00]sa yo na ra\n", encoding="utf-8")
    return types.SimpleNamespace(home=home, calls=calls, song=song, lyr=lyr, out=tmp_path / "o.ass", tmp=tmp_path, m=m)


def test_check_only_reports_without_downloading(ready, capsys):
    assert H.main(["--check-only"]) == 0
    out = capsys.readouterr().out
    assert "ffmpeg (reads your song): ready" in out and "Listening model (finds where words are sung): ready" in out
    assert "Fine-timing model: missing" in out  # nothing published, none local


def test_full_run_cleans_the_lyrics_and_reports(ready, capsys):
    rc = H.main(["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out), "--device", "cpu"])
    cap = capsys.readouterr()
    assert rc == 0 and ready.out.exists()
    job = ready.calls[0]
    assert job.lyrics == ["ki mi no na ma he", "sa yo na ra"] and job.device == "cpu" and job.song == ready.song
    assert "Left out" in cap.err or "section tag" in cap.err  # the cleaning is shown, not silent
    assert "wrote" in cap.out and "Timed 4 lines. Fine timing" in cap.out and "CHECK" not in cap.out
    assert "note: Fine timing was not applied." in cap.out


def test_refuses_to_overwrite_unless_asked(ready, capsys):
    ready.out.write_text("old")
    args = ["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out)]
    assert H.main(args) == 1 and ready.out.read_text() == "old" and not ready.calls
    assert H.main(args + ["--overwrite"]) == 0 and ready.out.read_text() == "ass"


def test_all_three_paths_are_needed(ready, capsys):
    assert H.main(["--song", str(ready.song)]) == 1
    assert "all needed" in capsys.readouterr().err


def test_explicit_refiner_option_is_used(ready):
    model = ready.tmp / "m.pt"
    model.write_bytes(b"x")
    assert H.main(["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out), "--refiner", str(model)]) == 0
    assert ready.calls[0].refiner == model


def test_try_harder_comes_from_the_option_or_the_settings(ready, monkeypatch):
    from dataclasses import replace

    from kugiri.app import store

    voc = b"voc"
    m = replace(ready.m, vocals=make_manifest("http://127.0.0.1:1", {}, vocals=voc).vocals)
    monkeypatch.setattr(H, "load_manifest", lambda: m)
    p = PV.vocals_dir(ready.home, m) / m.vocals.file.name
    p.parent.mkdir(parents=True)
    p.write_bytes(voc)
    run = ["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out), "--overwrite"]
    monkeypatch.setattr("kugiri.app.gpu.fast_gpu", lambda: True)
    for flags in ([], ["--device", "cpu"], ["--no-try-harder"]):
        assert H.main(run + flags) == 0
    monkeypatch.setattr("kugiri.app.gpu.fast_gpu", lambda: False)
    for flags in ([], ["--try-harder"]):
        assert H.main(run + flags) == 0
    store.save_settings(store.Settings(harder="on"), ready.home)
    for flags in ([], ["--no-try-harder"]):
        assert H.main(run + flags) == 0
    assert [j.vocals for j in ready.calls] == [p, None, None, None, p, p, None]


def test_engine_errors_give_exit_code_1_and_a_message(ready, monkeypatch, capsys):
    from kugiri.app.errors import UserError

    class Bad:
        def run(self, job, *, post, cancel):
            raise UserError("The graphics card ran out of memory.", "gpu", "details here")

    monkeypatch.setattr(H, "Engine", Bad)
    assert H.main(["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out)]) == 1
    assert "ran out of memory" in capsys.readouterr().err


def test_setup_runs_first_when_things_are_missing(ready, monkeypatch, capsys):
    import shutil

    shutil.rmtree(ready.home / "tools")
    seen = {}

    def fake_run_setup(home, m, **kw):
        seen["called"] = True
        kw["progress"]("ffmpeg", 5, 10)
        exe = home / "tools" / "ffmpeg" / "1.0" / "ffmpeg.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"x")
        return PV.SetupResult()

    monkeypatch.setattr(PV, "run_setup", fake_run_setup)
    assert H.main(["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out)]) == 0
    assert seen["called"] and "50%" in capsys.readouterr().err


def test_failed_setup_is_exit_code_2(ready, monkeypatch, capsys):
    import shutil

    from kugiri.app.errors import UserError

    shutil.rmtree(ready.home / "tools")
    monkeypatch.setattr(PV, "run_setup", lambda *a, **k: PV.SetupResult({"ffmpeg": UserError("no internet", "network")}))
    assert H.main(["--setup-only"]) == 2
    assert "no internet" in capsys.readouterr().err


def test_dispatch_between_window_and_headless(monkeypatch):
    got = {}
    monkeypatch.setattr("kugiri.app.headless.main", lambda a: got.setdefault("headless", a) and 0)
    import kugiri.app.gui as gui

    monkeypatch.setattr(gui, "run_gui", lambda: got.setdefault("gui", True) and 0)
    app_main(["--song", "a", "--lyrics", "b", "--out", "c"])
    app_main([])
    assert got["headless"][0] == "--song" and got["gui"] is True


def test_default_output_path_is_next_to_the_song():
    from kugiri.app.gui import default_output

    assert default_output(Path("C:/music/My Song.flac")) == Path("C:/music/My Song.ass")


def test_script_properties_come_from_the_command_line(ready):
    args = ["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out)]
    assert H.main(args) == 0
    p = ready.calls[0].props
    assert p.title == "" and p.original_timing == "" and p.original_script == ""  # the engine names the title after the song
    assert H.main(args + ["--overwrite", "--title", "My song", "--timing-by", "Zed, {Q}", "--updated-by", "me",
                          "--update-details", "fixed", "--synch-point", "s", "--original-script", "o",
                          "--original-translation", "t", "--original-editing", "e"]) == 0
    p = ready.calls[1].props
    assert (p.title, p.original_timing, p.updated_by, p.update_details) == ("My song", "Zed, {Q}", "me", "fixed")
    assert (p.synch_point, p.original_script, p.original_translation, p.original_editing) == ("s", "o", "t", "e")


def test_verbose_shows_the_details_and_plain_runs_do_not(ready, monkeypatch, capsys):
    class Chatty:
        def run(self, job, *, post, cancel):
            post(W.Msg("log", {"text": "lyrics: 4 lines", "level": "info", "t": 0.0, "verbose": False}))
            post(W.Msg("log", {"text": "Device: cpu", "level": "info", "t": 0.0, "verbose": True}))
            post(W.Msg("log", {"text": "Step 2 of 5: x", "level": "info", "t": 0.0, "verbose": True, "step": True}))
            post(W.Msg("log", {"text": "output.demo: a record", "level": "warning", "t": 0.0, "verbose": True, "src": "logger"}))
            for v in (0.05, 0.2, 0.25, 0.9, 1.0):
                post(W.Msg("bar", {"value": v, "stage": 3, "fraction": v}))
            post(W.Msg("stage", {"index": 2, "total": 5, "text": "x"}))
            job.out.write_text("ass", encoding="utf-8")
            return W.Result(job.out, 4, True, "cpu", [], {})

    monkeypatch.setattr(H, "Engine", Chatty)
    args = ["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out), "--overwrite"]
    assert H.main(args) == 0
    err = capsys.readouterr().err
    assert "lyrics: 4 lines" in err and "Device: cpu" not in err and "progress" not in err and "a record" not in err
    assert H.main(args + ["--verbose"]) == 0
    err = capsys.readouterr().err
    assert "lyrics: 4 lines" in err and "Device: cpu" in err and "WARNING: output.demo: a record" in err
    assert err.count("Step 2 of 5") == 0 and "[2/5] x" in err  # the step is announced once
    assert [ln.strip() for ln in err.splitlines() if "progress" in ln] == ["progress 5%", "progress 20%", "progress 90%", "progress 100%"]


@pytest.mark.parametrize("flags, applied, accepted", [
    ([], True, False), (["--accept-suggestions"], True, True), (["--no-km-rules", "--accept-suggestions"], False, False),
])
def test_guidelines_and_suggestions(ready, monkeypatch, capsys, flags, applied, accepted):
    from kugiri.app.lyrics import Suggestion

    seen = []

    def apply(prepared):
        seen.append("apply")
        prepared.lines[1].suggestions = [Suggestion("na", "NA", "English word")]
        prepared.lines[1].warn = "look at this"
        return prepared

    def accept_all(prepared):
        seen.append("accept")
        return prepared

    monkeypatch.setattr(H.GL, "apply_guidelines", apply)
    monkeypatch.setattr(H.GL, "accept_all", accept_all)
    assert H.main(["--song", str(ready.song), "--lyrics", str(ready.lyr), "--out", str(ready.out)] + flags) == 0
    err = capsys.readouterr().err
    assert ready.calls[0].km_rules is applied
    assert seen == (["apply", "accept"] if accepted else ["apply"] if applied else [])
    assert ("na -> NA (English word)" in err) is (applied and not accepted)
    assert ("look at this" in err) is applied
