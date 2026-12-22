"""Timing single lines again: the core with a fake model, the worker, the Fix lines window."""

import threading
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kugiri.align.common import AlignResult, LineInfo, SylHyp
from kugiri.app import worker as W
from kugiri.app.errors import UserError
from kugiri.output import adapter
from kugiri.output import retime as R
from kugiri.output import syllabify as SY
from kugiri.output import time_song as TS

LYRICS = ["ki mi no", "sa ku ra", "ha na bi"]


def result(starts, score=0.05):
    """Three syllables per line, 200 ms apart, from each start."""
    hyps = [SylHyp(i, k, t, s + 200 * k, s + 200 * k + 200, False, 0.9, "")
            for i, (s, ln) in enumerate(zip(starts, LYRICS)) for k, t in enumerate(ln.replace(" ", "| ").replace("| ", " |").split("|"))]
    infos = [LineInfo(line_id=i, score=score if i != 1 else 0.8, flagged=i == 1) for i in range(3)]
    return AlignResult(kid="x", mode="robust", audio_source="mix", audio_dur_s=60.0, hyps=hyps, line_info=infos)


@pytest.fixture
def song():
    units = SY.split_lyrics(LYRICS)
    res = result([1000, 9000, 12000])
    inputs = adapter.StageAOutput(res, np.zeros((5, 3)), 0, None, np.zeros((5, 3)), None)
    layout = TS.Layout()
    lines = TS.make_lines(units)
    return TS.TimedSong(units, lines, res, res, layout.written(layout.lyric_lines(units, lines, res, True)), True,
                        layout=layout, inputs=inputs)


@pytest.fixture
def model(monkeypatch):
    """Puts every line 30 ms after where it is told to look, and is sure of it."""
    calls = []

    def refine(path, wav, lines, sa, *, device=None, loaded=None, progress=None, **kw):
        calls.append([h.start_ms for h in sa.result.hyps])
        if progress:
            progress(1.0)
        hyps = [replace(h, start_ms=h.start_ms + 30, end_ms=h.end_ms + 30) for h in sa.result.hyps]
        return replace(sa.result, hyps=hyps, line_info=[replace(li, score=0.01, flagged=False) for li in sa.result.line_info])

    monkeypatch.setattr(adapter, "refine_hypotheses", refine)
    return calls


def test_only_the_hinted_line_moves_and_its_mark_goes(song, model):
    new = R.retime(song, {1: 5000}, ("m", {}), "cpu")
    starts = [h.start_ms for h in new.final.hyps]
    assert starts == [1000, 1200, 1400, 5030, 5230, 5430, 12000, 12200, 12400]
    assert [r.check for r in R.line_rows(song)] == ["", "CHECK p=0.80", ""] and not any(r.check for r in R.line_rows(new))
    assert song.final.hyps[3].start_ms == 9000  # the old song is untouched
    again = R.retime(new, {2: 7000}, ("m", {}), "cpu")  # the second round keeps the first
    assert model[-1][3] == 5000 and [r.start_ms for r in R.line_rows(again)] == [1000, 5030, 7030]


def test_strange_spacing_is_not_carried_over():
    res = result([1000, 9000, 12000])
    res.hyps[4] = replace(res.hyps[4], start_ms=9010)
    res.hyps[5] = replace(res.hyps[5], start_ms=14000)
    assert [h.start_ms for h in R.move_lines(res, res, {1: 3000}).hyps[3:6]] == [3000, 3120, 3620]


@pytest.mark.parametrize("text,ms", [("1:23.4", 83400), ("83,4", 83400), ("0:01:23.45", 83450), (" 7 ", 7000), ("75:00", 4500000),
                                     ("1:75", None), ("abc", None), ("", None), ("-3", None), ("1:2:3:4", None)])
def test_times_as_people_type_them(text, ms):
    assert R.parse_time(text) == (None if ms is None else pytest.approx(ms))


def test_shown_times_read_back():
    assert [R.format_time(x) for x in (0, 83449, 59960, 3600000)] == ["0:00.0", "1:23.4", "1:00.0", "60:00.0"]
    assert R.parse_time(R.format_time(3723400)) == 3723400


def test_the_model_inputs_are_kept_and_used_again(monkeypatch, song):
    """time_song keeps what the joint model needs; the audio is not opened a second time."""
    from kugiri.joint import infer as J

    monkeypatch.setattr(J, "refine", lambda m, ck, lines, res, em, mel, hidden, device, progress=None: (mel, hidden))
    sa = replace(song.inputs, mel="mel", hidden="hid")
    got = adapter.refine_hypotheses("nowhere.pt", "nowhere.wav", song.lines, sa, device="cpu", loaded=("m", {"kind": "joint"}))
    assert got == ("mel", "hid")


# ---- worker ----


@pytest.fixture
def engine(song, model, tmp_path):
    eng = W.Engine()
    job = W.Job(tmp_path / "song.mp3", LYRICS, tmp_path / "song.ass", Path("ffmpeg"), tmp_path)
    eng._write(job, song, lambda *a: None)
    eng._last = W._Last(job, song, Path("m.pt"), "cpu", ["a note"], (job.out, W._stamp(job.out)))
    eng._get_refiner = lambda device, path: ("m", {})
    return eng


def go(eng, hints, out=None, cancel=False):
    c, msgs = threading.Event(), []
    if cancel:
        c.set()
    return eng.retime(hints, out, post=msgs.append, cancel=c), msgs


def test_the_worker_writes_the_file_again_and_can_go_on(engine):
    out = engine.last_job.out
    assert "CHECK" in out.read_text("utf-8-sig") and not engine.edited_since()
    r, msgs = go(engine, {1: 5000})
    assert r.fixed == 1 and r.check == 0 and r.out == out and r.notes == ["a note"] and [x.start_ms for x in r.rows][1] == 5030
    assert "CHECK" not in out.read_text("utf-8-sig") and not engine.edited_since()
    assert r.summary() == "Timed 1 line again. No line is marked CHECK."
    assert any("started at 0:09.0, you said about 0:05.0, now 0:05.0" in m["text"] for m in msgs if m.kind == "log")
    assert go(engine, {2: 7000})[0].rows[1].start_ms == 5030


def test_an_edited_file_is_noticed_and_another_can_be_written(engine):
    out = engine.last_job.out
    out.write_text("my own work", encoding="utf-8")
    assert engine.edited_since()
    r, _ = go(engine, {1: 5000}, out.with_name("song (2).ass"))
    assert out.read_text("utf-8") == "my own work" and r.out.name == "song (2).ass" and r.out.is_file()
    assert not engine.edited_since() and engine.last_job.out == r.out
    r.out.unlink()
    assert not engine.edited_since()  # nothing there to lose


def test_cancel_and_errors_leave_the_file(engine, monkeypatch):
    before = engine.last_job.out.read_bytes()
    with pytest.raises(W.Cancelled):
        go(engine, {1: 5000}, cancel=True)

    def broken(*a, **kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(adapter, "refine_hypotheses", broken)
    with pytest.raises(UserError) as e:
        go(engine, {1: 5000})
    assert e.value.kind == "retime" and "was not changed" in str(e.value)
    assert engine.last_job.out.read_bytes() == before
    with pytest.raises(UserError):
        go(W.Engine(), {1: 5000})


# ---- window ----


class FakePlayer:
    def __init__(self):
        self.at, self.started, self.closed = None, [], False

    def play(self, ms):
        self.started.append(ms)
        self.at = 5200.0

    def position(self):
        return self.at

    def stop(self):
        self.at = None

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def root():
    tk = pytest.importorskip("tkinter")
    try:
        r = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"no display ({e})")
    yield r
    r.destroy()


@pytest.fixture
def dialog(root, song):
    import gc

    from kugiri.app.fixlines import FixDialog

    d = FixDialog(root, R.line_rows(song), FakePlayer())
    root.update()
    yield d
    if d.winfo_exists():
        d.destroy()
    gc.collect()


def test_play_and_space_give_the_time_of_a_check_line(dialog):
    d, p = dialog, dialog.player
    assert d.tree.get_children() == ("1",) and d.time_var.get() == "0:09.0" and d.btn_ok.instate(["disabled"])
    d.toggle_play()
    assert p.started == [5000.0] and str(d.btn_play.cget("text")) == "Stop"
    d._space(types.SimpleNamespace(widget=d))
    assert d.hints == {1: 5200.0} and p.at is None and d.time_var.get() == "0:05.2"
    assert str(d.btn_ok.cget("text")) == "Time 1 line again"
    d.ok()
    assert d.result == {1: 5200.0} and p.closed


def test_typed_times_are_taken_when_another_line_is_picked_and_bad_ones_are_not(dialog):
    d = dialog
    d.only_check.set(False)
    d._fill()
    assert d.tree.get_children() == ("0", "1", "2")
    d.select(2)
    d.update()
    assert d.time_var.get() == "0:12.0" and not d.hints  # looking at a line is not a hint
    d.time_var.set("0:07")
    d.select(0)
    d.update()
    assert d.hints == {2: 7000.0}
    d.time_var.set("soon")
    d.ok()
    assert d.result is None and "not a time" in d.msg.cget("text")
    d.clear()
    d.ok()
    assert d.result == {2: 7000.0}


def test_the_window_offers_the_fix_and_asks_before_replacing_an_edited_file(root, song, engine, tmp_path, monkeypatch):
    import time

    from apphelp import make_manifest

    from kugiri.app import gui

    monkeypatch.setattr(gui.KugiriApp, "begin", lambda self, clean=False: self._after_setup())
    a = gui.KugiriApp(root, tmp_path / "home", make_manifest("http://127.0.0.1:1", {"config.json": b"{}"}, b"zip"))
    try:
        a.engine = engine
        out = engine.last_job.out
        a._show_result(W.Result(out, 3, 1, True, "cpu"))
        assert a.btn_fix is None  # nothing to time again
        a._clear_result()
        a._show_result(W.Result(out, 3, 1, True, "cpu", rows=R.line_rows(song)))
        out.write_text("my own work", encoding="utf-8")
        monkeypatch.setattr(a, "ask_fixes", lambda r: {1: 5000.0})
        monkeypatch.setattr(a, "ask_edited", lambda p: None)
        a.btn_fix.invoke()
        assert a.mode == "idle" and out.read_text("utf-8") == "my own work"
        monkeypatch.setattr(a, "ask_edited", lambda p: False)
        a.btn_fix.invoke()
        assert a.mode == "running"
        end = time.monotonic() + 20
        while a.mode == "running" and time.monotonic() < end:
            root.update()
            time.sleep(0.02)
        assert a.mode == "idle" and "Timed 1 line again" in a.msg.cget("text") and a.result.out.name == "song (2).ass"
        assert out.read_text("utf-8") == "my own work" and a.btn_fix is not None
    finally:
        for i in root.tk.splitlist(root.tk.call("after", "info")):
            root.after_cancel(i)
        for w in root.winfo_children():
            w.destroy()
