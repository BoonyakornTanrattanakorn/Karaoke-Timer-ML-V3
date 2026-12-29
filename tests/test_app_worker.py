"""Worker: messages, cancel, loaded models kept between songs, error mapping. The models are fakes."""

import threading
import types
from pathlib import Path

import numpy as np
import pytest

from uika.app import worker as W
from uika.app.errors import Cancelled, UserError
from uika.output.ass_writer import OutLine, OutSyl


class FakeEmitter:
    made = 0

    def __init__(self, device=None, model_id=""):
        FakeEmitter.made += 1
        self.device, self.model_id = device, model_id
        self.vocab, self.blank = {"a": 1}, 0
        self.calls = 0
        self.hook = None

    def __call__(self, wav):
        self.calls += 1
        if self.hook:
            self.hook()
        return np.zeros((10, 3), np.float32)


def fake_time_song(*, failed=False, error="", song_failed=False, refined=True, notes=(), raise_exc=None,
                   call_emitter=True, steps=()):
    """Stands in for uika.output.time_song.time_song."""
    seen = {}

    def run(audio, lyrics, *, refine_model=None, device=None, ffmpeg=None, emitter=None, refine_loaded=None, log=print,
            progress=None, **kw):
        seen.update(audio=audio, lyrics=lyrics, refine_model=refine_model, device=device, ffmpeg=ffmpeg, loaded=refine_loaded,
                    progress=progress)
        log("lyrics: fake")
        if raise_exc:
            raise raise_exc
        if call_emitter:
            emitter(np.zeros(100, np.float32))
        for which, f in steps:  # the progress the real models report (after each window / batch)
            progress(which, f)
        a = types.SimpleNamespace(failed=failed, error=error, song_failed=song_failed)
        out = [OutLine([OutSyl("ki", 1000 + 3000 * i, 1500 + 3000 * i), OutSyl("mi", 1500 + 3000 * i, 2000 + 3000 * i)]) for i in range(3)]
        return types.SimpleNamespace(stage_a=a, refined=refined and refine_model is not None, notes=list(notes),
                                     out_lines=out, seconds={"stage_a_s": 0.1})

    run.seen = seen
    return run


@pytest.fixture
def env(monkeypatch, tmp_path):
    import uika.align.nextfire as nf
    import uika.output.time_song as ts

    FakeEmitter.made = 0
    monkeypatch.setattr(nf, "NextFireEmitter", FakeEmitter)
    monkeypatch.setattr(W, "resolve_device", lambda choice: ("cpu" if choice != "gpu" else "cuda", ""))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"x")
    job = W.Job(song, ["ki mi no na ma e"], tmp_path / "out" / "song.ass", Path("ffmpeg.exe"), tmp_path / "aligner")

    def use(fn):
        monkeypatch.setattr(ts, "time_song", fn)
        return fn

    return types.SimpleNamespace(job=job, use=use, tmp=tmp_path)


def run_all(eng, job):
    bg = W.Background()
    bg.start(eng.run, job)
    bg.join(180)  # the first one imports torch and transformers, slow on a cold machine
    return bg, bg.drain()


def test_messages_come_in_order_and_the_file_is_written(env):
    env.use(fake_time_song())
    eng = W.Engine()
    bg, msgs = run_all(eng, env.job)
    kinds = [m.kind for m in msgs]
    assert kinds[-1] == "done" and "failed" not in kinds
    stages = [(m["index"], m["text"]) for m in msgs if m.kind == "stage"]
    assert [i for i, _ in stages] == [1, 2, 3, 4, 5]
    assert all(m["total"] == 5 for m in msgs if m.kind == "stage")
    r = msgs[-1]["result"]
    assert r.lines == 3 and r.refined is False and r.out == env.job.out and env.job.out.is_file()
    text = env.job.out.read_bytes().decode("utf-8-sig")
    assert "CHECK" not in text and "{\\k50}ki{\\k50}mi" in text and text.count("karaoke") == 3
    assert r.summary() == "Timed 3 lines."


def test_fine_timing_is_passed_and_reported(env):
    ts = env.use(fake_time_song())
    env.job.refiner = env.tmp / "model.pt"
    eng = W.Engine()
    eng._get_refiner = lambda device, path: ("model", {"ck": 1})
    _, msgs = run_all(eng, env.job)
    assert ts.seen["refine_model"] == env.job.refiner and ts.seen["loaded"] == ("model", {"ck": 1})
    assert msgs[-1]["result"].refined is True
    assert not any("Fine timing was not applied" in n for n in msgs[-1]["result"].notes)


def test_no_refiner_is_said_plainly(env):
    env.use(fake_time_song())
    env.job.refiner_note = "The fine-timing model is not available yet, so songs are timed with the first stage only."
    r = run_all(W.Engine(), env.job)[1][-1]["result"]
    assert not r.refined and any("not available yet" in n for n in r.notes)


def test_a_broken_refiner_file_falls_back_to_stage_a(env):
    ts = env.use(fake_time_song())
    env.job.refiner = env.tmp / "model.pt"
    eng = W.Engine()

    def broken(device, path):
        raise EOFError("truncated file")

    eng._get_refiner = broken
    r = run_all(eng, env.job)[1][-1]["result"]
    assert ts.seen["refine_model"] is None and not r.refined
    assert any("could not be loaded" in n for n in r.notes)


def test_models_stay_loaded_for_the_second_song(env):
    env.use(fake_time_song())
    eng = W.Engine()
    run_all(eng, env.job)
    run_all(eng, env.job)
    assert FakeEmitter.made == 1 and eng._emitter.calls == 2
    env.job.device = "gpu"  # a different device needs a different model instance
    run_all(eng, env.job)
    assert FakeEmitter.made == 2


def test_cancel_during_the_model_step(env):
    env.use(fake_time_song())
    eng = W.Engine()
    bg = W.Background()
    emitter = eng._get_emitter("cpu", env.job.aligner)
    emitter.hook = bg.cancel.set  # the user presses Cancel while the model is running
    bg.start(eng.run, env.job)
    bg.join(30)
    kinds = [m.kind for m in bg.drain()]
    assert kinds[-1] == "cancelled" and "done" not in kinds
    assert not env.job.out.exists()


def test_cancel_before_anything_starts(env):
    env.use(fake_time_song())
    eng = W.Engine()
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        eng.run(env.job, post=lambda m: None, cancel=ev)
    assert FakeEmitter.made == 0


def test_cancel_is_not_swallowed_by_the_timing_codes_except_exception():
    """The reason Cancelled is a BaseException."""
    try:
        try:
            raise Cancelled()
        except Exception:  # what align_song does
            pytest.fail("swallowed")
    except Cancelled:
        pass


def test_gpu_out_of_memory_becomes_a_gpu_error(env):
    env.use(fake_time_song(failed=True, error="OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"))
    env.job.device = "gpu"
    _, msgs = run_all(W.Engine(), env.job)
    err = msgs[-1]["error"]
    assert msgs[-1].kind == "failed" and err.kind == "gpu" and "CPU" in str(err) and "CUDA out of memory" in err.detail
    assert not env.job.out.exists()  # no even-spacing junk file


def test_other_alignment_failures_are_not_blamed_on_the_gpu(env):
    env.use(fake_time_song(failed=True, error="RuntimeError: something else"))
    _, msgs = run_all(W.Engine(), env.job)
    assert msgs[-1]["error"].kind == "align" and not env.job.out.exists()


def test_stage_b_trouble_is_explained_but_the_file_is_written(env):
    env.use(fake_time_song(refined=False, notes=["Stage B failed (OutOfMemoryError: CUDA out of memory); Stage A times kept"]))
    r = run_all(W.Engine(), env.job)[1][-1]["result"]
    assert env.job.out.is_file() and not r.refined
    assert any("Fine timing could not run" in n and "graphics card" in n for n in r.notes)


def test_lyrics_that_do_not_match_the_song_are_flagged(env):
    env.use(fake_time_song(song_failed=True))
    r = run_all(W.Engine(), env.job)[1][-1]["result"]
    assert r.mismatch and any("do not seem to match" in n for n in r.notes)


def test_ffmpeg_failures_are_explained(env):
    env.use(fake_time_song(raise_exc=RuntimeError("ffmpeg failed on x: Invalid data")))
    err = run_all(W.Engine(), env.job)[1][-1]["error"]
    assert err.kind == "audio" and "audio or video" in str(err)
    env.use(fake_time_song(raise_exc=FileNotFoundError("ffmpeg not found")))
    assert run_all(W.Engine(), env.job)[1][-1]["error"].kind == "ffmpeg"


def test_unexpected_exceptions_become_one_honest_message(env):
    env.use(fake_time_song(raise_exc=ZeroDivisionError("boom")))
    err = run_all(W.Engine(), env.job)[1][-1]["error"]
    assert err.kind == "bug" and "ZeroDivisionError" in str(err) and "Traceback" in err.detail


def test_job_is_checked_before_anything_loads(env):
    env.use(fake_time_song())
    for bad, kind in ((dict(song=env.tmp / "nope.mp3"), "input"), (dict(lyrics=["", "  "]), "lyrics"),
                      (dict(out=env.job.song), "output")):
        job = W.Job(**{**env.job.__dict__, **bad})
        with pytest.raises(UserError) as e:
            W.Engine().run(job, post=lambda m: None, cancel=threading.Event())
        assert e.value.kind == kind
    assert FakeEmitter.made == 0


def test_background_runs_one_job_at_a_time_and_reports_results():
    bg = W.Background()
    gate = threading.Event()
    bg.start(lambda post, cancel: gate.wait(5) and "r")
    with pytest.raises(RuntimeError):
        bg.start(lambda post, cancel: None)
    gate.set()
    bg.join(5)
    assert [m.kind for m in bg.drain()] == ["done"]
    bg.start(lambda post, cancel: post(W.Msg("log", {"text": "hi"})))
    bg.join(5)
    assert [m.kind for m in bg.drain()] == ["log", "done"]


def test_gpu_word_detection():
    assert W.is_gpu_problem("torch.OutOfMemoryError: CUDA out of memory") and W.is_gpu_problem("CUDA error: no kernel image")
    assert not W.is_gpu_problem("ValueError: bad lyrics")


def test_resolve_device_without_torch_cuda(monkeypatch):
    monkeypatch.undo()
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(W, "cpu_build", lambda: False)
    assert W.resolve_device("cpu") == ("cpu", "")
    dev, note = W.resolve_device("auto")
    assert dev == "cpu" and "CPU" in note
    with pytest.raises(UserError) as e:
        W.resolve_device("gpu")
    assert e.value.kind == "gpu"
    monkeypatch.setattr(W, "cpu_build", lambda: True)  # "processor only" was chosen at the installation
    assert W.resolve_device("auto") == ("cpu", "")
    with pytest.raises(UserError, match="processor only") as e:
        W.resolve_device("gpu")
    assert e.value.kind == "gpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert W.resolve_device("auto") == ("cuda", "")


# ---------------------------------------------------------------------------- details, progress, properties


def test_stage_value_follows_the_weights_and_is_monotone():
    assert abs(sum(W.STAGE_WEIGHTS) - 1.0) < 1e-9 and len(W.STAGE_WEIGHTS) == len(W.STAGES)
    assert W.stage_value(0) == 0.0 and W.stage_value(4, 1.0) == pytest.approx(1.0)
    vals = [W.stage_value(i, f / 10) for i in range(5) for f in range(11)]
    assert vals == sorted(vals) and W.stage_value(2, 5.0) == W.stage_value(3, 0.0) and W.stage_value(2, -1) == W.stage_value(2)


def test_progress_moves_the_bar_with_real_fractions_only(env):
    env.use(fake_time_song(steps=[("stage_a", 0.25), ("stage_a", 0.5), ("stage_a", 1.0), ("stage_b", 0.5), ("stage_b", 1.0)]))
    _, msgs = run_all(W.Engine(), env.job)
    bars = [m for m in msgs if m.kind == "bar"]
    vals = [m["value"] for m in bars]
    assert vals == sorted(vals) and vals[-1] == 1.0
    a = [m for m in bars if m["stage"] == 3]  # while the speech model works: inside step 3, between its edges
    assert [round(m["fraction"], 2) for m in a] == [0.25, 0.5]
    assert all(W.stage_value(2) < m["value"] < W.stage_value(3) for m in a)
    assert [m["fraction"] for m in bars if m["stage"] == 4][:3] == [0.0, 0.5, 1.0]  # step 4 starts when step 3 is done
    assert [(m["index"], m["value"]) for m in msgs if m.kind == "stage"][3] == (4, W.stage_value(3))
    assert [m["index"] for m in msgs if m.kind == "stage"] == [1, 2, 3, 4, 5]  # no flipping back and forth


def test_trying_harder_is_a_step_of_its_own_and_the_bar_never_goes_back(env):
    assert sum(W.HARDER_WEIGHTS) == pytest.approx(1.0) and len(W.HARDER_WEIGHTS) == len(W.HARDER_STAGES) == 6
    env.job.vocals = env.tmp / "v.ckpt"
    first = [("stage_a", 0.5), ("stage_a", 1.0), ("stage_b", 0.5), ("stage_b", 1.0)]
    for steps, stages in ((first + [("second_try", f) for f in (0.0, 0.6, 1.0)], [1, 2, 3, 4, 5, 6]), (first, [1, 2, 3, 4, 6])):
        env.use(fake_time_song(steps=steps))
        _, msgs = run_all(W.Engine(), env.job)
        assert msgs[-1].kind == "done"
        shown = [m for m in msgs if m.kind == "stage"]
        assert [m["index"] for m in shown] == stages and all(m["total"] == 6 for m in shown)
        assert shown[-1]["text"] == W.STAGES[-1]
        vals = [m["value"] for m in msgs if m.kind in ("bar", "stage")]
        assert vals == sorted(vals) and vals[-1] == 1.0


def test_a_failed_second_try_is_explained(env):
    env.use(fake_time_song(notes=["Second try failed (OutOfMemoryError: CUDA); the first answer was kept"]))
    _, msgs = run_all(W.Engine(), env.job)
    assert any(n.startswith("The second try with the voice alone did not work") for n in msgs[-1]["result"].notes)


def test_cancel_is_honoured_inside_the_progress_callback(env):
    env.use(fake_time_song(steps=[("stage_b", 0.5)]))
    eng = W.Engine()
    bg = W.Background()
    emitter = eng._get_emitter("cpu", env.job.aligner)
    emitter.hook = bg.cancel.set
    bg.start(eng.run, env.job)
    bg.join(30)
    assert [m.kind for m in bg.drain()][-1] == "cancelled"


def test_engine_logs_device_models_stage_times_and_the_result(env):
    env.use(fake_time_song())
    env.job.refiner = env.tmp / "model.pt"
    eng = W.Engine()
    eng._get_refiner = lambda device, path: ("model", {})
    _, msgs = run_all(eng, env.job)
    logs = [m for m in msgs if m.kind == "log"]
    text = "\n".join(m["text"] for m in logs)
    for want in ("Device: cpu", "Listening model:", "Fine-timing model:", "model.pt", "Step 3 of 5: Listening to the song",
                 "Starting up:", "Reading the song:", "Saving the file:", "3 lines; saved", "everything took", "lyrics: fake"):
        assert want in text, want
    assert all(isinstance(m["t"], float) and m["level"] in ("info", "warning", "error") for m in logs)
    assert not any(m["verbose"] for m in logs if m["text"] == "lyrics: fake")  # the old line stays visible without --verbose


def test_the_job_properties_end_up_in_the_file_and_the_title_defaults_to_the_song(env):
    from uika.output.ass_writer import ScriptProps

    env.use(fake_time_song())
    run_all(W.Engine(), env.job)
    text = env.job.out.read_bytes().decode("utf-8-sig")
    assert "Title: song\r\n" in text and "Original Timing" not in text  # nothing is filled in on its own
    env.job.props = ScriptProps(title="  ", original_timing="Me, and you {x}", update_details="line1\nline2")
    run_all(W.Engine(), env.job)
    text = env.job.out.read_bytes().decode("utf-8-sig")
    assert "Title: song\r\n" in text and "Original Timing: Me, and you {x}\r\n" in text and "Update Details: line1 line2\r\n" in text
    env.job.props = ScriptProps(title="My title")
    run_all(W.Engine(), env.job)
    assert "Title: My title\r\n" in env.job.out.read_bytes().decode("utf-8-sig")


def test_log_handler_only_queues_records_and_ignores_the_windows_own_logger():
    import logging

    posted = []
    log = logging.getLogger("uika.output.demo")
    old = logging.getLogger("uika").level
    with W.capture_logs(posted.append):
        assert logging.getLogger("uika").isEnabledFor(logging.INFO)  # even if nothing configured logging
        log.info("hello %s", "world")
        log.warning("careful")
        try:
            1 / 0
        except ZeroDivisionError:
            log.exception("broke")
        log.debug("too detailed")
        logging.getLogger("uika.app").error("the window's own")  # what the window writes to its file
        logging.getLogger("other.library").warning("not ours")
    log.info("after")  # handler removed
    assert logging.getLogger("uika").level == old and not logging.getLogger("uika").handlers
    assert [m["text"] for m in posted][:2] == ["output.demo: hello world", "output.demo: careful"]
    assert [m["level"] for m in posted] == ["info", "warning", "error"]
    assert "ZeroDivisionError" in posted[2]["text"] and "Traceback" in posted[2]["text"]  # the full traceback
    assert all(m.kind == "log" and m["src"] == "logger" and m["verbose"] for m in posted) and len(posted) == 3


def test_records_from_other_threads_arrive_on_the_queue(env):
    import logging

    def fake(*a, **kw):
        t = threading.Thread(target=lambda: logging.getLogger("uika.align.demo").warning("from a thread"))
        t.start()
        t.join()
        return fake_time_song()(*a, **kw)

    env.use(fake)
    _, msgs = run_all(W.Engine(), env.job)
    assert any(m.kind == "log" and m.get("src") == "logger" and "from a thread" in m["text"] for m in msgs)


def test_log_line_format():
    assert W.log_line(0, "info", "x").endswith("  x") and "WARNING: y" in W.log_line(0, "warning", "y")
    assert "ERROR: z" in W.log_line(0, "error", "z") and W.log_line(0, "info", "x")[2] == ":"


def test_km_rules_are_passed_on_and_what_they_did_is_logged(env):
    calls = []

    def fake(*a, **kw):
        calls.append(kw["km_rules"])
        song = fake_time_song()(*a, **kw)
        song.out_lines = [OutLine([OutSyl("a ", 1000, 2300), OutSyl("b", 2600, 2900)])]
        song.splits = 2
        return song

    env.use(fake)
    _, msgs = run_all(W.Engine(), env.job)
    texts = [m["text"] for m in msgs if m.kind == "log"]
    assert "guide: 1 pause written, 2 lines split at a long pause, 1 long syllable fills gradually" in texts
    assert "{\\kf130}a " in env.job.out.read_bytes().decode("utf-8-sig")
    env.job.km_rules = False
    _, msgs = run_all(W.Engine(), env.job)
    assert not any(m["text"].startswith("guide:") for m in msgs if m.kind == "log")
    assert "\\kf" not in env.job.out.read_bytes().decode("utf-8-sig") and calls == [True, False]


def test_nothing_to_report_is_not_logged():
    from uika.output.ass_writer import WriteOptions

    assert W.guide_summary([OutLine([OutSyl("a", 0, 500)])], 0, WriteOptions()) == ""
