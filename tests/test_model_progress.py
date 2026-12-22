"""The optional ``progress`` callbacks of Stage A and Stage B: real fractions, and they change no result."""

import numpy as np
import pytest

from kugiri.align import nextfire as nf


def local_model(x):  # strictly local "model": frame j depends only on samples [320 j, 320 j + 400)
    n = (len(x) - 400) // 320 + 1
    return np.stack([x[j * 320: j * 320 + 400].reshape(4, 100).mean(1) for j in range(n)]).astype(np.float32)


def test_stage_a_reports_the_share_of_the_audio_per_window_and_changes_nothing():
    wav = np.random.default_rng(0).standard_normal(16000 * 30).astype(np.float32)
    seen = []
    with_cb = nf.emit_chunked(local_model, wav, 8.0, 2.0, progress=seen.append)
    without = nf.emit_chunked(local_model, wav, 8.0, 2.0)
    np.testing.assert_array_equal(with_cb, without)  # bit identical
    assert len(seen) == 5 and seen == sorted(seen) and seen[-1] == 1.0 and 0 < seen[0] < 0.5  # 8 s windows, 6 s apart
    one = []
    nf.emit_chunked(local_model, wav, 0, progress=one.append)  # one pass: nothing in between to report, only the end
    assert one == [1.0]


def test_align_song_hands_the_callback_to_the_emitter_loop(tmp_path):
    import soundfile as sf

    from test_align_nextfire import BLANK, VOCAB, _song

    lines, em = _song()
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(16000 * 4, dtype=np.float32), 16000)

    class Fake:
        device, vocab, blank = "cpu", VOCAB, BLANK

        def __call__(self, w):
            return em

    seen = []
    a, _ = nf.align_song(wav, lines, Fake(), mode="global", progress=seen.append)
    b, _ = nf.align_song(wav, lines, Fake(), mode="global")
    assert seen == [1.0] and [h.start_ms for h in a.hyps] == [h.start_ms for h in b.hyps]


def test_adapter_passes_the_callbacks_on(monkeypatch):
    from kugiri.output import adapter

    got = {}

    def fake_align(wav, lines, emitter, **kw):
        got["a"] = kw["progress"]
        return type("R", (), {"uses_reference_times": False})(), None

    monkeypatch.setattr(nf, "align_song", fake_align)
    cb = lambda f: None  # noqa: E731
    adapter.run_stage_a("x.wav", [], emitter=object(), progress=cb)
    assert got["a"] is cb


def test_stage_b_reports_batches_and_changes_nothing(monkeypatch):
    torch = pytest.importorskip("torch")
    from test_joint import fake_song

    from kugiri.joint import data as D
    from kugiri.joint import infer as I
    from kugiri.joint import train as T
    from kugiri.joint.model import JointModel

    torch.manual_seed(0)
    song = fake_song("p", n=240, seconds=400.0)
    models = [JointModel(len(D.token_table()), n_em=5, n_ssl=16, d=32, heads=2, layers=1, kernel=5).eval() for _ in range(2)]
    n_batches = -(-len(D.infer_items(song)) // 8)
    assert n_batches >= 2
    one, seen = T.predict_song(models[0], song, "cpu", use_ssl=True), []
    two = T.predict_song(models[0], song, "cpu", use_ssl=True, progress=seen.append)
    assert len(seen) == n_batches and seen == sorted(seen) and seen[-1] == 1.0
    for x, y in zip(one, two):
        assert x[0] == y[0] and (x[1] == y[1]).all() and (x[2] == y[2]).all()  # bit identical
    # predict(): the share over all weight sets and passes, ending at 1
    seen = []
    a = I.predict(models, song, "cpu", passes=2, progress=seen.append)
    b = I.predict(models, song, "cpu", passes=2)
    assert len(seen) == 4 * n_batches and seen == sorted(seen) and seen[-1] == 1.0 and 0 < seen[0] < 0.25
    for x, y in zip(a, b):
        assert (x == y).all()
