"""The second try with the voice alone: which lines change, and what happens when it fails. The models are fakes."""

import types

import numpy as np
import pytest
import torch

from kugiri.align.common import AlignResult, LineInfo, SylHyp
from kugiri.app.errors import Cancelled
from kugiri.output import adapter, vocals
from kugiri.output import second_try as ST
from kugiri.output import time_song as TS


def result(starts, scores):
    """Two syllables per line."""
    hyps = [SylHyp(i, k, "ka", s + 200 * k, s + 200 * k + 200, False, 0.9, "") for i, s in enumerate(starts) for k in range(2)]
    infos = [LineInfo(line_id=i, score=x, flagged=x > 0.3) for i, x in enumerate(scores)]
    return AlignResult(kid="x", mode="robust", audio_source="mix", audio_dur_s=60.0, hyps=hyps, line_info=infos)


def starts(res):
    return [h.start_ms for h in res.hyps[::2]]


def test_only_songs_with_enough_doubted_lines_get_a_second_try():
    assert ST.worth_it(result([0] * 20, [0.31] + [0.0] * 19)) and not ST.worth_it(result([0] * 20, [0.3] * 20))
    assert not ST.worth_it(result([0] * 30, [0.9] + [0.0] * 29))
    assert not ST.worth_it(result([], []))


def test_blend_keeps_the_length_of_the_mix():
    mix, voice = np.zeros((5, 2), np.float32), np.arange(6, dtype=np.float32).reshape(3, 2)
    half = ST.blend(mix, voice, 0.5)
    assert half.shape == (5, 2) and half.dtype == np.float32 and half[1].tolist() == [1.0, 1.5]
    assert half[4].tolist() == half[2].tolist()
    assert np.array_equal(ST.blend(mix, np.ones((9, 2)), 1.0), np.ones((5, 2)))


def test_every_doubted_line_gets_the_surest_answer_and_the_others_stay():
    first = result([1000, 2000, 3000, 4000], [0.04, 0.5, 0.5, 0.5])
    tries = [result([1100, 2100, 3100, 4100], [0.0, 0.2, 0.4, 0.6]), result([1200, 2200, 3200, 4200], [0.0, 0.3, 0.1, 0.5])]
    out, used = ST.merge(first, tries)
    assert starts(out) == [1000, 2100, 3200, 4000] and used == {1: 0, 2: 1}  # equal doubt: the first answer stays
    assert [li.score for li in out.line_info] == [0.04, 0.2, 0.1, 0.5]
    assert [h.line_id for h in out.hyps] == [h.line_id for h in first.hyps]


# ------------------------------------------------------------------ in the pipeline

LYRICS = ["ka ka", "ka ka", "ka ka"]


@pytest.fixture
def pipe(monkeypatch, tmp_path):
    """time_song with fakes: the first answer doubts line 1; the voice alone puts everything 500 ms later."""
    heard = []
    emitter = types.SimpleNamespace(device="cpu", vocab={"k": 1}, keep=lambda x: None)
    rough = result([1000, 5000, 9000], [0.1] * 3)
    sa = adapter.StageAOutput(rough, np.zeros((5, 3)), 0, emitter, np.zeros((5, 3)), None)

    def refine(path, wav, lines, a, *, device=None, loaded=None, progress=None, **kw):
        later = a.result is not rough
        return result(starts(a.result), [0.0, 0.02 if later else 0.8, 0.0])

    monkeypatch.setattr(adapter, "decode_audio", lambda *a, **k: tmp_path / "a.wav")
    monkeypatch.setattr(adapter, "run_stage_a", lambda *a, **k: sa)
    monkeypatch.setattr(adapter, "refine_hypotheses", refine)
    monkeypatch.setattr(ST, "listen_to_voice", lambda *a: heard.append(a) or np.zeros((5, 3)))
    monkeypatch.setattr("kugiri.align.robust.align_lines_robust", lambda *a, **k: result([1500, 5500, 9500], [0.1] * 3))
    song = tmp_path / "s.mp3"
    song.write_bytes(b"x")

    def run(**kw):
        return TS.time_song(song, LYRICS, refine_model=tmp_path / "m.pt", device="cpu", log=lambda t: None, **kw)

    return types.SimpleNamespace(run=run, heard=heard, sa=sa)


def test_the_doubted_line_is_replaced_and_the_rough_times_go_with_it(pipe):
    seen = []
    song = pipe.run(vocals_model="v.ckpt", progress=lambda which, f: seen.append((which, f)))
    assert starts(song.final) == [1000, 5500, 9000] and not song.notes and song.seconds["second_try_s"] >= 0
    assert starts(song.inputs.result) == [1000, 5500, 9000]  # what "Fix lines" starts from
    assert song.inputs.emission is pipe.sa.emission  # still the full mix
    f = [f for w, f in seen if w == "second_try"]
    assert f == sorted(f) and f[-1] == pytest.approx(1.0)


def test_without_the_separator_or_without_doubt_nothing_more_is_done(pipe, monkeypatch):
    assert starts(pipe.run().final) == [1000, 5000, 9000]
    monkeypatch.setattr(ST, "SONG_DOUBT", 0.9)
    assert "second_try_s" not in pipe.run(vocals_model="v.ckpt").seconds
    assert pipe.heard == []


def test_a_failure_keeps_the_first_answer_and_cancel_goes_through(pipe, monkeypatch):
    def fail(e):
        def f(*a):
            raise e
        monkeypatch.setattr(ST, "listen_to_voice", f)

    fail(RuntimeError("CUDA out of memory"))
    song = pipe.run(vocals_model="v.ckpt")
    assert starts(song.final) == [1000, 5000, 9000] and song.refined and song.notes[0].startswith("Second try failed (RuntimeError")
    fail(Cancelled())
    with pytest.raises(Cancelled):
        pipe.run(vocals_model="v.ckpt")


# ------------------------------------------------------------------ the separator

def test_windows_cover_the_whole_song():
    c = vocals.CHUNK
    assert vocals.chunk_starts(100, c) == [0] and vocals.chunk_starts(c, c) == [0]
    assert vocals.chunk_starts(2 * c + 7, c) == [0, c, c + 7]


class Same:
    """A network that returns the whole hops of its input."""

    window = torch.zeros(1)

    def __call__(self, x):
        return x[:, : x.shape[1] // vocals.HOP * vocals.HOP]


@pytest.mark.parametrize("n", [0, 100, 50_000, vocals.CHUNK * 2 + 12_345])
def test_the_windows_are_put_together_at_the_right_place(n):
    x = np.sin(np.arange(n, dtype=np.float32) / 50) * 0.5
    done = []
    y = vocals.separate(Same(), x, done.append)
    k = max(0, n - vocals.HOP)
    assert len(y) == n and np.allclose(y[:k], x[:k], atol=1e-6)
    assert not n or done[-1] == 1.0


def test_network_shapes_and_weight_names(monkeypatch):
    monkeypatch.setattr(vocals, "DEPTH", 1)
    for k, v in {"DIM": 16, "HEADS": 2, "HEAD_DIM": 8}.items():
        monkeypatch.setattr(vocals, k, v)
    torch.manual_seed(0)
    net = vocals.MelBandRoformer().eval()
    with torch.inference_mode():
        y = net(torch.randn(2, vocals.HOP * 20 + 5))
    assert y.shape == (2, vocals.HOP * 20) and torch.isfinite(y).all()
    names = set(net.state_dict())
    assert "layers.0.1.layers.0.0.rotary_embed.freqs" in names and "mask_estimators.0.to_freqs.59.0.4.bias" in names
    assert not any(n.startswith(("where", "shared", "window")) for n in names)
    on = vocals.mel_bands()
    assert on.shape == (60, 1025) and on.any(0).all()
