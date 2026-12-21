"""Stage B (kugiri.refine): network, decoding, post-processing, training. Synthetic data only."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from refine_synth import make_song  # noqa: E402
from test_eval_run import ASS, KID, make_base  # noqa: E402

from kugiri.align.common import AlignResult, SylHyp, load_result, save_result  # noqa: E402
from kugiri.data.ass import parse_ass_text  # noqa: E402
from kugiri.eval.metrics import offset_scored_mask, units_from_lines  # noqa: E402
from kugiri.refine import classes as C  # noqa: E402
from kugiri.refine import dataset as D  # noqa: E402
from kugiri.refine import features as F  # noqa: E402
from kugiri.refine import infer as I  # noqa: E402
from kugiri.refine import report as RP  # noqa: E402
from kugiri.refine.model import Refiner, decode_offsets  # noqa: E402
from kugiri.refine.train import TrainConfig, train_model, val_errors  # noqa: E402


def test_model_forward_and_decode():
    m = Refiner(c_sig=128 + 6 + D.N_BUMPS + 1, win_bins=65, d=32)
    b = D.make_batch([(make_song(7)[0], j) for j in range(4)], 32)
    out = m(torch.from_numpy(b.sig), torch.from_numpy(b.cls), torch.from_numpy(b.kind), torch.from_numpy(b.scal))
    assert out.shape == (4, 65)
    for mode in ("argmax", "mean", "median"):
        assert decode_offsets(out, mode).shape == (4,)


def test_decode_modes_on_known_distributions():
    L, K = 21, 10
    lg = torch.full((1, L), -30.0)
    lg[0, K + 3] = 10.0
    assert decode_offsets(lg, "argmax").item() == 3
    assert abs(decode_offsets(lg, "mean").item() - 3) < 1e-3
    assert abs(decode_offsets(lg, "median").item() - 3) < 0.5
    # bimodal 50/50: median sits between the modes, argmax picks one, q<0.5 leans early
    lg2 = torch.full((1, L), -30.0)
    lg2[0, K - 4] = 0.0
    lg2[0, K + 4] = 0.0
    lo = decode_offsets(lg2, "median", 0.25).item()
    hi = decode_offsets(lg2, "median", 0.75).item()
    assert lo < -3 and hi > 3
    with pytest.raises(ValueError):
        decode_offsets(lg, "nope")


# ------------------------------------------------------------------ post-processing / baseline


def test_isotonic_increasing():
    y = np.array([0, 10, 5, 20, 19, 30], dtype=float)
    z = I.isotonic_increasing(y)
    assert (np.diff(z) >= 0).all() and abs(z.sum() - y.sum()) < 1e-9
    np.testing.assert_allclose(z, [0, 7.5, 7.5, 19.5, 19.5, 30])
    assert I.isotonic_increasing(np.zeros(0)).size == 0
    # a single late outlier does not drag the following (correct) values
    w = I.isotonic_increasing(np.array([0, 100, 200, 800, 400, 500, 600, 700], dtype=float))
    assert w[-1] == 700 and w[1] == 100


def test_bias_fit_and_apply_is_exact_on_constant_offset():
    song, lines, res = make_song(8, sd_ms=0)
    shifted = song.with_times(song.st.ref_start + 40.0, song.st.ref_end - 70.0)
    bias = I.fit_bias([shifted])
    assert bias["onset"] == -40 and bias["end_line"] == 70 and bias["end_gap"] == 70
    start, end = I.apply_bias(shifted, bias)
    np.testing.assert_allclose(start, song.st.ref_start)
    sc = song.st.end_kind > 0
    np.testing.assert_allclose(end[sc], song.st.ref_end[sc])


def test_boundaries_to_times_enforces_order_and_keeps_scored_end_after_start():
    song, _, _ = make_song(9, sd_ms=0)
    pred = song.centers().copy()
    first_on = np.flatnonzero(song.b_kind == 0)[3]
    pred[first_on] += 5000  # wild outlier
    start, end = I.boundaries_to_times(song, pred)
    assert (np.diff(start) >= 0).all() and (end >= start).all()
    # unscored ends follow the next start inside a line
    k = int(np.flatnonzero(song.st.end_kind == 0)[0])
    assert end[k] == start[k + 1]


# ------------------------------------------------------------------ features


def test_training_learns_to_beat_stage_a_on_synthetic_data(tmp_path):
    tr = [make_song(s, kid=f"s{s}", n_lines=8)[0] for s in range(8)]
    va = [make_song(100 + s, kid=f"v{s}", n_lines=8)[0] for s in range(2)]
    cfg = TrainConfig(half_ms=160, epochs=4, batch_size=64, d_model=32, jitter_ms=60, patience=10)
    out = train_model(tr, va, cfg, tmp_path / "m", "cpu", log=lambda *_: None)
    assert (tmp_path / "m" / "model.pt").exists() and (tmp_path / "m" / "bias.json").exists()
    log = json.loads((tmp_path / "m" / "train_log.json").read_text())
    assert len(log["history"]) == 4
    h = out["history"][-1]
    assert h["b_onset_mae"] < 0.5 * h["a_onset_mae"]
    assert h["b_end_mae"] < 0.5 * h["a_end_mae"]
    model, ck = I.load_model(tmp_path / "m" / "model.pt", "cpu")
    assert ck["decode"] == "median" and model.win_bins == 65
    e = val_errors(model, va, "cpu", "median")
    assert e["b_onset_mae"] == pytest.approx(h["b_onset_mae"], abs=1e-6)


# ------------------------------------------------------------------ end to end: Stage A run -> refined run


def test_tune_inference_picks_a_valid_setting(tmp_path):
    from kugiri.refine.train import tune_inference

    tr = [make_song(s, kid=f"s{s}", n_lines=6)[0] for s in range(4)]
    va = [make_song(50, kid="v", n_lines=6)[0]]
    cfg = TrainConfig(half_ms=160, epochs=2, batch_size=64, d_model=32, patience=5)
    train_model(tr, va, cfg, tmp_path, "cpu", log=lambda *_: None)
    model, _ = I.load_model(tmp_path / "model.pt", "cpu")
    t = tune_inference(model, va, "cpu", log=lambda *_: None)
    assert t["decode"] in ("median", "mean", "argmax") and t["iters"] in (1, 2) and len(t["table"]) == 12
