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
from kugiri.refine.dataset import N_SCALARS  # noqa: E402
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


# ------------------------------------------------------------------ v1: asymmetric window, end head, no hint


def test_asymmetric_model_decodes_relative_to_the_centre_bin():
    m = Refiner(c_sig=20, win_bins=41, d=16, n_left=10)
    assert m.n_left == 10 and m.cfg["n_left"] == 10
    x = torch.randn(2, 20, 41)
    out = m(x, torch.zeros(2, 5, dtype=torch.long), torch.zeros(2, dtype=torch.long), torch.zeros(2, N_SCALARS))
    assert out.shape == (2, 41)
    logits = torch.full((1, 41), -20.0)
    logits[0, 25] = 20.0  # 15 bins after the centre bin (index 10)
    assert float(decode_offsets(logits, "argmax", n_left=10)) == 15
    assert abs(float(decode_offsets(logits, "median", n_left=10)) - 15) < 0.51
    # default (symmetric) unchanged: centre bin = (L-1)/2
    assert float(decode_offsets(logits, "argmax")) == 5
    # v0 checkpoints carry no n_left: the model falls back to the symmetric window
    old_cfg = {k: v for k, v in m.cfg.items() if k != "n_left"}
    assert Refiner(**old_cfg).n_left == 20


def test_predict_boundaries_only_fills_the_models_kinds():
    song, _, _ = make_song(11, gap_hint=False)
    m = Refiner(c_sig=128 + 6 + D.N_BUMPS + 1, win_bins=41, d=16, n_left=10)
    m.kinds = (2,)
    pred = I.predict_boundaries(m, song, "cpu")
    assert np.isfinite(pred[song.b_kind == 2]).all()
    assert np.isnan(pred[song.b_kind != 2]).all()


def test_boundaries_to_times_unpredicted_ends_keep_stage_a_and_inner_clip():
    song, _, _ = make_song(12, sd_ms=0, gap_hint=False)
    pred = np.full(len(song), np.nan)
    on = song.b_kind == 0
    pred[on] = song.hyp_start[song.b_unit[on]] + 30.0  # onsets all moved 30 ms late
    start, end = I.boundaries_to_times(song, pred, monotone=False)
    np.testing.assert_allclose(start, song.hyp_start + 30.0)
    st = song.st
    inner = np.flatnonzero(st.end_kind == 1)
    # unpredicted end = Stage A end moved with its start, but never past the next start of its line
    for k in inner:
        nxt_same = k + 1 < len(st) and st.line_pos[k + 1] == st.line_pos[k]
        exp = song.hyp_end[k] + 30.0
        if nxt_same:
            exp = min(exp, start[k + 1])
        assert end[k] == pytest.approx(max(exp, start[k]))
    # a predicted inner end past the next start is clipped to it; a line end is clipped only on request
    pred2 = pred.copy()
    k = int(inner[0])
    bi = int(np.flatnonzero((song.b_kind == 1) & (song.b_unit == k))[0])
    pred2[bi] = start[k] + 10_000
    _, end2 = I.boundaries_to_times(song, pred2, monotone=False)
    if k + 1 < len(st) and st.line_pos[k + 1] == st.line_pos[k]:
        assert end2[k] == start[k + 1]
    kl = int(np.flatnonzero(st.end_kind == 2)[0])
    bl = int(np.flatnonzero((song.b_kind == 2) & (song.b_unit == kl))[0])
    pred3 = pred.copy()
    pred3[bl] = start[kl + 1] + 900.0
    _, e_free = I.boundaries_to_times(song, pred3, monotone=False)
    _, e_clip = I.boundaries_to_times(song, pred3, monotone=False, line_clip_ms=200.0)
    assert e_free[kl] == pytest.approx(start[kl + 1] + 900.0) and e_clip[kl] == pytest.approx(start[kl + 1] + 200.0)
    _, e_snap = I.boundaries_to_times(song, pred3, monotone=False, line_clip_ms=0.0)
    assert e_snap[kl] == pytest.approx(start[kl + 1])


def test_end_model_training_beats_stage_a_line_ends_and_tunes(tmp_path):
    from kugiri.refine.train import tune_end

    tr = [make_song(s, kid=f"s{s}", n_lines=8, gap_hint=False)[0] for s in range(8)]
    va = [make_song(100 + s, kid=f"v{s}", n_lines=8, gap_hint=False)[0] for s in range(2)]
    cfg = TrainConfig(half_ms=160, left_ms=100, right_ms=300, epochs=4, batch_size=64, d_model=32, jitter_ms=60,
                      patience=10, kinds=(1, 2), gap_hint=False)
    out = train_model(tr, va, cfg, tmp_path, "cpu", log=lambda *_: None, prefix="end_")
    assert (tmp_path / "end_model.pt").exists() and (tmp_path / "end_train_log.json").exists()
    h = out["history"][-1]
    assert np.isnan(h["b_onset_mae"])  # an end model has no onsets
    assert h["b_end_mae"] < 0.7 * h["a_end_mae"]
    model, ck = I.load_model(tmp_path / "end_model.pt", "cpu")
    assert model.kinds == (1, 2) and model.n_left == 20 and model.win_bins == 81
    assert ck["train_cfg"]["gap_hint"] is False and I.ck_gap_hint(ck) is False
    t = tune_end(model, va, "cpu", log=lambda *_: None)
    assert t["q"] in (0.4, 0.5, 0.6) and len(t["table"]) == 15
    assert t["line_clip_ms"] in (None, 0.0, 250.0, 500.0, 1000.0)


def test_refine_song_with_end_model_uses_it_for_its_kinds():
    song, _, _ = make_song(13, sd_ms=0, gap_hint=False)
    on_m = Refiner(c_sig=128 + 6 + D.N_BUMPS + 1, win_bins=41, d=16)
    on_m.kinds = (0,)
    end_m = Refiner(c_sig=128 + 6 + D.N_BUMPS + 1, win_bins=61, d=16, n_left=10)
    end_m.kinds = (1, 2)
    start, end = I.refine_song(on_m, song, "cpu", end_model=end_m)
    assert len(start) == len(end) == len(song.st) and (end >= start).all()
    base_start, _ = I.refine_song(on_m, song, "cpu")
    np.testing.assert_allclose(start, base_start)  # the end model does not touch onsets


def test_seed_ensemble_averages_distributions_and_roundtrips(tmp_path):
    from kugiri.refine.model import Ensemble

    tr = [make_song(s, kid=f"s{s}", n_lines=6, gap_hint=False)[0] for s in range(4)]
    va = [make_song(60, kid="v", n_lines=6, gap_hint=False)[0]]
    paths = []
    for seed in (0, 1):
        cfg = TrainConfig(half_ms=160, epochs=2, batch_size=64, d_model=32, seed=seed, patience=5, gap_hint=False)
        train_model(tr, va, cfg, tmp_path / f"s{seed}", "cpu", log=lambda *_: None)
        paths.append(tmp_path / f"s{seed}" / "model.pt")
    out = I.merge_checkpoints(paths, tmp_path / "ens.pt")
    ens, ck = I.load_model(out, "cpu")
    assert isinstance(ens, Ensemble) and len(ens.members) == 2 and ck["seeds"] == [0, 1]
    assert ens.win_bins == 65 and ens.n_left == 32 and ens.kinds == (0, 1, 2)
    m0, _ = I.load_model(paths[0], "cpu")
    m1, _ = I.load_model(paths[1], "cpu")
    b = D.make_batch([(va[0], j) for j in range(6)], 32)
    args = [torch.from_numpy(x) for x in (b.sig, b.cls, b.kind, b.scal)]
    with torch.no_grad():
        p = torch.softmax(ens(*args), dim=1)
        ref = 0.5 * (torch.softmax(m0(*args), dim=1) + torch.softmax(m1(*args), dim=1))
    torch.testing.assert_close(p, ref, atol=1e-5, rtol=1e-4)
    pred = I.predict_boundaries(ens, va[0], "cpu")
    assert np.isfinite(pred).all()
    # members must agree on the configuration
    cfg = TrainConfig(half_ms=80, epochs=1, batch_size=64, d_model=32, patience=5)
    train_model(tr, va, cfg, tmp_path / "other", "cpu", log=lambda *_: None)
    with pytest.raises(ValueError):
        I.merge_checkpoints([paths[0], tmp_path / "other" / "model.pt"], tmp_path / "bad.pt")
