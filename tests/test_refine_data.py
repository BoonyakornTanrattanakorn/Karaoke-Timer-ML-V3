"""Stage B (kugiri.refine): classes, windows, features. Synthetic data only."""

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


def test_token_classes():
    assert C.onset_class("a") == "V" and C.onset_class("ka") == "K" and C.onset_class("kya") == "K"
    assert C.onset_class("shi") == "S" and C.onset_class("tsu") == "T" and C.onset_class("chi") == "T"
    assert C.onset_class("ji") == "Z" and C.onset_class("N") == "N" and C.onset_class("Q") == "Q"
    assert C.onset_class("na") == "NA" and C.onset_class("fu") == "H" and C.onset_class("") == "U"
    assert C.nucleus_class("ka") == "a" and C.nucleus_class("kyo") == "o" and C.nucleus_class("N") == "N"


def test_unit_structure_matches_metrics():
    song, lines, res = make_song(1)
    st = C.unit_structure(lines)
    ref = units_from_lines(lines)
    assert len(st) == len(ref) == len(res.hyps)
    assert np.array_equal(st.ref_start, [u.start_ms for u in ref])
    assert np.array_equal(st.ref_end, [u.end_ms for u in ref])
    assert np.array_equal(st.end_kind > 0, offset_scored_mask(ref))  # exactly the offset-scored units
    assert (st.end_kind == 2).sum() == len(lines)  # one line end per line
    assert (st.end_kind == 1).sum() == len(lines)  # one pre-gap end per line (gap in the middle)
    assert st.cls.shape == (len(ref), C.N_FIELDS)
    # first unit of a line has START as its previous context, the unit before a gap sees GAP next
    first = np.flatnonzero(st.first_in_line)
    assert (st.cls[first, 2] == C.CLS["START"]).all()
    assert (st.cls[st.end_kind == 1, 3] == C.CLS["GAP"]).all()
    assert (st.cls[st.end_kind == 2, 3] == C.CLS["NONE"]).all()


def test_mora_conditioning_of_real_romaji_line():
    lines = parse_ass_text(ASS).lines
    st = C.unit_structure(lines)
    # line 1: ka ra | gap | o  -> ra is followed by a pause, o ends the line; line 2: ta ke
    assert len(st) == 5 and list(st.end_kind) == [0, 1, 2, 0, 2]
    assert st.cls[0, 0] == C.CLS["K"]  # "ka"
    assert st.cls[0, 1] == C.CLS["a"]


# ------------------------------------------------------------------ dataset / windows


def test_boundary_table_and_targets():
    song, lines, res = make_song(2)
    n_units = len(res.hyps)
    assert len(song) == n_units + (song.st.end_kind > 0).sum()
    assert (song.b_kind == 0).sum() == n_units
    c, t = song.centers(), song.targets()
    for b in range(len(song)):
        assert c[b] == song.center(b) and t[b] == song.target(b)
    on = song.b_kind == 0
    assert np.array_equal(t[on], song.st.ref_start)
    assert np.array_equal(c[on], song.hyp_start)


def test_window_shapes_bumps_label_and_padding():
    song, _, _ = make_song(3)
    K = 32
    b = 5
    sig, cls, kind, scal, c5, label, valid, own, tgt = D.make_window(song, b, K)
    L = 2 * K + 1
    n_mel = 128
    V = song.emis.shape[1]
    assert sig.shape == (n_mel + V + D.N_BUMPS + 1, L)
    assert c5 % 5 == 0 and abs(c5 - own) <= 2.5
    bump_own = sig[n_mel + V + 2]
    assert bump_own.argmax() == K  # no shift: own Stage A time sits in the window centre
    # shifting the window moves the bump the opposite way, bin for bin
    sig2 = D.make_window(song, b, K, shift_ms=50.0)[0]
    assert sig2[n_mel + V + 2].argmax() == K - 10
    # label is a normalised peak at the target bin
    assert valid and abs(label.sum() - 1) < 1e-5
    assert abs(label.argmax() - ((tgt - c5) / 5 + K)) <= 0.5
    # target outside the window -> invalid, zero label
    far = D.make_window(song, b, 4)  # +-20 ms window
    if abs(tgt - far[4]) > 20:
        assert not far[6] and far[5].sum() == 0
    # padding before the song start: valid channel 0 and pad value in mel
    s0 = D.make_window(song, 0, K, shift_ms=-song.hyp_start[0] - 5)[0]
    assert s0[-1, 0] == 0.0 and s0[-1, -1] == 1.0


def test_mel_window_content_matches_features():
    song, _, _ = make_song(4)
    K = 20
    sig, *_rest = D.make_window(song, 7, K)
    c5 = _rest[3]
    f0 = int(c5 // 5) - K
    np.testing.assert_allclose(sig[:128, 0], np.asarray(song.feats[0][f0], dtype=np.float32), atol=1e-3)


def test_iter_batches_prefetch_matches_inline_and_covers_all():
    songs = [make_song(i, kid=f"s{i}")[0] for i in range(2)]
    items = D.all_items(songs)
    a = list(D.iter_batches(songs, items, 16, 16, prefetch=0))
    b = list(D.iter_batches(songs, items, 16, 16, prefetch=3))
    assert sum(len(x.center) for x in a) == len(items)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.sig, y.sig)
        assert x.ref == y.ref


def test_jitter_keeps_target_inside_window_and_is_seeded():
    song, _, _ = make_song(5)
    items = [(song, b) for b in range(len(song))]
    r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
    b1 = D.make_batch(items, 32, jitter_ms=100, rng=r1)
    b2 = D.make_batch(items, 32, jitter_ms=100, rng=r2)
    np.testing.assert_array_equal(b1.center, b2.center)
    assert b1.valid.all() and (b1.center != b1.own).any()


def test_coverage():
    song, _, _ = make_song(6, sd_ms=10)
    cov = D.coverage([song], 320)
    assert cov["onset"] == 1.0
    assert D.coverage([song], 20)["onset"] < 1.0


# ------------------------------------------------------------------ model / decode


def test_log_mel_shape_and_time_alignment():
    sr = F.SR
    wav = np.zeros(sr, dtype=np.float32)  # 1 s of silence + a burst at 0.5 s
    rng = np.random.default_rng(0)
    wav[sr // 2: sr // 2 + 480] = rng.normal(0, 0.5, 480)
    f = F.log_mel(wav)
    assert f.shape == (sr // F.HOP + 1, F.N_FEAT)
    energy = f[:, 64:].mean(axis=1)
    peak = int(energy.argmax())
    assert abs(peak * 5 - 500) <= 20  # frame j is centred at 5*j ms


def test_build_and_cache_features(tmp_path):
    wav = tmp_path / "a.flac"
    sf.write(wav, np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32), 16000)
    out = F.build_features(wav, tmp_path / "f" / "x.npy")
    a = np.load(out)
    assert a.dtype == np.float16 and a.shape[1] == F.N_FEAT and abs(a.shape[0] - 201) <= 1
    assert F.build_features(wav, out) == out  # cached
    assert F.ensure_features("nope", "mix", feats_dir=tmp_path / "f", audio_dir=tmp_path) is None


# ------------------------------------------------------------------ training


def test_perturbed_own_time_moves_window_and_bump():
    song, _, _ = make_song(10)
    b = 4
    t = song.target(b)
    batch = D.make_batch([(song, b)], 32, rng=np.random.default_rng(0), perturb_p=1.0, perturb_ms=30.0)
    assert batch.own[0] != song.center(b)
    assert abs(batch.own[0] - t) < 150  # reference + small noise
    assert abs(batch.center[0] - batch.own[0]) <= 2.5  # window centred on the pretend-Stage A time
    n_mel, V = 128, song.emis.shape[1]
    assert batch.sig[0, n_mel + V + 2].argmax() == 32  # own bump in the centre
    # other edge of the syllable keeps its real Stage A time
    assert batch.valid[0]
    none = D.make_batch([(song, b)], 32, rng=np.random.default_rng(0), perturb_p=0.0)
    assert none.own[0] == song.center(b)
