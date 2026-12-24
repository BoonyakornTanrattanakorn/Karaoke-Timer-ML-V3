"""Joint text + audio boundary model: data, decoding, training step."""

import numpy as np
import pytest

from uika.joint import data as D
from uika.joint import decode as K
from uika.joint import train as T


def fake_song(kid="k", n=30, seconds=40.0, ssl=16, seed=0):
    rng = np.random.default_rng(seed)
    T = int(seconds * 100) // 2 * 2
    ref = np.linspace(1000, seconds * 1000 - 2000, n).round(-1).astype(np.float32)
    end = np.append(ref[1:], ref[-1] + 300)
    mel = np.full((T, 256), 40, np.uint8)
    for t in ref:  # something to see at every onset
        mel[int(t / 10):int(t / 10) + 8] = 150
    line = np.arange(n) // 6
    return D.Song(kid, mel, np.full((T // 2, 5), 60, np.uint8), rng.integers(0, 255, (T // 2, ssl)).astype(np.uint8) if ssl else None,
                  rng.integers(1, 20, (n, D.MAX_TOK)).astype(np.int16), ref + rng.normal(0, 40, n).astype(np.float32),
                  end + 5, np.full(n, 0.6, np.float32), np.zeros(n, bool), line.astype(np.int32),
                  (np.arange(n) % 6).astype(np.int32), ref, end, np.append(line[1:] != line[:-1], True), seconds * 1000)


def logp_at(centres, T=300, sd=2.0):
    t = np.arange(T)[None]
    p = np.exp(-0.5 * ((t - np.asarray(centres)[:, None]) / sd) ** 2) + 1e-9
    return np.log(p / p.sum(1, keepdims=True))


def test_window_median_is_the_centre_of_the_peak():
    c = np.array([50.3, 120.0, 299.0])
    got = K.window_median(logp_at(c), np.rint(c))
    assert np.allclose(got[:2], c[:2], atol=0.05)
    assert 296 < got[2] <= 299.5  # cut off by the end of the audio


def test_order_path_matches_brute_force():
    rng = np.random.default_rng(1)
    lp = rng.normal(size=(3, 12))
    best = max((lp[0, a] + lp[1, b] + lp[2, c], (a, b, c)) for a in range(12) for b in range(a + 2, 12) for c in range(b + 2, 12))
    assert tuple(K.order_path(lp, min_gap=2)) == best[1]


def test_order_path_keeps_order_when_a_later_peak_is_first():
    p = K.order_path(logp_at([100, 60, 140]), min_gap=3)
    assert (np.diff(p) >= 3).all()


def test_order_path_without_room_still_returns_increasing_frames():
    assert (np.diff(K.order_path(np.zeros((10, 12)), min_gap=3)) > 0).all()


def test_decode_line_ends_between_starts():
    s, e = K.decode_line(logp_at([50, 100, 150]), logp_at([90, 170, 180]))
    assert np.allclose(s, [50, 100, 150], atol=0.1)
    assert e[0] == pytest.approx(90, abs=0.1) and e[1] <= s[2] and e[2] == pytest.approx(180, abs=0.1)


def test_least_error_prefers_the_bigger_group_over_the_highest_peak():
    p = np.full(400, 1e-9)
    p[100], p[300:310] = 0.2, 0.08
    assert 300 <= K.least_error(np.log(p), 0) < 310
    assert K.least_error(np.log(p), 350) >= 350


def test_infer_items_cover_every_syllable_once():
    s = fake_song(n=90, seconds=100)
    seen = np.concatenate([it[2][m] for it, m in D.infer_items(s)])
    assert sorted(seen) == list(range(90))
    short = fake_song(n=5, seconds=9)
    assert sum(len(m) for _, m in D.infer_items(short)) == 5


def test_infer_items_read_a_line_off_in_one_chunk():
    s = fake_song(n=90, seconds=100)
    owner = np.zeros(90, int)
    for i, (it, m) in enumerate(D.infer_items(s)):
        owner[it[2][m]] = i
    assert len(set(owner)) > 1
    assert all(len(set(owner[s.line == ln])) == 1 for ln in np.unique(s.line))
    s.line[:] = 0  # one line over the whole song cannot fit: still every syllable once
    assert sorted(np.concatenate([it[2][m] for it, m in D.infer_items(s)])) == list(range(90))


def test_split_line_ends_do_not_pass_the_next_start():
    s = fake_song(n=4, seconds=20)
    s.line[:] = 0
    left = np.stack([logp_at([100, 200], 600), logp_at([150, 580], 600)], 1)
    right = np.stack([logp_at([300, 400], 600), logp_at([350, 450], 600)], 1)
    st, en = T.decode_song(s, [(0, np.array([0, 1]), left), (0, np.array([2, 3]), right)])
    assert st[2] == pytest.approx(3000, abs=2) and en[1] == st[2] and en[3] == pytest.approx(4500, abs=2)


def test_infer_items_with_more_syllables_than_fit(monkeypatch):
    monkeypatch.setattr(D, "MAX_UNITS", 24)
    s = fake_song(n=200, seconds=100)
    seen = np.concatenate([it[2][m] for it, m in D.infer_items(s, hop=600)])
    assert len(set(seen)) == len(seen)


def test_collate_targets_and_padding():
    s = fake_song(seconds=12, n=8)
    b = D.collate([(s, 0, np.arange(8), s.hyp_s, s.hyp_e, s.conf)], True)
    assert b["mel"].shape == (1, D.CHUNK, 256) and b["alen"][0] == s.frames
    assert np.allclose(b["ref"][0, :8, 0], s.ref_s / 10)
    assert b["ok"][0, :8, 0].all() and b["ok"][0, :8, 1].sum() == s.end_ok.sum()
    assert (b["ssl"][0, s.frames // 2:] == 128).all()


def test_perturbed_moves_whole_lines_and_lowers_confidence():
    s = fake_song()
    st, en, cf = D.perturbed(s, np.random.default_rng(0), D.Perturb(line_p=1.0, unit_p=0.0))
    d = st - s.hyp_s
    for ln in range(5):
        x = d[(s.line == ln) & (st > 0)]
        assert np.ptp(x) < 1e-2
    assert (cf <= s.conf).all() and (en >= st - 1e-3).all()


def test_mel_packing_round_trip():
    f = np.random.default_rng(0).uniform(-2, 1.5, (101, 128)).astype(np.float16)
    u = D.pack_mel(f)
    assert u.shape == (50, 256)
    assert np.abs(u.reshape(100, 128) / 64.0 - 2.0 - f[:100]).max() < 0.01


def test_train_step_learns_and_evaluates():
    torch = pytest.importorskip("torch")
    from uika.joint.model import JointModel, boundary_loss

    torch.manual_seed(0)
    songs = [fake_song(str(i), seed=i) for i in range(2)]
    m = JointModel(len(D.token_table()), n_em=5, n_ssl=16, d=32, heads=2, layers=1, kernel=5, drop=0.0)
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    rng, losses = np.random.default_rng(0), []
    for _ in range(12):
        b = D.collate([D.train_item(s, rng, D.Perturb()) for s in songs], True)
        T.augment(b, rng)
        b = T.to_device(b, "cpu")
        lp = m(b)
        ls, le = boundary_loss(lp, b)
        (ls + le).backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(ls))
    assert torch.allclose(lp.exp().sum(-1), torch.ones(lp.shape[:-1]), atol=1e-3)
    assert np.mean(losses[-3:]) < np.mean(losses[:3])
    r, res = T.evaluate(m, songs, "cpu", True, threads=1)
    assert np.isfinite(r["mae"]) and all((np.diff(a[s.line == 0]) >= 0).all() for s, (a, _) in zip(songs, res))


def test_shards_round_trip_and_stream(tmp_path):
    from uika.joint.pack import ShardBatches, load_shard, save_shard, shard_path

    songs = [fake_song(str(i), seed=i, seconds=30) for i in range(4)]
    outs = [tmp_path / "a", tmp_path / "b"]
    save_shard(shard_path(outs, 0), songs[:2])
    save_shard(shard_path(outs, 1), songs[2:])
    back = load_shard(shard_path(outs, 1))
    assert back[0].kid == "2" and np.array_equal(back[0].mel, songs[2].mel)
    it = iter(ShardBatches(outs, 2, use_ssl=True, pert=D.Perturb(), threads=1, pool_songs=4, exclude={"0"}))
    for _ in range(5):
        b = next(it)
        assert b["mel"].shape[0] == 2 and b["ok"].any()


def test_p_off_is_the_mass_outside_the_window():
    from uika.joint.train import p_off

    s = fake_song(n=2, seconds=30)
    lp = np.full((2, 2, D.CHUNK), -30.0)
    lp[0, 0, 100], lp[0, 0, 500] = np.log(0.7), np.log(0.3)
    lp[1, 0, 200] = 0.0
    p = p_off(s, [(0, np.arange(2), lp)], np.array([1000.0, 2010.0]))
    assert p == pytest.approx([0.3, 0.0], abs=1e-6)


def test_export_refine_and_flags(tmp_path):
    torch = pytest.importorskip("torch")
    from uika.align.common import AlignResult, LineInfo, SylHyp
    from uika.joint import infer as I
    from uika.joint.model import JointModel
    from uika.types import Line, Syllable

    m = JointModel(len(D.token_table()), n_em=5, d=32, heads=2, layers=1, kernel=5)
    torch.save({"state": m.state_dict(), "cfg": m.cfg}, tmp_path / "a.pt")
    I.export([tmp_path / "a.pt", tmp_path / "a.pt"], tmp_path / "x.pt", {"passes": 2})
    models, ck = I.load_model(tmp_path / "x.pt", "cpu")
    assert I.is_joint_checkpoint(ck) and len(models) == 2
    lines = [Line(i, 0, 0, "", "", [Syllable("ka ", 0, 0), Syllable("ra", 0, 0)]) for i in range(2)]
    res = AlignResult(hyps=[SylHyp(i, j, "ka", 1000 + 900 * i + 400 * j, 1300 + 900 * i + 400 * j, False, 0.5) for i in range(2) for j in range(2)],
                      line_info=[LineInfo(i, 0.5) for i in range(2)], audio_dur_s=8.0)
    out = I.refine(models, ck, lines, res, np.log(np.full((400, 5), 0.2)), np.zeros((1600, 128)), None, "cpu")
    assert len(out.hyps) == 4 and all(h.end_ms >= h.start_ms for h in out.hyps)
    assert out.hyps[1].start_ms >= out.hyps[0].start_ms and all(0 <= li.score <= 1 for li in out.line_info)
    hi = I.apply_result(res, np.zeros(4), np.ones(4), np.array([0.0, 0.05, 0.0, 0.9]))
    assert [h.flagged for h in hi.hyps] == [False, False, False, True] and [li.flagged for li in hi.line_info] == [False, True]


def test_song_features_reuse_what_the_emitter_kept():
    torch = pytest.importorskip("torch")
    from uika.joint import ssl as S

    rng = np.random.default_rng(0)
    pca = {k: v for i in S.LAYERS for k, v in ((f"mean_{i}", np.zeros(8, np.float32)), (f"proj_{i}", rng.normal(size=(8, S.DIM)).astype(np.float32)))}

    class Emitter:
        device, half, calls = "cpu", False, 0
        kept = (16000, [torch.ones(50, 8) for _ in S.LAYERS])

        def take_kept(self):
            k, self.kept = self.kept, None
            return k

    e = Emitter()
    f = S.song_features(e, np.zeros(16000, np.float32), pca)
    assert f.shape == (50, S.DIM * len(S.LAYERS)) and f.dtype == np.uint8 and e.kept is None
    want = np.clip(pca["proj_6"].sum(0), -5.1, 5.08)
    assert np.abs(S.decode(f)[0, : S.DIM] - want).max() < 0.021


def test_mean_of_runs_that_cut_the_song_differently():
    from uika.joint import infer as I

    a = np.log(np.full((1, 2, 10), 0.1, np.float32))
    b = np.full((1, 2, 20), -30.0, np.float32)
    b[:, :, 13] = 0.0  # sure of frame 13 of its chunk, which starts 8 frames earlier
    f0, u, lp = I.mean_prob([[(8, np.array([0]), a)], [(0, np.array([0]), b)]])[0]
    p = np.exp(lp)
    assert f0 == 8 and np.allclose(p.sum(-1), 1) and np.allclose(p[0, :, 5], 0.55) and np.allclose(p[0, :, 4], 0.05)


@pytest.mark.parametrize("seconds,n", [(12.0, 12), (130.0, 150)])
def test_mean_of_four_runs(seconds, n):
    torch = pytest.importorskip("torch")
    from uika.joint import infer as I
    from uika.joint.model import JointModel

    torch.manual_seed(0)
    s = fake_song(n=n, seconds=seconds)
    m = JointModel(len(D.token_table()), n_em=5, n_ssl=16, d=32, heads=2, layers=1, kernel=5).eval()
    for chunk in (D.CHUNK, 2 * D.CHUNK):  # every syllable once, whatever the length
        got = np.concatenate([it[2][mine] for it, mine in D.infer_items(s, chunk=chunk)])
        assert sorted(got) == list(range(n))
    seen = []
    st, en, bad = I.predict_as_set([m], s, "cpu", {}, seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len(st) == n and np.isfinite(st).all() and np.isfinite(en).all() and ((bad >= 0) & (bad <= 1)).all()
    # the same weights twice are the same model; other weights share the runs; three are refused
    other = JointModel(len(D.token_table()), n_em=5, n_ssl=16, d=32, heads=2, layers=1, kernel=5).eval()
    assert np.allclose(I.predict_mean([m, m], s, "cpu")[0], st)
    assert not np.allclose(I.predict_mean([m, other], s, "cpu")[2], bad)
    with pytest.raises(ValueError):
        I.predict_mean([m, m, m], s, "cpu")
    assert np.allclose(I.predict_as_set([m], s, "cpu", {"doubt_power": 2})[2], bad**2)
    one, _, _ = I.predict_as_set([m], s, "cpu", {"passes": 1})  # a file that names its passes is run as before
    assert (one == I.predict([m], s, "cpu")[0]).all()
