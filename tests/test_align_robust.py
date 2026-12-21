"""Tests for the robust Stage A (kugiri.align.robust / flags / calibrate): synthetic emissions only."""

import json

import numpy as np
import pytest

from kugiri.align import calibrate, flags
from kugiri.align import nextfire as nf
from kugiri.align import robust as rb
from kugiri.align.common import AlignResult, LineInfo, SylHyp, load_result, save_result
from test_align_nextfire import BLANK, VOCAB, make_line, synth_emission


def run_robust(lines, em, dur=4.0, **cfg):
    res = rb.align_lines_robust(lines, em, VOCAB, BLANK, audio_dur_s=dur, cfg=rb.RobustConfig(use_model=False, **cfg))
    assert not res.failed, res.error
    return res


def test_aug_emission_penalises_blank_and_adds_absorber_column():
    em = synth_emission(10, {})
    aug = rb.aug_emission(em, BLANK, 0.25)
    assert aug.shape == (10, em.shape[1] + 1)
    np.testing.assert_allclose(aug[:, BLANK], em[:, BLANK] - 0.25)
    np.testing.assert_allclose(aug[:, -1], em[:, BLANK])  # between-line blank: the original blank score
    np.testing.assert_array_equal(aug[:, 1:-1][:, : em.shape[1] - 2], em[:, 1:-1][:, : em.shape[1] - 2])


def test_forced_matches_plain_ctc_when_the_audio_is_clear():
    em = synth_emission(60, {5: "k", 10: "a", 30: "r", 35: "a"})
    ids = [VOCAB[c] for c in "kara"]
    spans, ll = rb.forced(rb.aug_emission(em, BLANK, 0.1), [ids[:2], ids[2:], []], BLANK)
    assert [s.start for s in spans[0]] == [5, 10] and [s.start for s in spans[1]] == [30, 35] and spans[2] == []
    plain = nf.ctc_spans(em, ids, BLANK)
    assert [s.start for s in plain] == [5, 10, 30, 35] and np.isfinite(ll)


def test_line_is_kept_compact_when_a_token_has_no_evidence():
    # "ka" + "ra" in one line: 'k','a' are heard at frames 10/12, the 'r','a' of the same line leave no trace at all.
    # Plain CTC may put them anywhere before the next line; the intra-line penalty keeps them next to "ka".
    line0 = make_line(0, 0, [("ka", 400), ("ra", 400)])
    line1 = make_line(1, 3000, [("ta", 400)])
    em = synth_emission(200, {10: "k", 12: "a", 150: "t", 152: "a"})
    res = run_robust([line0, line1], em, intra_blank_pen=0.1)
    ra = res.hyps[1]
    assert res.hyps[0].start_ms == 200 and res.hyps[2].start_ms == 3000
    assert ra.start_ms - res.hyps[0].end_ms <= 200  # right behind "ka", not floating towards 3 s
    assert ra.conf < 0.1


def test_dup_chains_and_tie_probability():
    assert rb.dup_chains([[1, 2], [1, 2], [3], [4], [4], [4], []]) == [[0, 1], [3, 4, 5]]
    assert rb.dup_chains([[1], [2], [1]]) == []
    squeezed_unsure = rb.tie_prob(0.9, 0.02, 0.15, 0.02)  # one copy fits, the other is squeezed on its audio
    both_sung = rb.tie_prob(0.6, 0.55, 0.3, 0.3)
    assert squeezed_unsure > 0.5 > both_sung


def _dup_song():
    l0 = make_line(0, 1000, [("ka", 400), ("ra", 400)])
    l1 = make_line(1, 1000, [("ka", 400), ("ra", 400)])
    l2 = make_line(2, 3000, [("ta", 400), ("ke", 400)])
    return [l0, l1, l2]


def weak_emission(n_frames, token_frames, p=0.6):
    """Like ``synth_emission`` but the tokens are only moderately probable (a real model is rarely sure)."""
    em = synth_emission(n_frames, token_frames)
    for f in token_frames:
        c = token_frames[f]
        em[f, VOCAB[c]] = np.log(p)
        em[f, BLANK] = np.log(1 - p - 0.05)
    return em


def test_simultaneous_identical_lines_are_tied():
    tf = {50: "k", 52: "a", 60: "r", 62: "a", 150: "t", 152: "a", 170: "k", 172: "e"}  # "kara" sung once
    res = run_robust(_dup_song(), weak_emission(200, tf))
    h = res.hyps
    assert [x.start_ms for x in h[2:4]] == [x.start_ms for x in h[0:2]] == [1000, 1200]
    assert all(x.reason == "tied" for x in h[2:4]) and [x.start_ms for x in h[4:]] == [3000, 3400]
    assert [li.tied for li in res.line_info] == [False, True, False]
    plain = run_robust(_dup_song(), weak_emission(200, tf), tie_dups=False)
    assert [x.start_ms for x in plain.hyps[2:4]] != [x.start_ms for x in plain.hyps[0:2]]


def test_repeated_line_sung_twice_is_not_tied():
    tf = {50: "k", 52: "a", 60: "r", 62: "a", 100: "k", 102: "a", 110: "r", 112: "a", 150: "t", 152: "a", 170: "k", 172: "e"}
    res = run_robust(_dup_song(), weak_emission(200, tf))
    assert res.hyps[0].start_ms == 1000 and res.hyps[2].start_ms == 2000
    assert not any(x.reason == "tied" for x in res.hyps)


def test_held_note_syllable_is_placed_mid_note():
    line = make_line(0, 1000, [("ka", 400), ("~", 400), ("ra", 400)])
    tf = {50: "k", 52: "a", 100: "r", 102: "a"}
    res = run_robust([line], synth_emission(200, tf))
    ka, tilde, ra = res.hyps
    assert tilde.reason == "empty" and tilde.flagged
    assert ka.start_ms == 1000 and ra.start_ms == 2000 and tilde.start_ms == 1500
    assert run_robust([line], synth_emission(200, tf), mid_empty=False).hyps[1].start_ms == ka.end_ms


def test_robust_mode_via_nextfire_and_no_reference_times():
    lines = _dup_song()[2:]
    em = synth_emission(200, {150: "t", 152: "a", 170: "k", 172: "e"})
    res = nf.align_lines(lines, em, VOCAB, BLANK, mode="robust", audio_dur_s=4.0)
    assert res.mode == "robust" and not res.uses_reference_times and not res.failed
    assert [h.start_ms for h in res.hyps] == [3000, 3400]
    assert len(res.line_info) == 1 and len(res.line_info[0].feats) == len(flags.FEATURES)


def test_robust_failure_falls_back_and_marks_the_song():
    res = rb.align_lines_robust(_dup_song(), synth_emission(3, {}), VOCAB, BLANK, audio_dur_s=4.0)
    assert res.failed and res.song_failed and all(h.flagged for h in res.hyps) and len(res.hyps) == 6


# ---------------------------------------------------------------------------------------- flags


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 3))
    y = ((X[:, 0] < 0.3) | ((X[:, 1] > 0.8) & (X[:, 2] < 0.5))).astype(float)
    return X, y


def test_fit_gbm_learns_and_roundtrips_json():
    X, y = _toy()
    names = ("a", "b", "c")
    spec = json.loads(json.dumps(flags.fit_gbm(X, y, names, n_trees=40)))
    m = flags.TreeModel({**spec, "threshold": 0.5}, names)
    s = m.score(X)
    assert calibrate.auc(s, y) > 0.97 and s.min() >= 0 and s.max() <= 1
    assert m.score(np.array([[0.1, 0.1, 0.9]]))[0] > 0.8 > m.score(np.array([[0.9, 0.1, 0.9]]))[0] + 0.5
    with pytest.raises(ValueError):
        flags.TreeModel(spec, ("x", "y", "z"))


def _flag_model(thr_line=0.5, thr_syl=0.5):
    rng = np.random.default_rng(1)
    Xl = rng.random((400, len(flags.FEATURES)))
    Xs = rng.random((800, len(flags.SYL_FEATURES)))
    line = {**flags.fit_gbm(Xl, (Xl[:, 0] < 0.3).astype(float), n_trees=20), "threshold": thr_line}  # low conf = bad
    syl = {**flags.fit_gbm(Xs, (Xs[:, 1] < 0.3).astype(float), flags.SYL_FEATURES, n_trees=20), "threshold": thr_syl}
    return flags.FlagModel({"line": line, "syllable": syl})


def test_apply_flags_marks_low_confidence_syllables_and_song():
    def res_with(conf):
        r = AlignResult(mode="robust")
        for li in (0, 1):
            for k in range(4):
                c = conf if li == 1 else 0.9
                r.hyps.append(SylHyp(li, k, "ka", 1000 * li + 100 * k, 1000 * li + 100 * k + 90, False, c, ""))
            f = [0.9 if li == 0 else conf] + [0.5] * (len(flags.FEATURES) - 1)
            r.line_info.append(LineInfo(li, f[0], feats=f))
        return r

    res = flags.apply_flags(res_with(0.05), _flag_model())
    assert [li.flagged for li in res.line_info] == [False, True]
    assert [h.flagged for h in res.hyps] == [False] * 4 + [True] * 4
    assert 0 <= res.line_info[1].score <= 1 and not res.song_failed and res.song_conf == pytest.approx(0.475)
    again = flags.apply_flags(res, _flag_model())  # idempotent
    assert [h.flagged for h in again.hyps] == [h.flagged for h in res.hyps]
    dead = AlignResult(mode="robust", hyps=[SylHyp(0, k, "a", k, k + 1, False, 0.04, "") for k in range(5)])
    assert flags.apply_flags(dead, None).song_failed  # no model: song flag still works
    assert flags.FlagModel.load("no/such/file.json") is None


def test_song_failure_ignores_interpolated_syllables_and_honours_failed():
    r = AlignResult(hyps=[SylHyp(0, 0, "a", 0, 1, False, 0.6, ""), SylHyp(0, 1, "~", 1, 1, True, 0.0, "empty"),
                          SylHyp(0, 2, "b", 2, 3, False, 0.5, "")])
    assert flags.song_failure(r) == (0.55, False)
    r.failed = True
    assert flags.song_failure(r)[1]


def test_line_and_syllable_features_are_finite_and_shaped():
    lines = _dup_song()
    res = run_robust(lines, synth_emission(200, {50: "k", 52: "a", 60: "r", 62: "a", 150: "t", 152: "a", 170: "k", 172: "e"}))
    X = np.array([li.feats for li in res.line_info])
    assert X.shape == (3, len(flags.FEATURES)) and np.isfinite(X).all()
    S = flags.syllable_features(res.hyps, {li.line_id: li.conf for li in res.line_info})
    assert S.shape == (6, len(flags.SYL_FEATURES)) and np.isfinite(S).all()


def test_shipped_flag_model_matches_the_feature_lists():
    m = flags.FlagModel.load()
    assert m is not None and 0 < m.line.threshold < 1 and 0 < m.syl.threshold < 1


def test_result_json_roundtrip_with_line_info(tmp_path):
    r = AlignResult(kid="k", mode="robust", song_conf=0.4, song_failed=False)
    r.hyps.append(SylHyp(3, 0, "ka", 10, 20, True, 0.5, "tied"))
    r.line_info.append(LineInfo(3, 0.5, 0.7, True, True, [1.0, 2.0]))
    save_result(r, tmp_path / "r.json")
    back = load_result(tmp_path / "r.json")
    assert back.hyps == r.hyps and back.line_info == r.line_info and back.song_conf == 0.4
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert d["lines"][0]["info"]["tied"] is True
    plain = AlignResult(mode="global")
    plain.hyps.append(SylHyp(0, 0, "a", 1, 2))
    assert "info" not in plain.to_json()["lines"][0]
    assert AlignResult.from_json(plain.to_json()).line_info == []


# ---------------------------------------------------------------------------------------- calibrate


def test_calibrate_helpers():
    y = np.array([0, 0, 1, 1])
    assert calibrate.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert calibrate.auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    score = np.array([0.9, 0.6, 0.3, 0.1])
    nb5 = np.array([5, 4, 1, 0])
    assert calibrate.choose_threshold(score, nb5, np.ones(4), 0.9) == pytest.approx(0.6, abs=0.02)
    t = calibrate.pr_table(score, np.array([1, 1, 0, 0]), np.array([5, 4, 1, 0]), np.array([10, 10, 10, 10]), [0.5])[0]
    assert t["line_precision"] == 1.0 and t["line_recall"] == 1.0 and t["syl_recall"] == pytest.approx(0.9) and t["flagged_syl_frac"] == 0.5


# ---------------------------------------------------------------------------------------- eval.run


def test_run_robust_from_cached_emissions_and_reflag(tmp_path):
    import pyarrow.parquet as pq
    from test_eval_run import KID, make_base

    from kugiri.eval import run as R

    base, audio = make_base(tmp_path, with_audio=False)  # no audio needed: emissions are cached
    src = tmp_path / "runs" / "src"
    src.mkdir(parents=True)
    tf = {50: "k", 52: "a", 75: "r", 77: "a", 125: "o", 250: "t", 252: "a", 290: "k", 292: "e"}
    np.save(src / f"{KID}.emission.npy", synth_emission(400, tf))
    (src / f"{KID}.emission.vocab.json").write_text(json.dumps({"vocab": VOCAB, "blank": BLANK, "frame_ms": 20.0}), encoding="utf-8")
    d = tmp_path / "runs" / "v2"
    agg = R.run([KID], d, mode="robust", audio_source="mix", device="cpu", audio_dir=audio, kmbase=base,
                emissions_from=src, save_emissions=True)
    assert agg["n_completed"] == 1 and agg["micro"]["onset_hit_50"] == 1.0
    res = load_result(d / f"{KID}.json")
    assert res.mode == "robust" and not res.uses_reference_times and res.device.startswith("cpu") and len(res.line_info) == 2
    assert (d / f"{KID}.emission.npy").exists() and (d / f"{KID}.emission.vocab.json").exists()
    row = pq.read_table(d / "scores.parquet").to_pylist()[0]
    assert "song_failed" in row and row["mode"] == "robust"
    # reflag re-applies the shipped model to the cached hypothesis without re-aligning
    before = [h.start_ms for h in res.hyps]
    R.run([KID], d, mode="robust", audio_source="mix", device="cpu", audio_dir=audio, kmbase=base, reflag=True)
    after = load_result(d / f"{KID}.json")
    assert [h.start_ms for h in after.hyps] == before and all(0 <= li.score <= 1 for li in after.line_info)
    # the old behaviour stays selectable
    plain = R.run([KID], tmp_path / "runs" / "g", mode="global", audio_source="mix", device="cpu", audio_dir=audio,
                  kmbase=base, emissions_from=src)
    assert plain["n_completed"] == 1 and load_result(tmp_path / "runs" / "g" / f"{KID}.json").mode == "global"


def test_older_tie_rule_still_works_without_the_model():
    tf = {50: "k", 52: "a", 60: "r", 62: "a", 150: "t", 152: "a", 170: "k", 172: "e"}
    res = run_robust(_dup_song(), weak_emission(200, tf, p=0.3), tie_model=False)
    assert [li.tied for li in res.line_info] == [False, True, False]
