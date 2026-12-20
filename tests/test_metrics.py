import math

import numpy as np
import pytest

from kugiri.eval.metrics import (
    TimedUnit,
    aggregate,
    compare_to_human,
    format_table,
    offset_scored_mask,
    score_song,
    units_from_lines,
)
from kugiri.types import Line, Syllable


def make_ref() -> list[TimedUnit]:
    """8 units, 2 lines of 4. Unit 1 is followed by a real gap (ends 900, next starts 1000)."""
    units = []
    for line_id, base in ((0, 0), (1, 3000)):
        for i in range(4):
            s = base + 500 * i
            units.append(TimedUnit(s, s + 500, line_id))
    units[1].end_ms = 900
    units[1].gap_after = True
    return units


def shifted(ref, dstart=0, dend=None, flagged=()):
    dend = dstart if dend is None else dend
    hyp = [TimedUnit(u.start_ms + dstart, u.end_ms + dend, u.line_id, i in flagged) for i, u in enumerate(ref)]
    return hyp


def approx(x):
    return pytest.approx(x, abs=1e-9)


def test_offset_mask():
    assert offset_scored_mask(make_ref()).tolist() == [False, True, False, True, False, False, False, True]


def test_perfect_match():
    ref = make_ref()
    s = score_song(ref, shifted(ref))
    assert s.completed and s.n_units == 8 and s.n_lines == 2 and s.n_offset_scored == 3
    for t in (50, 100, 200):
        assert s[f"onset_hit_{t}"] == 1.0
        assert s[f"both_hit_all_{t}"] == 1.0
        assert s[f"both_hit_gap_{t}"] == 1.0
    assert s.onset_mae == 0 and s.onset_p95 == 0 and s.onset_bias == 0
    assert s.t1_frac == 1.0 and s.frac_le200 == 1.0 and s.t1_pass == 1.0
    assert s.unflagged_gt500 == 0 and s.needs_fix == 0
    assert s.line_end_mae == 0
    assert math.isnan(s.flag_recall) and math.isnan(s.flag_precision)
    assert s.duration_s == 5.0 and s.needs_fix_per_min == 0


def test_late_30_inside_t1():
    ref = make_ref()
    s = score_song(ref, shifted(ref, 30))
    assert s.t1_frac == 1.0 and s.t1_pass == 1.0
    assert s.onset_hit_50 == 1.0
    assert s.onset_mae == approx(30) and s.onset_bias == approx(30) and s.onset_p95 == approx(30)
    assert s.line_end_bias == approx(30)


def test_late_60_outside_t1_inside_100():
    ref = make_ref()
    s = score_song(ref, shifted(ref, 60))
    assert s.t1_frac == 0.0 and s.t1_pass == 0.0  # 60 > +45 late tolerance
    assert s.onset_hit_50 == 0.0 and s.onset_hit_100 == 1.0
    assert s.frac_le200 == 1.0
    assert s.needs_fix == 0  # 60 <= fix_tol 100


def test_early_90_inside_t1_and_asymmetry():
    ref = make_ref()
    s = score_song(ref, shifted(ref, -90))
    assert s.t1_frac == 1.0 and s.onset_bias == approx(-90) and s.onset_mae == approx(90)
    assert s.onset_hit_50 == 0.0 and s.onset_hit_100 == 1.0
    # 110 early is outside; and the window is configurable
    assert score_song(ref, shifted(ref, -110)).t1_frac == 0.0
    assert score_song(ref, shifted(ref, 60), late_tol=60).t1_frac == 1.0
    assert score_song(ref, shifted(ref, -110), early_tol=150).t1_frac == 1.0


def test_outlier_unflagged_vs_flagged():
    ref = make_ref()
    hyp = shifted(ref)
    hyp[2].start_ms += 700
    s = score_song(ref, hyp)
    assert s.onset_gt200 == 1 and s.onset_gt500 == 1 and s.onset_gt1000 == 0
    assert s.unflagged_gt500 == 1 and s.worst_unflagged_err == 700
    assert s.t1_pass == 0.0
    assert s.flag_recall == 0.0 and s.needs_fix == 1
    assert s.t1_frac == approx(7 / 8) and s.frac_le200 == approx(7 / 8)

    hyp = shifted(ref, flagged={2})
    hyp[2].start_ms += 700
    f = score_song(ref, hyp)
    assert f.unflagged_gt500 == 0 and f.worst_unflagged_err == 0  # only the flagged unit is bad
    assert f.flag_recall == 1.0 and f.flag_precision == 1.0 and f.needs_fix == 1
    assert f.t1_pass == 0.0  # still only 7/8 within T1 / 200 ms

    # an extra flagged-but-correct unit lowers precision and adds a "needs fix"
    hyp = shifted(ref, flagged={2, 5})
    hyp[2].start_ms += 700
    g = score_song(ref, hyp)
    assert g.flag_precision == 0.5 and g.flag_recall == 1.0 and g.needs_fix == 2
    assert g.n_flagged == 2
    assert g.needs_fix_per_min == approx(2 / (5 / 60))


def test_fix_tol_boundary():
    ref = make_ref()
    hyp = shifted(ref)
    hyp[0].start_ms += 100  # exactly fix_tol: not a fix
    hyp[1].start_ms += 101
    s = score_song(ref, hyp)
    assert s.needs_fix == 1
    assert s.onset_hit_100 == approx(7 / 8)


def test_line_end_and_offsets():
    ref = make_ref()
    hyp = shifted(ref)
    hyp[3].end_ms += 100  # line 0 end late 100
    hyp[7].end_ms -= 200  # line 1 end early 200
    s = score_song(ref, hyp)
    assert sorted(s.line_end_err.tolist()) == [-200.0, 100.0]
    assert s.line_end_mae == 150 and s.line_end_bias == -50
    assert s.line_end_p95 == approx(195.0)  # linear interp. of [100, 200]
    # gap-only offsets: units 1, 3, 7 with errors 0, +100, -200
    assert s.offset_hit_gap_100 == approx(2 / 3) and s.offset_hit_gap_200 == 1.0
    assert s.offset_mae_gap == approx(100.0) and s.offset_bias_gap == approx(-100 / 3)
    # all-units view dilutes the same two errors over 8 units
    assert s.offset_hit_all_100 == approx(7 / 8)
    assert s.both_hit_all_100 == approx(7 / 8) and s.both_hit_gap_100 == approx(2 / 3)
    # onsets untouched
    assert s.onset_mae == 0


def test_offset_error_in_non_scored_unit_ignored_by_gap_metrics():
    ref = make_ref()
    hyp = shifted(ref)
    hyp[0].end_ms += 400  # unit 0 is not followed by a gap or line end
    s = score_song(ref, hyp)
    assert s.offset_hit_gap_50 == 1.0 and s.offset_hit_all_50 == approx(7 / 8)


def test_mismatched_lengths_not_completed():
    ref = make_ref()
    s = score_song(ref, shifted(ref)[:-1], song_id="x")
    assert not s.completed and s.n_ref == 8 and s.n_hyp == 7 and s.song_id == "x"
    assert s.m == {} and s.onset_err.size == 0
    assert not score_song(ref, []).completed
    assert not score_song([], []).completed


def test_aggregate_micro_vs_macro_and_completion():
    def one_line(n, d, sid):
        ref = [TimedUnit(1000 * i, 1000 * i + 1000, 0) for i in range(n)]
        hyp = [TimedUnit(u.start_ms + d, u.end_ms + d, 0) for u in ref]
        return score_song(ref, hyp, song_id=sid)

    a = one_line(4, 0, "a")  # 4 units perfect
    b = one_line(1, 100, "b")  # 1 unit +100
    bad = score_song([TimedUnit(0, 1, 0)], [], song_id="bad")
    agg = aggregate([a, b, bad])
    assert agg["n_songs"] == 3 and agg["n_completed"] == 2
    assert agg["completion_rate"] == approx(2 / 3)
    assert agg["micro"]["onset_mae"] == approx(20.0)  # (0*4 + 100) / 5
    assert agg["macro"]["onset_mae"] == approx(50.0)  # (0 + 100) / 2
    assert agg["micro"]["onset_hit_50"] == approx(4 / 5)
    assert agg["macro"]["onset_hit_50"] == approx(0.5)
    assert agg["micro"]["n_units"] == 5
    assert agg["micro"]["line_end_mae"] == approx(50.0)  # 2 lines: 0 and 100
    assert agg["micro"]["needs_fix"] == 0  # 100 is not > 100
    assert agg["t1_song_pass_rate"] == approx(0.5)  # a passes, b (+100 late) fails
    assert len(agg["per_song"]) == 3 and agg["per_song"][2]["completed"] is False
    assert [r["song_id"] for r in agg["worst_songs"]] == ["b", "a"]  # P95 tiebreak; incomplete excluded
    table = format_table(agg)
    assert "| onset MAE (ms) | 20.0 | 50.0 |" in table and "2/3 completed" in table


def test_worst_songs_sorted_by_unflagged_then_p95():
    ref = make_ref()
    clean = score_song(ref, shifted(ref, 10), song_id="clean")
    big = shifted(ref)
    big[0].start_ms += 900
    outlier = score_song(ref, big, song_id="outlier")
    mid = score_song(ref, shifted(ref, 150), song_id="mid")
    agg = aggregate([clean, mid, outlier])
    assert [r["song_id"] for r in agg["worst_songs"]] == ["outlier", "mid", "clean"]


def test_aggregate_empty_and_all_incomplete():
    assert aggregate([])["n_songs"] == 0
    agg = aggregate([score_song(make_ref(), [])])
    assert agg["completion_rate"] == 0 and math.isnan(agg["micro"]["onset_mae"])
    format_table(agg)


def test_compare_to_human():
    rng = np.random.default_rng(1)
    model = rng.normal(0, 30, 500)
    human = rng.normal(0, 60, 500)
    r = compare_to_human(model, human, n_boot=300, seed=7)
    assert r["pass"] and r["significantly_better"]
    assert r["model"]["mae"] < r["human"]["mae"] and r["model"]["p95"] < r["human"]["p95"]
    lo, hi = r["diff_ci95"]["mae"]
    assert lo <= r["diff"]["mae"] <= hi and hi < 0
    assert compare_to_human(model, human, n_boot=300, seed=7) == r  # seeded / deterministic
    worse = compare_to_human(human, model, n_boot=300, seed=7)
    assert not worse["pass"] and not worse["significantly_better"]
    # hand-computed point estimates
    r2 = compare_to_human([10, -10, 20, -20], [40, -40], n_boot=50)
    assert r2["model"]["mae"] == 15 and r2["human"]["mae"] == 40
    with pytest.raises(ValueError):
        compare_to_human([], [1])
    with pytest.raises(ValueError):
        compare_to_human([1, 2], [1], paired=True)
    assert compare_to_human([1, 2, 3], [4, 5, 6], n_boot=20, paired=True)["pass"]


def test_units_from_lines_skips_gaps_and_records_gap_after():
    lines = [
        Line(0, 0, 2000, "s", "a", [
            Syllable("ka", 0, 500),
            Syllable("ra", 500, 1000),
            Syllable(" ", 1000, 1500, is_gap=True),
            Syllable("o", 1500, 2000),
        ]),
        Line(1, 3000, 3500, "s", "a", [Syllable("ke", 3000, 3500), Syllable("", 3500, 4000, is_gap=True)]),
    ]
    u = units_from_lines(lines, flagged=[False, True, False, False])
    assert [(x.start_ms, x.line_id, x.gap_after, x.flagged) for x in u] == [
        (0, 0, False, False),
        (500, 0, True, True),
        (1500, 0, False, False),
        (3000, 1, True, False),
    ]
    assert offset_scored_mask(u).tolist() == [False, True, True, True]
    with pytest.raises(ValueError):
        units_from_lines(lines, flagged=[True])
    # ref/hyp built from lines score end-to-end
    assert score_song(u, units_from_lines(lines)).onset_mae == 0
