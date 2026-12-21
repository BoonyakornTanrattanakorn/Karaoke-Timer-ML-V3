from __future__ import annotations

import math

import pytest
from asshelp import gen_song, make_ass

from kugiri.data.ass import parse_ass_text
from kugiri.data.quality import (
    RAMPS,
    USABLE_SCORE,
    _ramp,
    analyse_file,
    compute_signals,
    quality_row,
    score_signals,
)


def sig_for(lines, duration_s=None, **kw):
    return compute_signals(parse_ass_text(make_ass(lines, **kw)), duration_s)


def test_good_song_is_clean_and_usable():
    s = sig_for(gen_song(1), duration_s=200)
    assert s["n_lines"] == 30 and s["n_syl"] == 180 and s["n_mora"] == 180
    assert s["blob_frac"] == 0 and s["zero_dur_frac"] == 0 and s["overlap_line_frac"] == 0
    assert s["english_frac"] == 0 and s["fail_frac"] == 0
    row = quality_row("k", s)
    assert row["usable"] and row["score"] > 0.95 and row["reason"] == "ok"


def test_no_karaoke_lines_is_hard_failure():
    sig = compute_signals(parse_ass_text("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"))
    score, usable, reason = score_signals(sig)
    assert (score, usable) == (0.0, False) and "no_karaoke_lines" in reason


def test_missing_file_is_parse_error(tmp_path):
    s = analyse_file(tmp_path / "nope.ass", 100)
    assert s["parse_error"] == "missing_ass"
    assert score_signals(s)[1] is False


def test_blob_syllables_detected():
    # one syllable per line holding 8 mora
    lines = [(5000 + i * 5000, [("kimiwoaishiteru", 4000)]) for i in range(30)]
    s = sig_for(lines)
    assert s["blob_frac"] == 1.0 and s["max_syl_mora"] >= 8
    score, usable, reason = score_signals(s)
    assert not usable and "blob_frac" in reason


def test_zero_duration_and_negative():
    lines = gen_song(2)
    lines = [(t, [(x, 0 if k % 2 else d) for k, (x, d) in enumerate(syl)]) for t, syl in lines]
    s = sig_for(lines)
    assert s["zero_dur_frac"] == pytest.approx(0.5)
    assert score_signals(s)[0] < 0.85


def test_overlapping_lines_ignore_lead_in_but_catch_real_overlap():
    base = gen_song(3, n_lines=20, gap_ms=0)
    # lines placed back to back: no overlap
    assert sig_for(base)["overlap_line_frac"] == 0
    # every line starts 2 s before the previous one finished singing, same style
    overl = [(t - 2000 * i, syl) for i, (t, syl) in enumerate(base)]
    s = sig_for(overl)
    assert s["overlap_line_frac"] > 0.9
    # different styles (duet) do not count
    a = make_ass(overl[::2], style="A")
    b = make_ass(overl[1::2], style="B").split("\n", 7)[-1]
    s2 = compute_signals(parse_ass_text(a + b))
    assert s2["overlap_line_frac"] < s["overlap_line_frac"]


def test_evenly_split_lines():
    lines = [(5000 + i * 4000, [(s, 300) for s in ("ka", "ki", "ku", "ke", "ko", "sa")]) for i in range(20)]
    s = sig_for(lines)
    assert s["const_line_frac"] == 1.0
    assert score_signals(s)[0] < 0.6


def test_extreme_rate():
    lines = [(5000 + i * 2000, [(s, 30) for s in ("ka", "ki", "ku", "ke", "ko", "sa", "su", "se")]) for i in range(30)]
    s = sig_for(lines)
    assert s["fast_frac"] == 1.0 and s["line_rate_fast_frac"] == 1.0
    assert not score_signals(s)[1]


def test_lyrics_beyond_media_is_hard_failure():
    s = sig_for(gen_song(4), duration_s=20)  # ~100 s of lyrics in a 20 s media
    assert s["beyond_media_s"] > 60
    score, usable, reason = score_signals(s)
    assert not usable and "lyrics_beyond_media" in reason


def test_english_share():
    lines = [(5000 + i * 4000, [("ROCK ", 400), ("AND ", 400), ("ROLL ", 400), ("ka", 300), ("ki", 300)]) for i in range(30)]
    s = sig_for(lines)
    assert s["english_frac"] == pytest.approx(0.6)
    assert s["n_mora"] == 60


def test_dialogue_fallback_is_soft():
    text = make_ass(gen_song(5), kind="Dialogue", effect="")
    s = compute_signals(parse_ass_text(text), 200)
    assert s["used_fallback"]
    score, usable, reason = score_signals(s)
    assert usable and 0.8 < score < 1.0


def test_ramp_and_score_bounds():
    assert _ramp(0.0, 0.1, 0.5) == 0 and _ramp(0.3, 0.1, 0.5) == pytest.approx(0.5) and _ramp(2, 0.1, 0.5) == 1
    assert _ramp(2.0, 1.5, 0.5) == 0 and _ramp(0.3, 1.5, 0.5) == 1 and _ramp(1.0, 1.5, 0.5) == pytest.approx(0.5)  # inverted ramp
    assert _ramp(float("nan"), 0, 1) == 0
    # worst case of every soft signal still gives score in [0, 1)
    worst = {k: 1.0 for k in ("blob_frac", "zero_dur_frac", "neg_dur_frac", "overlap_line_frac", "ksum_over_frac",
                              "ksum_under_frac", "fail_frac", "english_frac", "fast_frac", "line_rate_fast_frac",
                              "const_line_frac", "beyond_media_s")}
    sig = {**sig_for(gen_song(1), 200), **worst, "beyond_media_s": 50.0, "median_rate": 0.1, "coverage": 0.0,
           "used_fallback": True}
    score = score_signals(sig)[0]
    assert 0 <= score < 0.01
    assert all(0 < w <= 1 and lo != hi for lo, hi, w in RAMPS.values())
    assert 0 < USABLE_SCORE < 1 and not math.isnan(score)


def test_off_vocal_version_is_hard_failure():
    from kugiri.data.quality import OFF_VOCAL_TAG, empty_signals, off_vocal_kids, score_signals

    rows = [{"kid": "a", "versions": ["x", OFF_VOCAL_TAG]}, {"kid": "b", "versions": []}, {"kid": "c", "versions": None}]
    assert off_vocal_kids(rows) == {"a"}
    sig = {**empty_signals(), "no_lines": False, "n_syl": 100}
    assert score_signals(sig)[1]
    _, usable, reason = score_signals({**sig, "off_vocal": True})
    assert not usable and "off_vocal" in reason
