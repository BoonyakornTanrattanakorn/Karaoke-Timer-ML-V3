from __future__ import annotations

import numpy as np
from asshelp import gen_song, make_ass, shift_jitter

from kugiri.data.pairs import (
    candidate_pairs,
    classify_pair,
    kara_tokens,
    match_pair,
    matched_units,
    pair_usable,
    select_fetch_pairs,
    summarise_errors,
)
from kugiri.eval.metrics import score_song

TAGS = {"t-full": "Full", "t-short": "Short", "t-off": "Off Vocal", "t-cover": "Cover", "t-alt": "Alternative"}


def meta(kid, name="JPN - S - OP - Song", versions=(), singers=("s1",), authors=("a1",), parents=(), series=(), size=100):
    return {"kid": kid, "songname": name, "versions": list(versions), "singers": list(singers), "authors": list(authors),
            "parents": list(parents), "series": list(series), "media_filesize": size, "duration_s": 200.0}


def write(tmp_path, name, lines, **kw):
    p = tmp_path / name
    p.write_text(make_ass(lines, **kw), encoding="utf-8")
    return p


# ------------------------------------------------------------------ candidates / classification


def test_candidate_pairs_links():
    rows = [
        meta("p"),
        meta("c1", "JPN - S - OP - Song ~ Full Vers", parents=["p"], singers=["x"]),
        meta("c2", "JPN - S - OP - Song ~ Short Vers", parents=["p"], singers=["y"]),
        meta("d1", "JPN - Z - OP - Other", singers=["q"]),
        meta("d2", "JPN - Z2 - AUDIO - Other", singers=["q", "r"]),
        meta("e", "JPN - W - OP - Lonely", singers=["q"]),
    ]
    c = candidate_pairs(rows)
    assert "parent" in c[("c1", "p")] and "parent" in c[("c2", "p")]
    assert "sibling" in c[("c1", "c2")]
    assert c[("d1", "d2")] == {"title_singer"}
    assert not any("e" in k for k in c)


def test_classify_pair_rules():
    full = meta("a", versions=["t-full"])
    short = meta("b", versions=["t-short"], authors=("a2",))
    r = classify_pair(full, short, TAGS)
    assert r["same_recording"] and r["has_vocals"] and not r["same_author"] and r["author_known"]
    assert (r["version_a"], r["version_b"]) == ("full", "short")

    cover = meta("c", versions=["t-cover"], singers=("x",))
    assert not classify_pair(full, cover, TAGS)["same_recording"]            # recording tag mismatch
    cover2 = meta("d", versions=["t-cover"], singers=("y",))
    assert not classify_pair(cover, cover2, TAGS)["same_recording"]          # two different covers
    cover3 = meta("e", versions=["t-cover"], singers=("x",))
    assert classify_pair(cover, cover3, TAGS)["same_recording"]              # same cover singer
    assert not classify_pair(meta("f", singers=("x",)), meta("g", singers=("y",)), TAGS)["same_recording"]
    off1, off2 = meta("h", versions=["t-off"]), meta("i", versions=["t-off"])
    r = classify_pair(off1, off2, TAGS)
    assert r["same_recording"] and not r["has_vocals"]
    assert classify_pair(meta("j", authors=("a1", "a3")), meta("k"), TAGS)["same_author"]


# ------------------------------------------------------------------ matching


def test_match_shifted_copy_with_jitter(tmp_path):
    A = gen_song(1, n_lines=30)
    B = shift_jitter(A, 5000, jitter_ms=30, seed=3)
    ta = kara_tokens(write(tmp_path, "a.ass", A))
    tb = kara_tokens(write(tmp_path, "b.ass", B))
    m = match_pair(ta, tb)
    assert abs(m["offset_ms"] - 5000) <= 30
    assert m["n_matched_lines"] >= 28 and m["match_frac"] > 0.95
    assert m["offset_mad_ms"] <= 40 and abs(m["drift_ms"]) <= 60
    ok, why = pair_usable({"same_recording": True, "reason": ""}, m, True, True)
    assert ok and why == ""
    assert not pair_usable({"same_recording": True, "reason": ""}, m, True, False)[0]
    assert not pair_usable({"same_recording": False, "reason": "x"}, m, True, True)[0]


def test_match_short_vs_full_with_repeated_chorus(tmp_path):
    verse = gen_song(10, n_lines=8)
    chorus = gen_song(11, n_lines=8, start_ms=0)
    def build(lines_seq):
        t, out = 4000, []
        for _, syl in lines_seq:
            out.append((t, syl))
            t += sum(d for _, d in syl) + 1200
        return out
    full = build(verse + chorus + gen_song(12, n_lines=8) + chorus)          # chorus twice
    short = build(verse + chorus)                                            # TV size
    off = 9000
    short = [(t + off, s) for t, s in short]
    ta = kara_tokens(write(tmp_path, "short.ass", short))
    tb = kara_tokens(write(tmp_path, "full.ass", full))
    m = match_pair(ta, tb)
    # short is positioned at +off in its own media; full starts at its own origin: B = A - off + (shift)
    expected = full[0][0] - short[0][0]
    assert abs(m["offset_ms"] - expected) <= 10
    assert m["match_frac"] > 0.95 and m["n_matched_lines"] >= 15
    assert m["offset_mad_ms"] == 0


def test_unrelated_songs_are_not_usable(tmp_path):
    ta = kara_tokens(write(tmp_path, "a.ass", gen_song(1)))
    tb = kara_tokens(write(tmp_path, "b.ass", gen_song(2)))
    m = match_pair(ta, tb)
    ok, why = pair_usable({"same_recording": True, "reason": ""}, m, True, True)
    assert not ok and why


def test_step_offset_keeps_only_the_consistent_half(tmp_path):
    A = gen_song(5, n_lines=30)
    # second half shifted by an extra 3 s (an edit in B's media): one offset can explain one half only
    B = [(t + 2000 + (3000 if i >= 15 else 0), s) for i, (t, s) in enumerate(A)]
    m = match_pair(kara_tokens(write(tmp_path, "a.ass", A)), kara_tokens(write(tmp_path, "b.ass", B)))
    assert m["offset_ms"] in (2000.0, 5000.0)
    assert 12 <= m["n_matched_lines"] <= 18 and m["match_frac"] < 0.6
    assert m["offset_mad_ms"] == 0


def test_speed_drift_is_rejected(tmp_path):
    A = gen_song(6, n_lines=40)
    # B plays 2% slower: the offset grows steadily from 0 to ~2.5 s
    B = [(round(t * 1.02) + 1000, [(x, round(d * 1.02)) for x, d in syl]) for t, syl in A]
    m = match_pair(kara_tokens(write(tmp_path, "a.ass", A)), kara_tokens(write(tmp_path, "b.ass", B)))
    ok, why = pair_usable({"same_recording": True, "reason": ""}, m, True, True)
    assert not ok and why


def test_empty_and_tiny_karas():
    from kugiri.data.pairs import KaraTokens
    e = KaraTokens([], np.zeros(0), np.zeros(0, bool), np.zeros(0, int), 0)
    m = match_pair(e, e)
    assert m["n_chain"] == 0 and m["n_matched_lines"] == 0 and np.isnan(m["offset_ms"])


def test_ceiling_from_matched_units(tmp_path):
    A = gen_song(7, n_lines=40)
    B = shift_jitter(A, 12000, jitter_ms=40, seed=1)
    ta, tb = kara_tokens(write(tmp_path, "a.ass", A)), kara_tokens(write(tmp_path, "b.ass", B))
    m = match_pair(ta, tb)
    ref, hyp = matched_units(ta, tb, m["_chain"], m["offset_ms"])
    sc = score_song(ref, hyp)
    assert sc.completed and len(ref) == m["n_units"] and len(ref) > 200
    assert sc.onset_mae < 60 and abs(sc.onset_bias) < 15
    s = summarise_errors([sc.onset_err])
    assert s["n_pairs"] == 1 and s["hit200"] > 0.95 and s["mae_ms"] < 60
    assert summarise_errors([]) == {"n_pairs": 0, "n_units": 0}


# ------------------------------------------------------------------ selection


def test_select_fetch_pairs_rules():
    kids = {k: meta(k, size=s) for k, s in [("a1", 10), ("a2", 10), ("b1", 50), ("b2", 50), ("c1", 5), ("c2", 5),
                                            ("d1", 1), ("d2", 1), ("e1", 3), ("e2", 3)]}
    def pr(a, b, **kw):
        base = dict(kid_a=a, kid_b=b, usable=True, independent=True, has_vocals=True, n_matched_lines=20)
        base.update(kw)
        return base
    pairs = [pr("a1", "a2"), pr("b1", "b2"), pr("c1", "c2", independent=False), pr("d1", "d2", has_vocals=False),
             pr("e1", "e2", n_matched_lines=3)]
    got = select_fetch_pairs(pairs, kids, n=10)
    assert [(r["kid_a"], r["kid_b"]) for r in got] == [("a1", "a2"), ("b1", "b2")]  # cheapest first
    # same song group: only one pair
    got = select_fetch_pairs(pairs, kids, group_of={"a1": "g", "b1": "g"}, n=10)
    assert len(got) == 1
    # eval-split groups are preferred over cheaper ones
    got = select_fetch_pairs(pairs, kids, split_of={"b1": "test"}, n=1)
    assert got[0]["kid_a"] == "b1"
    # audio already on disk makes a pair cheaper
    got = select_fetch_pairs(pairs, kids, have_audio={"b1", "b2"}, n=1)
    assert got[0]["kid_a"] == "b1"
