"""Stage C writer, syllabifier and the end-to-end command (with the models faked)."""

import numpy as np
import pytest

from kugiri.align.common import AlignResult, LineInfo, SylHyp
from kugiri.data.ass import parse_ass, parse_ass_text
from kugiri.output import adapter, syllabify as SY, time_song as TS
from kugiri.output.ass_writer import (BOM, OutLine, OutSyl, WriteOptions, ass_time, build_ass, layout_lines, to_cs,
                                      write_ass)


def line(*pairs, check=""):
    """pairs: (text, start_ms, end_ms)"""
    return OutLine([OutSyl(t, a, b) for t, a, b in pairs], check)


def roundtrip(lines, **opt):
    txt = build_ass(lines, WriteOptions(**opt))
    return parse_ass_text(txt), txt


# ---------------------------------------------------------------------------- writer


def test_rounding_half_up_and_time_format():
    assert [to_cs(x) for x in (0, 4, 5, 14, 15, 1234)] == [0, 0, 1, 1, 2, 123]
    assert ass_time(360000 + 6000 * 2 + 300 + 7) == "1:02:03.07"


def test_no_drift_over_a_long_line():
    # 200 syllables of 33.3 ms: rounding each duration to 3 cs would drift by 0.3 cs each (60 cs); boundaries do not
    syl = [OutSyl("a", int(round(1000 + i * 33.3)), int(round(1000 + (i + 1) * 33.3))) for i in range(200)]
    pa, _ = roundtrip([OutLine(syl)], min_syl_cs=0)
    got = [s.start_ms for s in pa.lines[0].syllables if not s.is_gap]
    want = [s.start_ms for s in syl]
    assert max(abs(g - w) for g, w in zip(got, want)) <= 5
    assert pa.lines[0].syllables[-1].end_ms == to_cs(syl[-1].end_ms) * 10


def test_roundtrip_matches_within_5ms_and_text_survives():
    rng = np.random.default_rng(0)
    lines, t = [], 3000
    for li in range(8):
        syl = []
        for k in range(10):
            d = int(rng.integers(80, 600))
            syl.append(OutSyl(f"s{li}{k}" + (" " if k % 3 == 2 else ""), t, t + d))
            t += d
        lines.append(OutLine(syl))
        t += 900
    pa, txt = roundtrip(lines)
    got = [(s.text, s.start_ms) for ln in pa.lines for s in ln.syllables if not s.is_gap]
    want = [(s.text, s.start_ms) for ln in lines for s in ln.syllables]
    assert [g[0] for g in got] == [w[0] for w in want]
    assert max(abs(g[1] - w[1]) for g, w in zip(got, want)) <= 5
    assert all(s.end_ms >= s.start_ms for ln in pa.lines for s in ln.syllables)
    assert not pa.issues.get("sum_k_ne_line_dur") and not pa.issues.get("overlapping_lines")


def test_gap_syllable_for_pauses_only():
    ln = line(("ka", 1000, 1200), ("ra", 1250, 1500), ("o", 2400, 2700))  # 50 ms: absorbed; 900 ms: a gap
    pa, _ = roundtrip([ln], gap_min_ms=300)
    syl = pa.lines[0].syllables
    assert [s.is_gap for s in syl] == [False, False, True, False]
    assert syl[2].start_ms == 1500 and syl[2].end_ms == 2400
    assert syl[0].end_ms == syl[1].start_ms == 1250  # short pause went into the first syllable


def test_repairs_never_negative_or_overlapping():
    bad = [line(("a", 1000, 900), ("b", 1100, 1050), ("c", 1050, 1300), ("d", 1050, 1050)),  # end<start, start goes back, zero
           line(("e", 1200, 1500), ("f", 1210, 1210))]  # starts before the previous line's end
    lay = layout_lines(bad, WriteOptions(min_syl_cs=1))
    for ln in lay:
        assert all(d >= 0 for d, _ in ln.parts) and all(d >= 1 for d, t in ln.parts if t.strip())
    pa, _ = roundtrip(bad, min_syl_cs=1)
    flat = [(s.start_ms, s.end_ms) for ln in pa.lines for s in ln.syllables]
    assert all(b >= a for a, b in flat)
    firsts = [ln.syllables[0].start_ms for ln in pa.lines]
    assert firsts == sorted(firsts)
    assert pa.lines[0].syllables[-1].end_ms <= pa.lines[1].syllables[0].start_ms  # sung spans do not overlap


def test_last_syllable_is_clipped_to_next_line():
    pa, _ = roundtrip([line(("a", 1000, 1100), ("b", 1100, 5000)), line(("c", 3000, 3200))])
    assert pa.lines[0].syllables[-1].end_ms == 3000


def test_lead_in_is_clamped_to_previous_line():
    ls = [line(("a", 1000, 1500)), line(("b", 2000, 2400)), line(("c", 9000, 9300))]
    pa, _ = roundtrip(ls, lead_in_ms=1500)
    starts = [ln.start_ms for ln in pa.lines]
    assert starts == [0, 1500, 7500]  # never before the previous line's sung end
    assert pa.lines[2].syllables[0].is_gap and pa.lines[2].syllables[0].end_ms == 9000
    pa0, _ = roundtrip(ls)  # default: line starts at its first syllable (KM convention)
    assert [ln.start_ms for ln in pa0.lines] == [1000, 2000, 9000]


def test_encoding_markers_style_and_escapes(tmp_path):
    ln = OutLine([OutSyl("ka{x}", 1000, 1300), OutSyl("ra\\N", 1300, 1600)], check="CHECK c=0.12, bad")
    p = write_ass(tmp_path / "x.ass", [ln, line(("ok", 2000, 2300))], WriteOptions(notes=["stage B: refined"]))
    raw = p.read_bytes()
    assert raw.startswith(BOM) and b"\r\n" in raw and not raw[3:].startswith(BOM)
    text = raw.decode("utf-8-sig")
    assert text.count("{\\k") == 3 and "ka(x)" in text and "\\N" not in text.split("[Events]")[1]
    ev = [x for x in text.splitlines() if x.startswith("Comment:")]
    assert ev[0].split(",")[4] == "CHECK c=0.12; bad" and ev[1].split(",")[4] == ""
    assert "Style: Default," in text and "Format: Name, Fontname" in text and "1 of 2 lines marked CHECK" in text
    pa = parse_ass(p)
    assert pa.encoding == "utf-8-sig" and len(pa.lines) == 2
    assert pa.lines[0].actor == "CHECK c=0.12; bad"
    d = build_ass([ln], WriteOptions(line_kind="dialogue"))
    assert "\r\nDialogue: 0," in d and "Comment:" not in d
    assert parse_ass_text(d).used_fallback  # still readable by the dataset parser


def test_japanese_text_survives(tmp_path):
    p = write_ass(tmp_path / "j.ass", [line(("あ", 1000, 1200), ("い ", 1200, 1500))])
    assert [s.text for s in parse_ass(p).lines[0].syllables] == ["あ", "い "]


# ---------------------------------------------------------------------------- syllabifier


@pytest.mark.parametrize("text", [
    "kimi no koe ga kikoeru", "gakkou e ikou!", "shin'ya no kōen", "ON AIR de aishiteru", "oh- yeah, wow",
    "tte kana? nn... sou da yo", "  leading spaces and  double  spaces ", "des' sh'te", "ひかり きょう うた",
    "kya kyu kyo tsu chi shi", "sanpo kanpai annai", "Tokyo e IKU-ZO ~", "nyaa ~",
])
def test_units_concatenate_to_the_input(text):
    us = SY.split_line(text)
    assert "".join(u.text for u in us) == text.strip("\r\n")
    assert all(u.text.strip() for u in us)


def texts(line_text, **kw):
    return [u.text for u in SY.split_line(line_text, **kw)]


def test_km_like_default_splits():
    assert texts("kimi no koe") == ["ki", "mi ", "no ", "ko", "e"]
    assert texts("gakkou") == ["gak", "kou"]  # geminate k stays with ga, ou held together
    assert texts("kanja shinpai") == ["kan", "ja ", "shin", "pa", "i"]
    assert texts("tchi") == ["t", "chi"] and texts("kyou") == ["kyou"]
    assert texts("des'") == ["de", "s'"]  # devoiced su written as an apostrophe
    assert texts("LOVE you") == ["LOVE ", "you"]
    assert [u.kind for u in SY.split_line("LOVE you")] == ["english", "romaji"]


def test_mora_policy_and_macron():
    kw = dict(n_mode="separate", q_mode="separate", merge=frozenset())
    assert texts("kanjou", **kw) == ["ka", "n", "jo", "u"]
    assert texts("gakkou", **kw) == ["ga", "k", "ko", "u"]
    assert texts("kōen") == ["kō", "en"]  # one character cannot be cut in two


def test_mora_tokens_agree_with_data_mora_and_kana_units():
    for w in ["kimi", "gakkou", "shinjiru", "kyou", "kunrei-si", "sanpo", "konnichiha", "ittekimasu", "des'"]:
        us = SY.split_romaji_word(w)
        assert us is not None and SY.check_against_mora(w, us), w
    ks = SY.split_line("きょうは がっこう ふぁ ー")
    assert [u.text for u in ks][:3] == ["きょ", "う", "は "]
    assert [u.text for u in ks if u.text.strip() in ("っ", "こ")] and all(u.kind == "kana" for u in ks)
    assert SY.split_lyrics(["", "   ", "ka"]) and len(SY.split_lyrics(["", "   ", "ka"])) == 1


# ---------------------------------------------------------------------------- end to end with fake models


class FakeStageA:
    def __init__(self, failed=False):
        self.failed = failed
        self.calls = []


def fake_pipeline(monkeypatch, tmp_path, *, fail_a=False, refine_error=None):
    calls = {}

    def decode(src, dst, **kw):
        calls["decode"] = (str(src), kw)
        open(dst, "wb").write(b"RIFF")
        return dst

    def stage_a(wav, lines, **kw):
        calls["stage_a_lines"] = lines
        res = AlignResult(kid="k", mode="global", audio_dur_s=20.0, frame_ms=20.0, failed=fail_a, error="boom" if fail_a else "")
        t = 1000
        for ln in lines:
            for si, s in enumerate(ln.syllables):
                assert s.start_ms == 0 and s.end_ms == 0  # no reference times are handed to the aligner
                res.hyps.append(SylHyp(ln.line_id, si, s.text, t, t + 40, False, 0.1 if ln.line_id == 1 else 0.7))
                t += 300
            t += 800
        return adapter.StageAOutput(res, None if fail_a else np.zeros((10, 3), np.float32), 0, None)

    def refine(model, wav, lines, sa, **kw):
        calls["refine"] = str(model)
        if refine_error:
            raise refine_error
        from dataclasses import replace

        out = replace(sa.result, hyps=[SylHyp(h.line_id, h.syl_index, h.text, h.start_ms + 10, h.end_ms + 10, h.flagged, h.conf, h.reason)
                                      for h in sa.result.hyps])
        return out

    monkeypatch.setattr(adapter, "decode_audio", decode)
    monkeypatch.setattr(adapter, "run_stage_a", stage_a)
    monkeypatch.setattr(adapter, "refine_hypotheses", refine)
    lyr = tmp_path / "l.txt"
    lyr.write_text("\ufeffkimi no koe\n\nsora wo miageru\nOH YEAH\n", encoding="utf-8")
    return calls, lyr


def test_cli_end_to_end_with_fakes(monkeypatch, tmp_path):
    calls, lyr = fake_pipeline(monkeypatch, tmp_path)
    out = tmp_path / "o" / "s.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out), "--refine-model", "m.pt"]) == 0
    assert calls["refine"] == "m.pt" and len(calls["stage_a_lines"]) == 3
    pa = parse_ass(out)
    assert len(pa.lines) == 3 and out.read_bytes().startswith(BOM)
    assert [ln.actor.startswith("CHECK") for ln in pa.lines] == [False, True, False]  # line 1 has low confidence
    assert "".join(s.text for s in pa.lines[0].syllables) == "kimi no koe"
    assert pa.lines[0].syllables[0].start_ms == 1010  # refined = Stage A + 10 ms


def test_no_refine_and_stage_b_failure_keep_stage_a(monkeypatch, tmp_path):
    calls, lyr = fake_pipeline(monkeypatch, tmp_path, refine_error=adapter.RefineUnavailable("needs vocals"))
    out = tmp_path / "s.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out)]) == 0
    assert parse_ass(out).lines[0].syllables[0].start_ms == 1000 and "not applied" in out.read_text(encoding="utf-8-sig")
    calls.clear()
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out), "--no-refine"]) == 0
    assert "refine" not in calls


def test_stage_a_failure_marks_every_line(monkeypatch, tmp_path):
    _, lyr = fake_pipeline(monkeypatch, tmp_path, fail_a=True)
    out = tmp_path / "s.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out)]) == 0
    assert all(ln.actor.startswith("CHECK") for ln in parse_ass(out).lines)


def test_empty_lyrics_is_an_error(monkeypatch, tmp_path):
    fake_pipeline(monkeypatch, tmp_path)
    l = tmp_path / "e.txt"
    l.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        TS.main(["--audio", "x.mp3", "--lyrics", str(l), "--out", str(tmp_path / "e.ass")])


def test_line_flags_drive_the_check_marker():
    lines = TS.make_lines(SY.split_lyrics(["kimi", "sora", "yume"]))
    res = AlignResult(mode="robust")
    for ln in lines:
        for si, sy in enumerate(ln.syllables):
            t = 1000 * ln.line_id + 100 * si
            # syllable flags are review hints, not line markers; line 1 has low confidence but a good score
            res.hyps.append(SylHyp(ln.line_id, si, sy.text, t, t + 50, ln.line_id == 0, 0.1 if ln.line_id == 1 else 0.9))
    res.line_info = [LineInfo(0, score=0.1), LineInfo(1, score=0.2), LineInfo(2, score=0.8, flagged=True)]
    assert [o.check for o in TS.to_out_lines(lines, res)] == ["", "", "CHECK p=0.80"]
    assert [o.check for o in TS.to_out_lines(lines, res, 0.45)] == ["", "CHECK c=0.10", ""]
    assert all(o.check == "CHECK x" for o in TS.to_out_lines(lines, res, None, "CHECK x"))


@pytest.mark.parametrize("hint", [True, False])
def test_refiner_input_follows_the_checkpoint_gap_hint(monkeypatch, hint):
    from kugiri.refine import dataset as D, features as F, infer as I

    seen = {}
    monkeypatch.setattr(F, "load_audio", lambda *a: None)
    monkeypatch.setattr(F, "log_mel", lambda x: np.zeros((400, 128), np.float32))
    real = D.build_song
    monkeypatch.setattr(D, "build_song", lambda *a, **kw: seen.setdefault("song", real(*a, **kw)))
    monkeypatch.setattr(I, "refine_song", lambda model, song, device, **kw: (song.hyp_start, song.hyp_end))
    lines = TS.make_lines(SY.split_lyrics(["kimi no"]))
    res = AlignResult(audio_dur_s=2.0, frame_ms=20.0)
    res.hyps = [SylHyp(0, i, s.text, 100 * i, 100 * i + 50, False, 0.9) for i, s in enumerate(lines[0].syllables)]
    sa = adapter.StageAOutput(res, np.zeros((100, 3), np.float32), 0, None)
    adapter.refine_hypotheses("m.pt", "x.wav", lines, sa, device="cpu", loaded=(None, {"train_cfg": {"gap_hint": hint}}))
    assert seen["song"].st.gap_hint is hint
