"""Stage C writer, syllabifier and the end-to-end command (with the models faked)."""

import numpy as np
import pytest

from kugiri.align.common import AlignResult, LineInfo, SylHyp
from kugiri.data.ass import parse_ass, parse_ass_text
from kugiri.output import adapter, syllabify as SY, time_song as TS
from kugiri.output.ass_writer import (BOM, DEFAULT_LINE_STYLE, KM_OFF, SAMPLE_STYLES, TEMPLATE_LINE, OutLine, OutSyl,
                                      ScriptProps, WriteOptions, ass_time, build_ass, is_geminate, km_lines, layout_lines,
                                      split_lines, style_names, template_timing, to_cs, write_ass)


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


def test_repairs_never_negative():
    bad = [line(("a", 1000, 900), ("b", 1100, 1050), ("c", 1050, 1300), ("d", 1050, 1050)),  # end<start, start goes back, zero
           line(("e", 1200, 1500), ("f", 1210, 1210))]  # starts before the previous line's end
    lay = layout_lines(bad, WriteOptions(min_syl_cs=1))
    for ln in lay:
        assert all(d >= 0 for d, _ in ln.parts) and all(d >= 1 for d, t in ln.parts if t.strip())
    pa, _ = roundtrip(bad, min_syl_cs=1)
    for ln in pa.lines:
        starts = [s.start_ms for s in ln.syllables]
        assert starts == sorted(starts) and all(s.end_ms >= s.start_ms for s in ln.syllables)
    assert pa.lines[0].syllables[-1].end_ms <= pa.lines[1].syllables[0].start_ms  # a small overlap is cut


def test_a_small_overlap_is_cut_and_a_long_one_kept():
    def ends(end, **opt):
        lay = layout_lines([line(("a", 1000, 1100), ("b", 1100, end)), line(("c", 3000, 3200))], WriteOptions(**opt))
        assert lay[1].first_sung_cs == 300
        return lay[0].end_cs

    assert [ends(e) for e in (2900, 3150, 3200, 3210, 5000)] == [290, 300, 300, 321, 500]
    assert ends(3150, overlap_min_ms=0) == 315


def test_overlapping_lines_do_not_move_each_other():
    # the second voice comes in while the first line is still sung, even before its last syllables start
    ls = [line(("a", 1000, 1400), ("b", 2000, 2400), ("c", 3000, 3400)), line(("d", 1500, 1900), ("e", 2600, 3900))]
    lay = layout_lines(ls, WriteOptions(gap_min_ms=9999, split_pause_ms=0))
    assert [(ln.start_cs, [d for d, _ in ln.parts]) for ln in lay] == [(100, [100, 100, 40]), (150, [110, 130])]
    # a small overlap, but the last syllable starts after the next line does: it keeps its length
    ls = [line(("a", 1000, 1400), ("b", 1550, 1650)), line(("d", 1500, 1900))]
    assert [ln.end_cs for ln in layout_lines(ls)] == [165, 190]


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
    events = text.split("[Events]")[1]
    assert "ka(x)" in text and "\\N" not in events.replace("\\fad", "")
    ev = [x for x in text.splitlines() if x.startswith("Comment:") and ",karaoke," in x]
    assert ev[0].split(",")[4] == "CHECK c=0.12; bad" and ev[1].split(",")[4] == ""
    assert sum(x.count("{\\k") for x in ev) == 3
    assert "Style: Sample KM [Up]," in text and "Format: Name, Fontname" in text and "1 of 2 lines marked CHECK" in text
    pa = parse_ass(p)
    assert pa.encoding == "utf-8-sig" and len(pa.lines) == 2
    assert pa.lines[0].actor == "CHECK c=0.12; bad"
    d = build_ass([ln], WriteOptions(line_kind="dialogue"))
    assert "\r\nDialogue: 0," in d and "Comment:" not in d and ",fx," not in d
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
    assert texts("tte itta") == ["tte ", "it", "ta"] and texts("tchi") == ["tchi"]  # no mora before the geminate
    assert texts("tte", q_mode="separate") == ["t", "te"]
    assert texts("kyou") == ["kyou"]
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
    assert not any(ln.actor for ln in pa.lines)  # line 1 has low confidence: not written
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


def test_doubt_about_a_line_is_not_written_to_the_file():
    lines = TS.make_lines(SY.split_lyrics(["kimi", "sora", "yume"]))
    res = AlignResult(mode="robust")
    for ln in lines:
        for si, sy in enumerate(ln.syllables):
            t = 1000 * ln.line_id + 100 * si
            res.hyps.append(SylHyp(ln.line_id, si, sy.text, t, t + 50, ln.line_id == 0, 0.1 if ln.line_id == 1 else 0.9))
    res.line_info = [LineInfo(0, score=0.1), LineInfo(1, score=0.2), LineInfo(2, score=0.8, flagged=True)]
    assert [o.check for o in TS.to_out_lines(lines, res)] == ["", "", ""]
    assert all(o.check == "CHECK x" for o in TS.to_out_lines(lines, res, "CHECK x"))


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


# ---------------------------------------------------------------------------- km layout (plays in mpv)

import re  # noqa: E402

KM_TEMPLATE = ('Comment: 0,0:00:00.00,0:00:00.00,Sample KM [Up],,0,0,0,template pre-line all keeptags,'
               '!retime("line",$start < 900 and -$start or -900,200)!{!$start < 900 and "\\\\k" .. ($start/10) or "\\\\k90"!'
               '\\fad(!$start < 900 and $start or 300!,200)}')


def events_of(text):
    return [x for x in text.split("\r\n[Events]\r\n")[1].split("\r\n")[1:] if x]


def test_default_is_km_with_the_samples_template_and_styles():
    assert WriteOptions().line_kind == "km" and DEFAULT_LINE_STYLE == "Sample KM [Up]"
    assert TEMPLATE_LINE == KM_TEMPLATE  # copied from the sample script, character for character
    text = build_ass([line(("ki", 1000, 1500), ("mi", 1500, 2000)), line(("no", 5000, 5500))])
    ev = events_of(text)
    assert [e.split(":")[0] for e in ev] == ["Comment", "Comment", "Comment", "Dialogue", "Dialogue"]
    assert ev[0] == KM_TEMPLATE and ev[1].split(",")[8] == ev[2].split(",")[8] == "karaoke"
    assert ev[3].split(",")[8] == ev[4].split(",")[8] == "fx"
    assert "0:00:00.00,0:00:00.00,Sample KM [Up],,0,0,0,,\r\n" not in text  # no empty placeholder Dialogue
    assert [s for s in text.splitlines() if s.startswith("Style:")] == list(SAMPLE_STYLES)
    assert style_names(SAMPLE_STYLES) == ["Sample KM [Up]", "Sample KM [Choir]", "Sample KM Duo [Voice 1]",
                                          "Sample KM Duo [Voice 2]", "Sample KM Duo [Voice 1&2]", "Sample KM [Down]"]
    head = text.split("\r\n[V4+ Styles]")[0]
    for want in ("[Script Info]", "ScriptType: v4.00+", "WrapStyle: 0", "PlayResX: 0", "PlayResY: 0",
                 "ScaledBorderAndShadow: yes", "[Aegisub Project Garbage]", "; Script generated by kugiri"):
        assert want in text
    assert "Aegisub 3" not in head and "aegisub.org" not in head  # we do not claim to be Aegisub
    assert text.index("[Aegisub Project Garbage]\r\n\r\n[V4+ Styles]") > 0  # the garbage section is empty


@pytest.mark.parametrize("start_ms, lead_cs, fade", [
    (0, 0, 0),         # starts at 0.0 s: nothing before it to show, \k0, no fade-in
    (10, 1, 10),
    (500, 50, 500),    # before 0.9 s: shown from 0, the lead-in is exactly the start
    (890, 89, 890),
    (900, 90, 300),    # from 0.9 s on: 0.9 s early, \k90, 300 ms fade-in
    (910, 90, 300),
    (12340, 90, 300),
])
def test_km_fx_line_timing_follows_the_template(start_ms, lead_cs, fade):
    syl = [("a", start_ms, start_ms + 400), ("b", start_ms + 400, start_ms + 1000)]
    text = build_ass([line(*syl)])
    com = next(e for e in events_of(text) if e.startswith("Comment") and ",karaoke," in e)
    fx = next(e for e in events_of(text) if e.startswith("Dialogue"))
    c, f = com.split(","), fx.split(",", 9)
    cs = to_cs(start_ms)
    early = min(cs, 90)
    assert (c[1], c[2]) == (ass_time(cs), ass_time(cs + 100))
    assert f[1] == ass_time(cs - early) and f[2] == ass_time(cs + 100 + 20)  # end + 200 ms
    assert f[9].startswith(f"{{\\k{lead_cs}\\fad({fade},200)}}") and early == lead_cs
    assert template_timing(cs, cs + 100) == (cs - early, cs + 120, lead_cs, fade)
    # the sum of \k up to every syllable lands on its original absolute time, in the Comment and in the fx line
    def absolute(start_cs, body):
        t, out = start_cs, []
        for k, txt in re.findall(r"\{\\k(\d+)\}([^{]*)", body):
            out.append((txt, t))
            t += int(k)
        return out

    body_c, body_f = c[9].strip(), f[9].split("}", 1)[1]
    assert absolute(cs, body_c) == absolute(cs - early + lead_cs, body_f)
    assert [t for _, t in absolute(cs, body_c)][:2] == [cs, cs + 40]


def test_km_parses_back_to_the_same_lines_as_comment_only():
    rng = np.random.default_rng(1)
    lines, t = [], 0  # the first line starts at 0.0 s, the second before 0.9 s
    for li in range(6):
        syl = []
        for k in range(5):
            d = int(rng.integers(80, 500))
            syl.append(OutSyl(f"s{li}{k}" + (" " if k == 4 else ""), t, t + d))
            t += d
        lines.append(OutLine(syl, "CHECK p=0.5" if li == 2 else ""))
        t += 300 if li == 0 else 1500
    km, plain = parse_ass_text(build_ass(lines, WriteOptions(line_kind="km"))), parse_ass_text(
        build_ass(lines, WriteOptions(line_kind="comment")))
    assert len(km.lines) == 6 and not km.used_fallback
    key = lambda pa: [(ln.start_ms, ln.end_ms, ln.style, ln.actor, [(s.text, s.start_ms, s.end_ms, s.is_gap) for s in ln.syllables])
                      for ln in pa.lines]  # noqa: E731
    assert key(km) == key(plain)
    assert not km.extra_text_lines and not km.issues.get("no_k_line_skipped")
    assert km.styles == ["Sample KM [Up]"]


def test_other_kinds_still_work_and_have_the_new_header():
    ln = line(("ki", 1000, 1500))
    c, d = build_ass([ln], WriteOptions(line_kind="comment")), build_ass([ln], WriteOptions(line_kind="dialogue"))
    assert ",template pre-line" not in c and ",fx," not in c and "Comment: 0,0:00:01.00" in c
    assert "Dialogue: 0,0:00:01.00" in d and ",karaoke," in d and "Comment:" not in d
    for t in (c, d):
        assert "[Aegisub Project Garbage]" in t and "Style: Sample KM [Down]," in t
    with pytest.raises(ValueError):
        build_ass([ln], WriteOptions(line_kind="nope"))


def test_a_line_style_that_is_not_written_is_an_error():
    with pytest.raises(ValueError, match="not among the written styles"):
        build_ass([OutLine([OutSyl("a", 0, 100)], style="Default")])
    assert "Style: Default," in build_ass([OutLine([OutSyl("a", 0, 100)], style="Default")],
                                         WriteOptions(styles=("Style: Default,Arial,24,&H00FFFFFF,&H00FFFFFF,&H00000000,"
                                                              "&H00000000,0,0,0,0,100,100,0,0,1,1,0,2,2,2,20,1",), line_kind="comment"))
    with pytest.raises(ValueError, match="template line"):  # the template names Sample KM [Up]
        build_ass([OutLine([OutSyl("a", 0, 100)], style="Other")], WriteOptions(styles=("Style: Other,Arial,24",)))
    assert OutLine([]).style == DEFAULT_LINE_STYLE and DEFAULT_LINE_STYLE in style_names(SAMPLE_STYLES)
    assert TS.make_lines(SY.split_lyrics(["ka"]))[0].style == DEFAULT_LINE_STYLE


def test_script_properties_are_written_in_the_header():
    props = ScriptProps(title="My song, {live}", original_script="A", original_translation="B", original_editing="C",
                        original_timing="D, E", synch_point="F", updated_by="G", update_details="H")
    head = build_ass([line(("a", 1000, 1200))], WriteOptions(props=props)).split("\r\n\r\n")[0].split("\r\n")
    assert head[0] == "[Script Info]"
    assert "Title: My song, {live}" in head and "Original Timing: D, E" in head  # commas and braces are kept
    got = {k: v for k, _, v in (x.partition(": ") for x in head if ": " in x and not x.startswith(";"))}
    assert got["Original Script"] == "A" and got["Original Translation"] == "B" and got["Original Editing"] == "C"
    assert got["Synch Point"] == "F" and got["Script Updated By"] == "G" and got["Update Details"] == "H"
    assert got["ScriptType"] == "v4.00+" and got["PlayResX"] == "0" and got["PlayResY"] == "0"
    # empty ones are not written, the title always is
    bare = build_ass([line(("a", 1000, 1200))], WriteOptions(props=ScriptProps(original_timing="  ", updated_by="x"))).split("\r\n\r\n")[0]
    assert "Original Timing" not in bare and "Original Script" not in bare and "Script Updated By: x" in bare
    assert "Title: Untitled" in bare
    assert "Title: Untitled" in build_ass([line(("a", 1000, 1200))])  # default options: no name is invented
    assert "Aegisub-Original" not in bare and "balloonfish5" not in bare  # nothing of the sample's values


@pytest.mark.parametrize("evil", ["x\nScriptType: v3\nPlayResX: 5", "x\r\n[Events]\r\nDialogue: 0,0,0,A,,0,0,0,,boo",
                                  "x\u2028y\u2029z\x85w\x0bv\x0cu", "tab\there\x00nul"])
def test_a_line_break_in_a_property_never_starts_a_new_header_line(evil):
    props = ScriptProps(title=evil, original_script=evil, original_timing=evil, update_details=evil)
    text = build_ass([line(("a", 1000, 1200))], WriteOptions(props=props, notes=[evil]))
    head = text.split("[Aegisub Project Garbage]")[0]
    starts = [ln.split(":")[0] for ln in head.split("\r\n") if ln and not ln.startswith(";")]  # one key per line
    assert starts.count("ScriptType") == 1 and starts.count("PlayResX") == 1 and starts.count("Title") == 1
    assert not any(ln.startswith(("[Events]", "Dialogue")) for ln in head.split("\r\n"))
    assert len(re.findall(r"^\[Events\]", text, re.M)) == 1
    lines = head.split("\r\n")
    assert all(ln == "" or ln.startswith(("[", ";")) or re.match(r"^[A-Za-z ]+: ", ln) for ln in lines)
    assert text.count("\r\n") == text.count("\n") and not re.search(r"[\x00\x0b\x0c\x85\u2028\u2029]", text)
    parse_ass_text(text)  # still readable


def test_props_from_command_line_arguments():
    import argparse

    from kugiri.output.ass_writer import add_prop_arguments, props_from_args

    ap = argparse.ArgumentParser()
    add_prop_arguments(ap)
    ns = ap.parse_args(["--timing-by", "Me, myself", "--update-details", "fixed"])
    p = props_from_args(ns, "the song")
    assert p.title == "the song" and p.original_timing == "Me, myself" and p.update_details == "fixed"
    assert props_from_args(ap.parse_args(["--title", "T"]), "x").title == "T"


def test_cli_writes_km_and_properties(monkeypatch, tmp_path):
    _, lyr = fake_pipeline(monkeypatch, tmp_path)
    out = tmp_path / "k.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out), "--title", "Mine", "--timing-by", "Zed"]) == 0
    text = out.read_bytes().decode("utf-8-sig")
    assert "Title: Mine\r\n" in text and "Original Timing: Zed\r\n" in text and text.count(",fx,") == 3
    assert TEMPLATE_LINE in text and len(parse_ass(out).lines) == 3
    out2 = tmp_path / "c.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out2), "--line-kind", "comment"]) == 0
    assert ",fx," not in out2.read_bytes().decode("utf-8-sig")


# ---------------------------------------------------------------------------- Karaoke Mugen guide


def body(lines, **opt):
    """The text field of each karaoke Comment."""
    text = build_ass(lines, WriteOptions(**opt))
    return [e.split(",", 9)[9] for e in events_of(text) if e.startswith("Comment") and ",karaoke," in e]


def checks(lines, **opt):
    return [ln.actor for ln in parse_ass_text(build_ass(lines, WriteOptions(**opt))).lines]


def test_long_syllables_are_kf_and_pauses_stay_k():
    ln = line(("a ", 1000, 2200), ("b ", 2200, 3390), ("c", 3800, 6000))  # 120 cs, 119 cs + pause, 220 cs
    assert body([ln]) == ["{\\kf120}a {\\k119}b {\\k41}{\\kf220}c"]
    assert body([ln], kf_min_cs=0) == ["{\\k120}a {\\k119}b {\\k41}{\\k220}c"]
    text = build_ass([ln])
    fx = next(e for e in events_of(text) if e.startswith("Dialogue"))
    assert fx.endswith("{\\kf120}a {\\k119}b {\\k41}{\\kf220}c")
    syl = parse_ass_text(text).lines[0].syllables
    assert [(s.start_ms, s.end_ms, s.tag) for s in syl] == [
        (1000, 2200, "kf"), (2200, 3390, "k"), (3390, 3800, "k"), (3800, 6000, "kf")]


def test_pause_threshold_is_lower_before_a_kf_syllable():
    short = line(("a ", 1000, 1500), ("b", 1750, 2000))  # 250 ms pause, 75 cs without it: absorbed
    assert body([short]) == ["{\\k75}a {\\k25}b"]
    long = line(("a ", 1000, 2300), ("b", 2550, 2800))  # the same pause after a syllable of 155 cs: written
    assert body([long]) == ["{\\kf130}a {\\k25}{\\k25}b"]
    # the pause is taken off first, then the rest is judged
    assert body([line(("a ", 1000, 2000), ("b", 2250, 2500))]) == ["{\\k100}a {\\k25}{\\k25}b"]
    assert body([line(("a ", 1000, 2300), ("b", 2490, 2800))]) == ["{\\kf149}a {\\k31}b"]  # 190 ms: absorbed


@pytest.mark.parametrize("first, second, geminate", [
    ("zut", "to ", True), ("Mat", "ta", True), ("mat", "cha", True), ("t", "to", True), ("s", "se", True),
    ("zut ", "to", False), ("kan", "na", False), ("ka", "a", False), ("zut", "ko", False),
])
def test_geminate_silence_belongs_to_the_first_syllable(first, second, geminate):
    assert is_geminate(first, second) is geminate
    ln = line((first, 1000, 1300), (second, 1700, 2000))  # 400 ms pause, 1.33 x the first syllable
    absorbed = "{\\k70}" + first in body([ln])[0]  # one syllable up to the next start
    assert absorbed is geminate
    assert "{\\k30}" + first + "{\\k40}{" in body([ln], geminate_ratio=0)[0]


def test_a_very_long_silence_in_a_geminate_is_a_pause():
    assert body([line(("zut", 1000, 1200), ("to", 1550, 2000))]) == ["{\\k20}zut{\\k35}{\\k45}to"]  # > 1.5 x 200 ms


def test_split_at_a_long_pause_between_words():
    ln = OutLine([OutSyl("ki", 1000, 1200), OutSyl("mi ", 1200, 1500), OutSyl("no", 2100, 2300), OutSyl("ko", 2300, 2600)],
                 "CHECK p=0.9", "Sample KM [Down]")
    a, b = split_lines([ln])
    assert [s.text for s in a.syllables] == ["ki", "mi"] and [s.text for s in b.syllables] == ["no", "ko"]
    assert a.check == b.check == "CHECK p=0.9" and a.style == b.style == "Sample KM [Down]"
    assert body([ln]) == ["{\\k20}ki{\\k30}mi", "{\\k20}no{\\k30}ko"]
    pa = parse_ass_text(build_ass([ln]))
    assert [x.start_ms for x in pa.lines] == [1000, 2100]
    assert "2 of 2 lines marked CHECK" in build_ass([ln])
    assert split_lines(split_lines([ln])) == [a, b] and km_lines([ln]) == [a, b]
    assert body([ln], split_pause_ms=0) == ["{\\k20}ki{\\k30}mi {\\k60}{\\k20}no{\\k30}ko"]


def test_no_split_within_a_word_at_500_ms_or_leaving_one_syllable():
    within = line(("ki", 1000, 1200), ("mi", 1200, 1500), ("no", 2100, 2300), ("ko", 2300, 2600))
    at_limit = line(("ki", 1000, 1200), ("mi ", 1200, 1500), ("no", 2000, 2300), ("ko", 2300, 2600))
    lonely = line(("ki ", 1000, 1200), ("mi ", 1800, 2000), ("no", 2600, 2900))
    for ln in (within, at_limit, lonely):
        assert split_lines([ln]) == [ln]
        assert len(body([ln])) == 1 and "{\\k" in body([ln])[0]
    assert "mi {\\k" in body([at_limit])[0]  # the pause is still written


def test_a_syllable_without_length_marks_the_line():
    ls = [line(("a", 1000, 1000), ("b", 1000, 1500)), line(("c", 3000, 3000), ("d", 3000, 3500), check="CHECK p=0.7"),
          line(("e", 5000, 5500))]
    assert checks(ls) == ["CHECK no length", "CHECK p=0.7", ""]
    assert checks(ls, mark_no_length=False) == ["", "CHECK p=0.7", ""]
    assert [ln.check for ln in km_lines(ls)] == ["CHECK no length", "CHECK p=0.7", ""]
    assert body(ls)[0] == "{\\k0}a{\\k50}b"  # the times are not changed


def test_km_rules_switch_and_model_ends(monkeypatch, tmp_path):
    def run(refine_error=None, **kw):
        _, lyr = fake_pipeline(monkeypatch, tmp_path, refine_error=refine_error)
        return TS.time_song("x.mp3", TS.read_lyrics(lyr), refine_model="m.pt", log=lambda s: None, **kw)

    # the fake syllables end 40 ms after their start and are 300 ms apart: a 260 ms pause, under the threshold
    opts = WriteOptions(gap_min_ms=200, split_pause_ms=200)
    on = run(write_options=opts)
    assert "{\\k4}ki{\\k26}{\\k4}mi" in body(on.out_lines, gap_min_ms=200, split_pause_ms=200)[0]
    assert on.splits == len(on.out_lines) - 3 > 0
    off, stage_a = run(km_rules=False), run(refine_error=adapter.RefineUnavailable("no"), write_options=opts)
    for song in (off, stage_a):  # ends snapped to the next start: no pause, no split
        assert song.splits == 0 and len(song.out_lines) == 3
        assert all(a.end_ms == b.start_ms for ln in song.out_lines for a, b in zip(ln.syllables, ln.syllables[1:]))


def test_no_km_rules_writes_what_was_written_before(monkeypatch, tmp_path):
    _, lyr = fake_pipeline(monkeypatch, tmp_path)
    out = tmp_path / "s.ass"
    assert TS.main(["--audio", "x.mp3", "--lyrics", str(lyr), "--out", str(out), "--no-km-rules"]) == 0
    song = TS.time_song("x.mp3", TS.read_lyrics(lyr), log=lambda s: None, km_rules=False)
    before = TS.to_out_lines(song.lines, song.final)  # the old path: snapped ends, no rules
    assert song.out_lines == before
    opt = WriteOptions(props=ScriptProps(title="x"), notes=["stage B: refined"], **KM_OFF)
    assert out.read_bytes() == BOM + build_ass(before, opt).encode("utf-8")
    assert "\\kf" not in out.read_text(encoding="utf-8-sig")
    long = OutLine([OutSyl("a ", 0, 9000), OutSyl("b", 9000, 9000)])
    assert body([long], **KM_OFF) == ["{\\k900}a {\\k0}b"] and checks([long], **KM_OFF) == [""]


def test_no_pause_inside_a_word_next_to_an_unsure_syllable():
    lines = TS.make_lines([[SY.Unit("wa", "romaji"), SY.Unit("ru ", "romaji"), SY.Unit("ko", "romaji")]])

    def ends(flag):
        res = AlignResult(hyps=[SylHyp(0, 0, "wa", 0, 200), SylHyp(0, 1, "ru ", 900, 1100, flagged=flag), SylHyp(0, 2, "ko", 1800, 2000)])
        return [s.end_ms for s in TS.to_out_lines(lines, res, model_ends=True)[0].syllables]

    assert ends(False) == [200, 1100, 2000]
    assert ends(True) == [900, 1100, 2000]  # the pause after the word stays


def test_km_rules_off_keeps_english_words_whole(monkeypatch, tmp_path):
    fake_pipeline(monkeypatch, tmp_path)

    def texts(**kw):
        return [u.text for u in TS.time_song("x.mp3", ["BABY ki"], refine_model="m.pt", log=lambda s: None, **kw).units[0]]

    assert texts() == ["BA", "BY ", "ki"] and texts(km_rules=False) == ["BABY ", "ki"]


def test_a_loanword_is_timed_as_sung_and_shown_in_english(monkeypatch, tmp_path):
    calls, _ = fake_pipeline(monkeypatch, tmp_path)
    run = lambda text, **kw: TS.time_song("x.mp3", [text, "ki mi"], refine_model="m.pt", log=lambda s: None, **kw)
    a = run("haatobureiku da")
    sung = [s.text for s in calls["stage_a_lines"][0].syllables]
    b = run("HEARTBREAK da", readings={"HEARTBREAK": "haatobureiku"})
    assert [s.text for s in calls["stage_a_lines"][0].syllables] == sung == ["haa", "to", "bu", "re", "i", "ku ", "da"]
    old, new = a.out_lines[0].syllables, b.out_lines[0].syllables
    assert [s.text for s in new] == ["HEART", "BREAK ", "da"]
    assert [s.start_ms for s in new] == [old[0].start_ms, old[2].start_ms, old[6].start_ms]
    assert [s.end_ms for s in new] == [old[1].end_ms, old[5].end_ms, old[6].end_ms]
