from __future__ import annotations

from pathlib import Path

import pytest

from kugiri.config import KMBASE_DIR
from kugiri.data.ass import decode_ass, parse_ass, parse_ass_text, parse_time

HEADER = """\ufeff[Script Info]
Title: test

[V4+ Styles]
Format: Name, Fontname
Style: Sample KM [Up],Arial

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

TEMPLATE = (
    "Comment: 0,0:00:00.00,0:00:00.00,Sample KM [Up],,0,0,0,template pre-line all keeptags,"
    '!retime("line",$start < 900 and -$start or -900,200)!{\\k90\\fad(300,200)}\n'
)
LINE1 = (
    "Comment: 0,0:00:25.55,0:00:29.88,Sample KM [Up],,0,0,0,karaoke,"
    "{\\k67}na{\\k65}ni {\\k66}wo {\\k34}mo{\\k24}to{\\kf177}me\n"
)
FX1 = (
    "Dialogue: 0,0:00:24.65,0:00:30.08,Sample KM [Up],,0,0,0,fx,"
    "{\\k90\\fad(300,200)}{\\k67}na{\\k65}ni {\\k66}wo {\\k34}mo{\\k24}to{\\kf177}me\n"
)
GAP_LINE = (
    "Comment: 0,0:00:58.55,0:01:08.43,Duo,Bob,0,0,0,karaoke,"
    "{\\k33}ya{\\kf183}de{\\k35} {\\k28}na\n"
)
COMBINED = (
    "Comment: 0,0:01:00.00,0:01:02.00,MMJ! - Choir,,0,0,0,karaoke,"
    "{\\k20\\fad(100,100)}ha{\\c&H20CB6C&}{\\k30}MMJ!{\\c}{\\K50}yo\\N{\\ko100}x\n"
)
LEGEND = "Comment: 0,0:00:00.00,0:00:05.00,COLOR CODE,,0,0,0,karaoke,Miku = {\\c&HFF0000&}blue\n"
KANJI = "Comment: 0,0:00:25.55,0:00:29.88,Default - kanji,,0,0,0,,{\\k67}何{\\k65}を{\\k66}求め\n"


def test_basic_line_and_fx_ignored():
    p = parse_ass_text(HEADER + TEMPLATE + LINE1 + FX1)
    assert len(p.lines) == 1 and not p.used_fallback
    ln = p.lines[0]
    assert (ln.start_ms, ln.end_ms, ln.style, ln.line_id) == (25550, 29880, "Sample KM [Up]", 0)
    assert [s.text for s in ln.syllables] == ["na", "ni ", "wo ", "mo", "to", "me"]
    assert ln.text == "nani wo motome"
    assert ln.syllables[0].start_ms == 25550 and ln.syllables[0].end_ms == 26220
    assert ln.syllables[-1].tag == "kf" and ln.syllables[-1].end_ms == 29880
    assert all(a.end_ms == b.start_ms for a, b in zip(ln.syllables, ln.syllables[1:]))
    assert p.k_sum_diffs_ms == [0]
    assert p.styles == ["Sample KM [Up]"]
    assert "sum_k_ne_line_dur" not in p.issues


def test_gap_syllable_and_actor():
    p = parse_ass_text(HEADER + GAP_LINE)
    ln = p.lines[0]
    assert ln.actor == "Bob"
    gap = ln.syllables[2]
    assert gap.text == " " and gap.is_gap and gap.end_ms - gap.start_ms == 350
    assert not ln.syllables[0].is_gap
    # sum of k = 33+183+35+28 = 279 cs = 2790 ms, line is 9880 ms long
    assert p.k_sum_diffs_ms == [2790 - 9880]
    assert p.issues["sum_k_ne_line_dur"] == 1


def test_combined_tags_and_multi_k():
    p = parse_ass_text(HEADER + COMBINED)
    syl = p.lines[0].syllables
    # {\k20\fad}ha, {\k30}MMJ! (colour tags ignored), {\K50}yo + \N -> space, {\ko100}x
    assert [s.text for s in syl] == ["ha", "MMJ!", "yo ", "x"]
    assert [s.end_ms - s.start_ms for s in syl] == [200, 300, 500, 1000]
    assert [s.tag for s in syl] == ["k", "k", "kf", "ko"]
    assert p.issues["linebreak_escape"] == 1


def test_multiple_k_in_one_block_emits_gap():
    text = HEADER + "Comment: 0,0:00:01.00,0:00:12.00,S,,0,0,0,karaoke,{\\k1000\\k0\\align(2)}ALL \n"
    p = parse_ass_text(text)
    syl = p.lines[0].syllables
    assert [(s.text, s.start_ms, s.end_ms, s.is_gap) for s in syl] == [
        ("", 1000, 11000, True),
        ("ALL ", 11000, 11000, False),
    ]
    assert p.issues["multi_k_in_block"] == 1 and p.issues["zero_duration_syllable"] == 1


def test_legend_line_skipped_and_unknown_and_negative_tags():
    text = HEADER + LEGEND + "Comment: 0,0:00:01.00,0:00:02.00,S,,0,0,0,karaoke,{\\kt10}a{\\k-5}b{\\kfx}c{\\kF20}d\n"
    p = parse_ass_text(text)
    assert p.issues["no_k_line_skipped"] == 1
    assert len(p.lines) == 1
    assert p.issues["unknown_k_tag"] == 2  # \kt and \kfx
    assert p.issues["negative_duration"] == 1
    assert p.issues["k_tag_missing_number"] == 1
    assert [s.tag for s in p.lines[0].syllables] == ["k", "k", "k", "kf"]


def test_fallback_to_dialogue_when_no_karaoke_comments():
    text = HEADER + TEMPLATE + FX1 + (
        "Dialogue: 0,0:00:10.00,0:00:12.00,S,,0,0,0,,{\\k100}a{\\k100}b\n"
        "Dialogue: 0,0:00:13.00,0:00:14.00,S,,0,0,0,,no tags here\n"
    )
    p = parse_ass_text(text)
    assert p.used_fallback
    assert [ln.text for ln in p.lines] == ["ab"]
    assert p.issues["no_k_line_skipped"] == 1


def test_no_lines_at_all():
    p = parse_ass_text(HEADER + TEMPLATE)
    assert p.lines == [] and p.issues["no_karaoke_lines"] == 1


def test_extra_text_lines_and_sorting_and_overlap():
    later = LINE1.replace("0:00:25.55", "0:00:23.00").replace("0:00:29.88", "0:00:26.00")
    p = parse_ass_text(HEADER + TEMPLATE + LINE1 + later + KANJI + LEGEND)
    assert [ln.start_ms for ln in p.lines] == [23000, 25550]
    assert [ln.line_id for ln in p.lines] == [1, 0]  # source order index survives sorting
    assert p.issues["overlapping_lines"] == 1  # sung span 23000-27330 overlaps 25550 (same style)
    assert p.extra_text_lines == [(25550, 29880, "Default - kanji", "何を求め")]


def test_time_and_decoding():
    assert parse_time("0:01:02.50") == 62500
    assert parse_time("00:00:00.00") == 0
    assert parse_time("nope") is None
    assert decode_ass("あ".encode("utf-8-sig")) == ("あ", "utf-8-sig")
    assert decode_ass("あ".encode("utf-8")) == ("あ", "utf-8")
    assert decode_ass("あいう".encode("cp932")) == ("あいう", "cp932")


def test_parse_ass_file_and_missing(tmp_path: Path):
    f = tmp_path / "a.ass"
    f.write_bytes((HEADER + LINE1).encode("utf-8"))  # HEADER starts with a BOM char already
    p = parse_ass(f)
    assert p.encoding == "utf-8-sig" and len(p.lines) == 1
    with pytest.raises(FileNotFoundError):
        parse_ass(tmp_path / "missing.ass")


@pytest.mark.skipif(not (KMBASE_DIR / "lyrics").exists(), reason="karaokebase not downloaded")
def test_real_file():
    f = KMBASE_DIR / "lyrics" / "000740e9-e3d0-4ce9-b029-437b9ef500fd.ass"
    if not f.exists():
        pytest.skip("sample file not present")
    p = parse_ass(f)
    assert len(p.lines) == 11 and p.lines[0].start_ms == 25550 and not p.used_fallback
