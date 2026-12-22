"""Karaoke Mugen's spelling rules (suggestions need the converter's dictionary)."""

import pytest

from kugiri.app import guidelines as G
from kugiri.app import lyrics as LY

FILL = "kimi no namae wo yobu yo\nsora ni wa hoshi ga aru\n"  # makes the song Japanese


def one(line):
    p = G.apply_guidelines(LY.prepare_lyrics(FILL + line))
    return p.lines[2]


@pytest.mark.parametrize("raw,text", [
    ("yume o miteru", "yume wo miteru"), ("mirai e", "mirai he"), ("mirai e to", "mirai he to"),
    ("te o te o", "te wo te wo"), ("o hana", "o hana"), ("e? nani", "e? nani"), ("hora, o hana", "hora, o hana"),
    ("Kimi no Koe", "kimi no koe"),
    ("Baby don't stop! hoshi", "BABY DON'T STOP! hoshi"), ("I love you, kimi dake", "I LOVE YOU, kimi dake"),
    ("kimi no you ni love shitai", "kimi no you ni LOVE shitai"), ("LOVE no STORY", "LOVE no STORY"),
    ("I want to be free", "I WANT TO BE FREE"),
])
def test_certain_changes_are_made(raw, text):
    ln = one(raw)
    assert ln.text == text and (ln.kind == "cleaned") == (raw != text) and bool(ln.note) == (raw != text)


def test_topic_particle_ha_only_if_the_text_never_writes_wa():
    raw = "kimi ha doko\nboku ha koko\nsora no iro"
    assert G.apply_guidelines(LY.prepare_lyrics(raw)).sung[:2] == ["kimi wa doko", "boku wa koko"]
    assert G.apply_guidelines(LY.prepare_lyrics(raw + "\nsore wa ne")).sung[0] == "kimi ha doko"


def test_scattered_letters_are_not_particles():
    assert one("ki\uffa0\uffa0e").text == "ki e"


def test_lyrics_in_capitals_are_lowered():
    p = G.apply_guidelines(LY.prepare_lyrics("KIMI NO NAMAE WO YOBU\nSORA NI HOSHI GA ARU\nLOVE SONG"))
    assert p.sung == ["kimi no namae wo yobu", "sora ni hoshi ga aru", "LOVE SONG"]


def test_an_english_song_is_left_alone():
    raw = "Hello darkness my old friend\nI've come to talk with you again"
    p = G.apply_guidelines(LY.prepare_lyrics(raw))
    assert p.sung == raw.split("\n") and not p.needs_review


def test_long_lines_are_pointed_out():
    assert "Long line" in one("kimi no namae wo yobu koe ga kikoeru yoru no sora ni hoshi ga").warn


def test_accept_replaces_whole_words_only():
    s = LY.Suggestion("doa", "DOOR")
    assert G.accept("doa doara, (doa)", s) == "DOOR doara, (DOOR)"
    assert G.accept(G.accept("doa, doara", s), LY.Suggestion("DOOR", "doa")) == "doa, doara"


def test_apostrophe_is_suggested():
    ln = one("konya mo hitori")
    assert ln.text == "konya mo hitori" and [(s.old, s.new) for s in ln.suggestions] == [("konya", "kon'ya")]


@pytest.mark.parametrize("romaji,kana", [("beddo", "ベッド"), ("chokoreeto", "チョコレート"), ("paatii", "パーティー"), ("randevuu", "ランデヴー"),
                                         ("macchi", "マッチ"), ("kyanpasu", "キャンパス"), ("xyz", None)])
def test_katakana(romaji, kana):
    assert G.to_katakana(romaji) == kana


# ------------------------------------------------------------------ with the dictionary

fugashi = pytest.importorskip("fugashi")
pytest.importorskip("unidic_lite")


@pytest.mark.parametrize("word,english", [
    ("beddo", "BED"), ("chokoreeto", "CHOCOLATE"), ("furawaa", "FLOWER"), ("haatobureiku", "HEARTBREAK"), ("doa", "DOOR"),
    ("roozu", "ROSES"), ("tsuu", "TWO"), ("merodii", "MELODY"),
    ("sansuu", ""), ("guro", ""), ("hai", ""), ("sora", ""), ("kimi", ""), ("mai", ""), ("shou", ""), ("yume", ""),
])
def test_loanwords(word, english):
    assert G.loanword(word) == english


def test_loanwords_are_suggested_not_applied():
    ln = one("beddo no doa")
    assert ln.text == "beddo no doa" and [(s.old, s.new) for s in ln.suggestions] == [("beddo", "BED"), ("doa", "DOOR")]
    assert G.accept_all(LY.PreparedLyrics([ln])).sung == ["BED no DOOR"]


def test_readings_of_accepted_words():
    S = LY.Suggestion
    assert G.readings([S("beddo", "BED"), S("konya", "kon'ya"), S("Tokyo", "TOKYO"), S("haato bureiku", "HEART BREAK"),
                       S("love", "LOVE")]) == {"BED": "beddo", "TOKYO": "tokyo"}
    assert [s.new for s in one("tobe! wan tsuu").suggestions] == ["ONE", "TWO"] and not one("wan wan naku").suggestions
