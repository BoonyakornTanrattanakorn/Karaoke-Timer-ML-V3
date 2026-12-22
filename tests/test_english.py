"""English words -> syllables."""

import pytest

from kugiri.output import english as E
from kugiri.output import syllabify as SY


@pytest.mark.parametrize("word,cut", [
    ("BABY", "BA|BY"), ("CHOCOLATE", "CHO|CO|LA|TE"), ("LOVE", "LOVE"), ("BED", "BE|D"), ("NEVER", "NE|VER"),
    ("Everybody,", "E|very|bo|dy,"), ("(SMILE)", "(SMILE)"), ("DON\u2019T", "DON\u2019T"), ("OH-OH", "OH-|OH"), ("???", "???"),
])
def test_words_are_cut_as_karaoke_mugen_does(word, cut):
    assert "|".join(E.split_english(word)) == cut


@pytest.mark.parametrize("word,cut", [
    ("make", "make"), ("water", "wa|ter"), ("hungry", "hun|gry"), ("little", "lit|tle"), ("wanted", "wan|ted"),
    ("jumped", "jumped"), ("boxes", "bo|xes"), ("beyond", "be|yond"), ("didn't", "did|n't"), ("station", "sta|tion"),
    ("piano", "pi|a|no"), ("queen", "queen"), ("tsk", "tsk"),
])
def test_spelling_rule_for_words_nobody_timed(word, cut):
    assert "|".join(E.guess_split(word)) == cut


def test_pieces_always_join_to_the_word():
    for w in ("\u0130stanbul", "STRA\u00dfE", "caf\u00e9", "Xx-", "-", "rock'n'roll", "A", "y", "yyy", "eee", "que", "don't!!", *list(E.km_words()[0])[:3000]):
        assert "".join(E.split_english(w)) == w and all(E.split_english(w))


def test_missing_word_list_falls_back_to_the_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "WORDS_FILE", tmp_path / "none.tsv")
    E.km_words.cache_clear()
    try:
        assert E.split_english("BABY") == ["BA", "BY"]
    finally:
        E.km_words.cache_clear()


def test_lines_with_english():
    cut = lambda t, **k: [u.text for u in SY.split_line(t, **k)]
    assert cut("BABY kimi no HEAVEN") == ["BA", "BY ", "ki", "mi ", "no ", "HEA", "VEN"]
    assert cut("BABY kimi", english="whole") == ["BABY ", "ki", "mi"]
    assert cut("kimi to randevuu") == ["ki", "mi ", "to ", "ran", "de", "vuu"]


@pytest.mark.parametrize("word,sung,shown", [
    ("HEARTBREAK", "haa to bu re i ku", "HEART//BREAK///"), ("BED", "bed do", "BE/D"), ("FLOWER", "fu ra waa", "FLO//WER"),
    ("LANTERN", "ran tan", "LAN/TERN"), ("ROSES", "ro o zu", "RO//SES"), ("DREAM", "do ri i mu", "DREAM///"),
    ("BEAUTIFUL", "byuu ti", "BEAU/TIFUL"), ("ONE", "wan", "ONE"),
])
def test_english_is_laid_over_the_sung_syllables(word, sung, shown):
    assert "/".join(E.fit_to_sounds(word, sung.split())) == shown


def test_readings_show_english_and_keep_what_is_sung():
    units = SY.split_line('"BED," no FLOWER ga', readings={"BED": "beddo", "FLOWER": "furawaa"})
    assert "".join(u.text for u in units) == '"BED," no FLOWER ga'
    assert [u.say or u.text.strip() for u in units] == ["bed", "do", "no", "fu", "ra", "waa", "ga"]
