"""Tests for kugiri.data.mora (romaji / kana -> phonetic mora tokens)."""

from __future__ import annotations

import random

import pytest

from kugiri.data import mora as M
from kugiri.data.mora import (
    MORA_VOCAB,
    MoraStats,
    kana_to_mora,
    line_to_mora,
    syllable_to_mora,
    vocab_index,
)
from kugiri.types import Line, Syllable


def mk_line(*texts: str) -> Line:
    syls = [Syllable(text=t, start_ms=i * 100, end_ms=(i + 1) * 100, is_gap=not t.strip())
            for i, t in enumerate(texts)]
    return Line(0, 0, len(texts) * 100, "Default", "", syls)


def conv(*texts: str) -> list[list[str]]:
    """Mora lists per non-gap syllable."""
    return [g.mora for g in line_to_mora(mk_line(*texts))]


def one(text: str, nxt: str | None = None) -> list[str]:
    return syllable_to_mora(text, nxt).mora


# --------------------------------------------------------------------------------------
# vocabulary
# --------------------------------------------------------------------------------------


def test_vocab_basic():
    assert len(MORA_VOCAB) == len(set(MORA_VOCAB))
    assert 100 <= len(MORA_VOCAB) <= 140
    assert all(vocab_index[m] == i for i, m in enumerate(MORA_VOCAB))
    for tok in ["a", "ka", "shi", "tsu", "N", "Q", "wo", "kya", "ryo", "fa", "ti", "wi"]:
        assert tok in vocab_index


def test_table_values_in_vocab():
    assert set(M._TABLE.values()) <= set(MORA_VOCAB)
    assert set(M._KANA_BASE.values()) <= set(MORA_VOCAB)
    assert set(M._KANA_FOREIGN.values()) <= set(MORA_VOCAB)


# --------------------------------------------------------------------------------------
# romaji: Hepburn, Kunrei, vowels
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("a", ["a"]), ("ka", ["ka"]), ("shi", ["shi"]), ("chi", ["chi"]), ("tsu", ["tsu"]),
    ("fu", ["fu"]), ("ji", ["ji"]), ("ja", ["ja"]), ("ju", ["ju"]), ("jo", ["jo"]),
    ("kya", ["kya"]), ("gyo", ["gyo"]), ("nya", ["nya"]), ("hyu", ["hyu"]), ("bya", ["bya"]),
    ("pyo", ["pyo"]), ("myu", ["myu"]), ("ryo", ["ryo"]), ("sha", ["sha"]), ("cho", ["cho"]),
    ("wa", ["wa"]), ("wo", ["wo"]), ("ya", ["ya"]), ("yu", ["yu"]), ("yo", ["yo"]),
    ("che", ["che"]), ("she", ["she"]), ("je", ["je"]), ("fa", ["fa"]), ("fo", ["fo"]),
    ("zu", ["zu"]), ("ze", ["ze"]), ("do", ["do"]), ("de", ["de"]), ("bo", ["bo"]),
    ("Ka", ["ka"]), ("SHI", None),  # all-caps is English by convention (see below)
])
def test_hepburn(text, expected):
    if expected is None:
        assert syllable_to_mora(text).english == text
    else:
        assert one(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("si", ["shi"]), ("ti", ["chi"]), ("tu", ["tsu"]), ("hu", ["fu"]), ("zi", ["ji"]),
    ("di", ["ji"]), ("du", ["zu"]), ("dzu", ["zu"]), ("sya", ["sha"]), ("syu", ["shu"]),
    ("syo", ["sho"]), ("tya", ["cha"]), ("tyu", ["chu"]), ("tyo", ["cho"]), ("cya", ["cha"]),
    ("zya", ["ja"]), ("zyu", ["ju"]), ("jya", ["ja"]), ("dya", ["ja"]), ("shya", ["sha"]),
    ("la", ["ra"]), ("lo", ["ro"]),  # "la la la" scat -> r
])
def test_kunrei_and_variants(text, expected):
    assert one(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("rou", ["ro", "u"]), ("kaa", ["ka", "a"]), ("ei", ["e", "i"]), ("oo", ["o", "o"]),
    ("kyou", ["kyo", "u"]), ("ou", ["o", "u"]), ("shii", ["shi", "i"]),
    ("kō", ["ko", "o"]), ("shū", ["shu", "u"]), ("kô", ["ko", "o"]), ("kâ", ["ka", "a"]),
    ("tō", ["to", "o"]), ("ē", ["e", "e"]),
    ("tōkyō", ["to", "o", "kyo", "o"]),
    ("ǎ", ["a"]),  # other diacritics are just stripped
])
def test_long_vowels_one_mora_per_letter(text, expected):
    assert one(text) == expected


def test_decomposed_macron():
    assert one("ko\u0304") == ["ko", "o"]


# --------------------------------------------------------------------------------------
# sokuon
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("kko", ["Q", "ko"]), ("tte", ["Q", "te"]), ("ssa", ["Q", "sa"]), ("ppa", ["Q", "pa"]),
    ("cchi", ["Q", "chi"]), ("tchi", ["Q", "chi"]), ("sshi", ["Q", "shi"]),
    ("ttsu", ["Q", "tsu"]), ("kka", ["Q", "ka"]), ("jja", ["Q", "ja"]),
    ("matte", ["ma", "Q", "te"]), ("zutto", ["zu", "Q", "to"]), ("kitto", ["ki", "Q", "to"]),
    ("bekka", ["be", "Q", "ka"]), ("hassha", ["ha", "Q", "sha"]),
])
def test_sokuon_written_doubled(text, expected):
    assert one(text) == expected


@pytest.mark.parametrize("cons,nxt", [
    ("k", "ko"), ("t", "te"), ("t", "ta "), ("s", "sa"), ("p", "po"), ("c", "chi"),
    ("t", "chi"), ("ts", "tsu"), ("s", "shi"), ("kk", "ka"), ("tt", "to"),
])
def test_sokuon_split_across_syllables(cons, nxt):
    g = line_to_mora(mk_line(cons, nxt))
    assert g[0].mora == ["Q"] and g[0].ok
    assert g[1].mora and g[1].mora[0] not in ("Q",)


def test_split_sokuon_across_space_and_gap():
    g = conv("t ", "", "te")  # gap in between is skipped
    assert g == [["Q"], ["te"]]
    assert one("t", "te") == ["Q"]


def test_lone_consonant_without_duplicate_fails():
    g = line_to_mora(mk_line("k ", "so"))  # a lone "k" that does not double the next onset
    assert g[0].ok is False
    g = line_to_mora(mk_line("t"))  # no next syllable
    assert g[0].ok is False or g[0].mora == []


def test_split_cv_consonant_then_vowel():
    # KM sometimes times the onset consonant separately: "g|a" = ga, credited to the onset syllable
    groups = line_to_mora(mk_line("g", "a", "ka"))
    assert [g.mora for g in groups] == [["ga"], [], ["ka"]]
    assert all(g.ok for g in groups)
    assert conv("i", "k", "e") == [["i"], ["ke"], []]
    assert conv("it", "su", "mo") == [["i"], ["tsu"], ["mo"]]  # "t" belongs to "tsu"
    assert conv("ka", "n", "a", "i") == [["ka"], ["na"], [], ["i"]]


# --------------------------------------------------------------------------------------
# moraic n / m
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sy,expected", [
    (("shi", "n", "ji"), [["shi"], ["N"], ["ji"]]),
    (("n",), [["N"]]),
    (("n ",), [["N"]]),
    (("shinjite",), [["shi", "N", "ji", "te"]]),
    (("minna",), [["mi", "N", "na"]]),
    (("mi", "nna"), [["mi"], ["N", "na"]]),
    (("min", "na"), [["mi", "N"], ["na"]]),
    (("kon'ya",), [["ko", "N", "ya"]]),
    (("n'a",), [["N", "a"]]),
    (("kon'ichiwa",), [["ko", "N", "i", "chi", "wa"]]),
    (("konnichiwa",), [["ko", "N", "ni", "chi", "wa"]]),
    (("konya",), [["ko", "nya"]]),  # written without apostrophe: standard Hepburn reading
    (("kantan",), [["ka", "N", "ta", "N"]]),
    (("sensei",), [["se", "N", "se", "i"]]),
    (("shimbun",), [["shi", "N", "bu", "N"]]),
    (("tempo",), [["te", "N", "po"]]),
    (("sampo",), [["sa", "N", "po"]]),
    (("ko", "n", "ya"), [["ko"], ["N"], ["ya"]]),  # explicit split keeps n+ya = N ya
    (("m", "ba"), [["N"], ["ba"]]),
    (("mm",), [["N"]]),  # hum
    (("hon",), [["ho", "N"]]),
])
def test_moraic_n(sy, expected):
    assert conv(*sy) == expected


def test_n_apostrophe_dash_forms():
    assert one("n'") == ["N"]
    assert one("ten'i") == ["te", "N", "i"]


# --------------------------------------------------------------------------------------
# elision (devoiced vowel written as apostrophe)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("des'", ["de", "su"]), ("sh'te", ["shi", "te"]), ("tash'", ["ta", "shi"]),
    ("nak'", ["na", "ku"]), ("its'", ["i", "tsu"]), ("bok'", ["bo", "ku"]),
])
def test_elision(text, expected):
    assert one(text) == expected


# --------------------------------------------------------------------------------------
# held notes, hyphens, interjections
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sy,expected", [
    (("a~",), [["a"]]), (("~",), [[]]), (("ra~ ",), [["ra"]]), (("wo~",), [["wo"]]),
    (("ra- ", "ra"), [["ra", "a"], ["ra"]]),          # hyphen before a word break: long vowel
    (("ra-", " ra"), [["ra", "a"], ["ra"]]),
    (("a-",), [["a", "a"]]),                        # hyphen at end of line: long vowel
    (("shi-", "nai"), [["shi"], ["na", "i"]]),      # hyphen directly joined to next: separator
    (("la-", "la-", "la"), [["ra"], ["ra"], ["ra"]]),
    (("-sa",), [["sa"]]),
    (("ah~",), [["a"]]), (("Oh",), [["o"]]), (("OH",), [["o"]]), (("uh",), [["u"]]),
    (("AH",), [["a"]]), (("OOH",), [["o", "o"]]), (("A",), [["a"]]), (("I",), [["i"]]),
])
def test_held_notes_and_hyphens(sy, expected):
    assert conv(*sy) == expected


def test_interjection_h_is_not_a_split_onset():
    assert conv("oh-", "oh-", "oh") == [["o"], ["o"], ["o"]]
    assert conv("ah", "ha") == [["a"], ["ha"]]


# --------------------------------------------------------------------------------------
# English
# --------------------------------------------------------------------------------------


def test_english_uppercase_convention():
    g = line_to_mora(mk_line("ROCK ", "YOU ", "BA", "BY "))
    assert [(x.mora, x.english, x.ok) for x in g] == [
        ([], "ROCK", True), ([], "YOU", True), ([], "BA", True), ([], "BY", True)]


def test_english_uppercase_even_if_it_parses_as_romaji():
    g = line_to_mora(mk_line("MO ", "RE ", "MO ", "RE"))
    assert [x.english for x in g] == ["MO", "RE", "MO", "RE"]
    assert all(x.mora == [] for x in g)


def test_english_contractions_and_punct_stripped():
    g = line_to_mora(mk_line("LET'S ", "GO!"))
    assert [x.english for x in g] == ["LET'S", "GO"]
    g = line_to_mora(mk_line("don't ", "stop,"))
    assert [(x.english, x.ok) for x in g] == [("don't", True), ("stop", True)]
    g = line_to_mora(mk_line("I'm ", "DON’T "))
    assert [x.english for x in g] == ["I'm", "DON'T"]


def test_english_inferred_across_syllables_of_one_word():
    g = line_to_mora(mk_line("beau", "ti", "ful ", "ka"))
    assert [x.english for x in g] == ["beau", "ti", "ful", None]
    assert g[3].mora == ["ka"]


def test_japanese_lowercase_is_not_english():
    g = line_to_mora(mk_line("Ka", "ra", "o", "ke "))
    assert [x.mora for x in g] == [["ka"], ["ra"], ["o"], ["ke"]]
    assert all(x.english is None for x in g)


def test_english_that_parses_as_romaji_stoplist():
    g = line_to_mora(mk_line("Wan", "na ", "stay"))
    assert [x.english for x in g] == ["Wan", "na", "stay"]


def test_english_in_mixed_line():
    g = line_to_mora(mk_line("ki", "mi ", "to ", "DAN", "CE ", "wo ", "the ", "night"))
    assert [(x.mora, x.english) for x in g] == [
        (["ki"], None), (["mi"], None), (["to"], None), ([], "DAN"), ([], "CE"),
        (["wo"], None), ([], "the"), ([], "night")]


# --------------------------------------------------------------------------------------
# kana
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("あいうえお", ["a", "i", "u", "e", "o"]),
    ("カタカナ", ["ka", "ta", "ka", "na"]),
    ("きゃ", ["kya"]), ("しゅ", ["shu"]), ("ちょ", ["cho"]), ("じゃ", ["ja"]), ("ぢゃ", ["ja"]),
    ("にゃ", ["nya"]), ("りょ", ["ryo"]), ("ぴゅ", ["pyu"]),
    ("し", ["shi"]), ("ち", ["chi"]), ("つ", ["tsu"]), ("ふ", ["fu"]), ("じ", ["ji"]),
    ("ぢ", ["ji"]), ("づ", ["zu"]), ("を", ["wo"]), ("わ", ["wa"]),
    ("は", ["ha"]), ("へ", ["he"]),  # particles are written phonetically only in romaji
    ("ん", ["N"]), ("ン", ["N"]), ("っ", ["Q"]), ("ッ", ["Q"]),
    ("きっと", ["ki", "Q", "to"]), ("ティ", ["ti"]), ("ディ", ["di"]), ("ファ", ["fa"]),
    ("フォー", ["fo", "o"]), ("ウィ", ["wi"]), ("ウェ", ["we"]), ("ウォ", ["wo"]), ("イェ", ["ye"]),
    ("シェ", ["she"]), ("チェ", ["che"]), ("ジェ", ["je"]), ("ヴ", ["bu"]),
    ("ねぇ", ["ne", "e"]), ("ハァ", ["ha", "a"]), ("あー", ["a", "a"]), ("ラーメン", ["ra", "a", "me", "N"]),
    ("らー", ["ra", "a"]), ("こう", ["ko", "u"]),
    ("ﾗｰﾒﾝ", ["ra", "a", "me", "N"]),   # half-width
    ("ゔぁ", ["bu", "a"]),
    ("ぁ", ["a"]), ("ゥ", ["u"]),
    ("る〜ゥ", ["ru", "u"]),
    ("だ。", ["da"]), ("ねぇ、", ["ne", "e"]),
])
def test_kana(text, expected):
    assert kana_to_mora(text) == expected
    assert one(text) == expected


def test_kana_to_mora_failures():
    assert kana_to_mora("漢") is None
    assert kana_to_mora("ka") is None
    assert kana_to_mora("ー") is None  # nothing to repeat
    assert kana_to_mora("ー", prev_vowel="o") == ["o"]
    assert kana_to_mora("んー") is None  # cannot lengthen ん


def test_kana_long_mark_standalone_syllable_uses_previous_vowel():
    assert conv("あ", "ー") == [["a"], ["a"]]
    assert conv("ka", "ー") == [["ka"], ["a"]]
    assert line_to_mora(mk_line("ー"))[0].ok is False  # nothing to repeat


def test_mixed_kana_and_romaji_syllable():
    assert one("kaら") == ["ka", "ra"]


# --------------------------------------------------------------------------------------
# ruby / kanji
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("見|み", ["mi"]), ("#|い", ["i"]), ("君|<きみ", ["ki", "mi"]),
    ("PHO|<fo", ["fo"]), ("yeah|イェー", ["ye", "e"]), ("To|<トゥー", ["to", "u", "u"]),
    ("私|<わ", ["wa"]), ("i|<アイ", ["a", "i"]),
])
def test_ruby_reading_is_used(text, expected):
    g = syllable_to_mora(text)
    assert g.ok and g.english is None
    assert g.mora == expected


@pytest.mark.parametrize("text", ["見", "僕", "日本", "楽しい"])
def test_kanji_without_reading_fails(text):
    g = syllable_to_mora(text)
    assert g.ok is False and g.mora == []


# --------------------------------------------------------------------------------------
# punctuation / symbols
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("ka,", ["ka"]), ("ka!", ["ka"]), ("ka?!", ["ka"]), ("(ka)", ["ka"]), ("「ka」", ["ka"]),
    ('"ka', ["ka"]), ("ka.", ["ka"]), ("ka...", ["ka"]), ("ka…", ["ka"]), ("・ka", ["ka"]),
    ("na・", ["na"]), ("ka☆", ["ka"]), ("ka♪", ["ka"]), ("ka ", ["ka"]), (" ka", ["ka"]),
    ("ka\u200b", ["ka"]), ("ｋａ", ["ka"]),  # full-width latin
    ("ka、", ["ka"]), ("ka。", ["ka"]), ("ka！", ["ka"]), ("ka?", ["ka"]), ("ka〜", ["ka"]),
])
def test_punctuation_stripped(text, expected):
    g = syllable_to_mora(text)
    assert g.mora == expected and g.ok


@pytest.mark.parametrize("text", ["~", "!", "...", "☆", "♪", "・", "-", "（）"])
def test_punctuation_only_is_empty_but_ok(text):
    g = syllable_to_mora(text)
    assert g.mora == [] and g.english is None and g.ok


def test_parenthesised_backing_vocals_are_stripped_and_counted():
    st = MoraStats()
    st.add_line(mk_line("(ha", "ai) ", "ka"))
    assert st.flags["paren"] == 2
    assert conv("(ha", "ai) ") == [["ha"], ["a", "i"]]


def test_gaps_are_skipped_and_indices_preserved():
    g = line_to_mora(mk_line("ka", "", "ki ", " ", "ku"))
    assert [x.syllable_index for x in g] == [0, 2, 4]
    assert [x.mora for x in g] == [["ka"], ["ki"], ["ku"]]


# --------------------------------------------------------------------------------------
# garbage / robustness
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["1", "2,", "0", "漢字", "Я", "ΝΑ", "ra3", "xa1"])
def test_garbage_is_not_ok(text):
    g = syllable_to_mora(text)
    assert g.ok is False


def test_unparseable_single_letters_not_ok():
    assert syllable_to_mora("q").ok is False
    assert syllable_to_mora("x").ok is False


def test_never_raises_on_random_text():
    rng = random.Random(0)
    alphabet = list("abcdefghijklmnopqrstuvwxyzAEIOU'-~ ,.!?()|<#") + list("あいうっんーゃ見ャ々") + \
        ["\u0304", "\u200b", "😀", "ō", "é", "ß", "1", "ʹ", "\x00", "\u3000"]
    for _ in range(3000):
        txt = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        nxt = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 4)))
        g = syllable_to_mora(txt, nxt)
        assert g.syllable_index == 0
        assert set(g.mora) <= set(MORA_VOCAB)
        line = mk_line(txt, nxt, txt)
        for grp in line_to_mora(line):
            assert set(grp.mora) <= set(MORA_VOCAB)
            assert not (grp.english and grp.mora)


def test_empty_line_and_blank():
    assert line_to_mora(mk_line()) == []
    assert line_to_mora(mk_line("", " ")) == []


# --------------------------------------------------------------------------------------
# full-line integration / stats
# --------------------------------------------------------------------------------------


def test_full_line_example():
    # {\k67}na{\k65}ni {\k66}wo {\k34}mo{\k24}to{\k..}me   (from the task description)
    assert conv("na", "ni ", "wo ", "mo", "to", "me") == [
        ["na"], ["ni"], ["wo"], ["mo"], ["to"], ["me"]]
    # ginga no kanata ... with sokuon and moraic n
    assert conv("shi", "n", "ji", "te ", "ma", "t", "te") == [
        ["shi"], ["N"], ["ji"], ["te"], ["ma"], ["Q"], ["te"]]


def test_split_sokuon_inside_line():
    g = conv("ma", "t", "te ", "ku", "re")
    assert g == [["ma"], ["Q"], ["te"], ["ku"], ["re"]]


def test_stats_counts():
    st = MoraStats()
    groups = st.add_line(mk_line("ka ", "ROCK ", "1", "~", "見|み", "t", "te"))
    assert len(groups) == 7
    assert st.n_syllables == 7
    assert st.kinds["english"] == 1
    assert st.kinds["fail"] == 1
    assert st.kinds["empty"] == 1
    assert st.tokens["ka"] == 1 and st.tokens["mi"] == 1 and st.tokens["Q"] == 1
    assert st.failures["1"] == 1
    other = MoraStats()
    other.add_line(mk_line("ka"))
    st.merge(other)
    assert st.tokens["ka"] == 2 and st.n_syllables == 8
    assert 0 < st.summary()["ok_pct"] < 100


def test_every_table_spelling_roundtrips_to_vocab():
    for spelling, tok in M._TABLE.items():
        assert one(spelling) == [tok], spelling
