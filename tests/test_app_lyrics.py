"""Lyrics cleaning and romaji conversion (fake romaniser for the logic; real cutlet when it is installed)."""

import pytest

from kugiri.app import lyrics as LY
from kugiri.data.mora import line_to_mora
from kugiri.output import syllabify as SY
from kugiri.types import Line, Syllable


class Fake:
    """Pretends to be cutlet: looks the Japanese up in a small table."""

    table = {"君": "Kimi", "を": "wo", "愛": "ai", "してる": "shiteru", "私": "Watashi", "は": "wa", "東京": "Toukyou",
             "へ": "e", "行く": "iku", "あー": "AA", "が": "ga", "止まらない": "tomaranai"}

    def romanize(self, jp):
        out, i = [], 0
        while i < len(jp):
            for n in range(min(5, len(jp) - i), 0, -1):
                if jp[i:i + n] in self.table:
                    out.append(self.table[jp[i:i + n]])
                    i += n
                    break
            else:
                out.append(jp[i])  # unknown character: left as it is, like a failed conversion
                i += 1
        return ", ".join(out)


def prep(text, **kw):
    return LY.prepare_lyrics(text, Fake(), **kw)


# ------------------------------------------------------------------ cleaning

def test_romaji_and_english_pass_through_unchanged():
    lines = ["ki mi no na ma e wo", "Kimi no namae", "LOVE YOU forever", "I don't know", "kin'en da"]
    p = prep("\n".join(lines))
    assert [ln.text for ln in p.lines] == lines and all(ln.kind == "plain" for ln in p.lines)
    assert not p.needs_review


def test_blank_lines_are_ignored_and_counted():
    p = prep("a ka\n\n   \n\u3000\nsa ta\n")
    assert p.sung == ["a ka", "sa ta"] and p.blank == 3


@pytest.mark.parametrize("raw,sung", [
    ("[00:12.34]ki mi", "ki mi"), ("[1:02]ki mi", "ki mi"), ("[00:12.34][00:45.00]ki mi", "ki mi"),
    ("<00:12.34>ki <00:13.00>mi", "ki mi"),
])
def test_lrc_time_stamps_are_stripped_and_noted(raw, sung):
    ln = prep(raw).lines[0]
    assert ln.text == sung and ln.kind == "cleaned" and "time stamp" in ln.note


@pytest.mark.parametrize("raw", ["[Chorus]", "[Verse 1]", "【サビ】", "[Pre-Chorus]", "(Chorus)", "Verse 2:", "Intro", "間奏",
                                 "[ar:Some Artist]", "[offset:500]", "[00:00.00]", "★★★", "---", "♪", "[Hatsune Miku]"])
def test_things_that_are_not_sung_are_left_out_and_shown(raw):
    ln = prep(raw).lines[0]
    assert ln.kind == "removed" and ln.text == "" and ln.original == raw.strip() and ln.note.startswith("Left out")


def test_sung_lines_that_look_like_tags_are_kept():
    p = prep("(oh oh)\nverse of love\nchorus line")
    assert p.sung == ["(oh oh)", "verse of love", "chorus line"]


def test_leading_section_tag_is_cut_but_the_line_is_kept():
    ln = prep("[Chorus] la la la").lines[0]
    assert ln.text == "la la la" and ln.kind == "cleaned" and "Chorus" in ln.note


def test_music_symbols_are_removed():
    ln = prep("la la la ♪").lines[0]
    assert ln.text == "la la la" and ln.kind == "cleaned"


def test_nothing_is_dropped_silently():
    p = prep("[Chorus]\n君を愛してる\n\n[00:01.00]ki mi\n★★★")
    kinds = [ln.kind for ln in p.lines]
    assert kinds == ["removed", "converted", "cleaned", "removed"] and p.blank == 1
    assert p.counts() == {"plain": 0, "cleaned": 1, "converted": 1, "removed": 2}


@pytest.mark.parametrize("raw,sung", [
    ('"warui ko" doa akanai ✖\ufe0e✖\ufe0e', '"warui ko" doa akanai'),
    ("mero ga aru \U0001336f⊹₊⟡⋆", "mero ga aru"),  # a hieroglyph is a "letter" to Unicode
    ("guro ga aru ´ཀ`", "guro ga aru"), ("ko \U000169b9\U000169b9", "ko"), ("ne ⇪\u20db", "ne"),
    (">>ichi ichi", "ichi ichi"), ("★ai★", "ai"), ("love 😍👩\u200d❤\ufe0f\u200d👨 you", "love you"),
    ("kimi (´・ω・`)", "kimi"), ("(^o^)/ yatta", "yatta"), ("ʕ•ᴥ•ʔ hai", "hai"),
    ("(yeah ♡)", "(yeah)"), ("(♡ yeah) oh", "(yeah) oh"),
    ("hi\uffa0\uffa0to\uffa0\uffa0tsu", "hi to tsu"),
    ("𝓈𝒶𝓎ℴ ⓛⓞⓥⓔ ꜱᴀʏᴏ", "sayo love sayo"),
])
def test_decoration_is_taken_out_and_noted(raw, sung):
    ln = prep(raw).lines[0]
    assert (ln.text, ln.kind) == (sung, "cleaned") and ln.note


@pytest.mark.parametrize("raw", ["⸜(｡˃ ᵕ", "⸜(｡˃ ᵕ ˂ )⸝♡", "\U0001336f⊹₊⟡⋆" * 4, "(T_T)", "\uffa0\uffa0♡", "🎵🎶"])
def test_lines_of_decoration_only_are_left_out(raw):
    assert prep(raw).lines[0].kind == "removed"


@pytest.mark.parametrize("line", ["wa...! n'?", "f**k 1+1=2 #1", "kimi~", "café l’amour d`or", "ki-mi / boku", "“ai” (oh, oh)",
                                  "¿que? $100 & 50%", "привет", "사랑해", "สวัสดี", "tōkyō"])
def test_sung_text_and_ordinary_punctuation_are_kept(line):
    ln = prep(line).lines[0]
    assert ln.text == line and ln.kind == "plain"


def test_a_bracket_inside_a_line_is_asked_about():
    p = prep("otona no heya ni wa [xxx]\nki mi")
    assert p.sung[0].endswith("[xxx]") and "[xxx]" in p.lines[0].warn and p.needs_review and not p.lines[1].warn


def test_taking_decoration_out_does_not_change_the_syllables():
    raw = ["sayonara mero ga aru \U0001336f⊹₊⟡⋆", "aa natte mi\uffa0\uffa0ta i", "na ra\uffa0guro ru ´ཀ`", ">>ichi ichi, ichi"]
    mora = lambda lines: [[u.mora for u in us] for us in SY.split_lyrics(lines)]
    sung = prep("\n".join(raw)).sung
    assert mora(raw) == mora(sung)
    # and the timing model can now read every one of them (it could not read "ru \U0001336f")
    read = lambda lines: [g.ok for us in SY.split_lyrics(lines) for g in line_to_mora(Line(0, 0, 0, "", "", [Syllable(u.text, 0, 0) for u in us]))]
    assert not all(read(raw)) and all(read(sung))


# ------------------------------------------------------------------ conversion

def test_japanese_lines_are_converted_to_clean_lowercase_romaji():
    ln = prep("君を愛してる").lines[0]
    assert ln.text == "kimi wo ai shiteru"  # lower case
    assert ln.kind == "converted" and ln.original == "君を愛してる" and not ln.warn


def test_the_particle_o_follows_the_constant():
    assert LY._tidy_romaji("Kimi wo wo-kuru wonder") == "kimi wo wo kuru wonder"


def test_latin_words_inside_a_japanese_line_are_untouched():
    ln = prep("LOVEが止まらない").lines[0]
    assert ln.text == "LOVE ga tomaranai"  # UPPER-CASE stays upper case (the syllabifier reads it as English)
    assert prep("I love 君 baby").lines[0].text == "I love kimi baby"


def test_wave_dash_after_kana_becomes_a_long_mark():
    assert prep("あ〜").lines[0].text == "aa"  # via the fake table: あー -> AA


def test_half_and_full_width_forms_are_normalised_in_japanese_lines():
    assert prep("ｷﾐを愛してる").lines[0].kind == "converted"


def test_unconvertible_characters_are_flagged():
    ln = prep("君は鬱").lines[0]
    assert "鬱" in ln.text and ln.warn and "could not be converted" in ln.warn


def test_converter_crash_does_not_lose_the_song():
    class Boom:
        def romanize(self, jp):
            raise RuntimeError("dictionary missing")

    p = LY.prepare_lyrics("君\nki mi", Boom())
    assert p.lines[0].text == "" and "converter failed" in p.lines[0].warn
    assert p.sung == ["ki mi"]


def test_convert_false_only_cleans():
    p = prep("[Chorus]\n君を愛してる", convert=False)
    assert [ln.kind for ln in p.lines] == ["removed", "plain"]


def test_read_text_file_encodings(tmp_path):
    for enc, name in (("utf-8-sig", "a"), ("utf-8", "b"), ("cp932", "c")):
        p = tmp_path / name
        p.write_bytes("君を愛してる\nki mi".encode(enc))
        assert LY.read_text_file(p).splitlines() == ["君を愛してる", "ki mi"]


# ------------------------------------------------------------------ with the real converter

cutlet = pytest.importorskip("cutlet")
pytest.importorskip("unidic_lite")


@pytest.fixture(scope="module")
def real():
    return LY.CutletRomanizer()


@pytest.mark.parametrize("jp,romaji", [
    ("君を愛してる", "kimi wo aishiteru"),
    ("私は東京へ行く", "watashi wa toukyou e iku"),
    ("ありがとうございます", "arigatou gozaimasu"),
    ("コーヒーを飲もう", "koohii wo nomou"),
    ("お父さん、おはよう", "otousan ohayou"),
    ("「さよなら」を言えなくて", "sayonara wo ienakute"),
    ("明日は晴れるかな", "ashita wa hareru ka na"),
])
def test_real_conversion(real, jp, romaji):
    assert LY.romanize_line(jp, real) == romaji


def test_converted_lines_suit_the_syllabifier(real):
    """Every unit of a converted line is real romaji (or kept English): nothing falls through as 'other'."""
    text = "君を愛してる\n私は東京へ行く\nコーヒーを飲もう\n先生と学校\n今日も一日がんばろう\n新宿に雨が降る\n心の中で叫んだ\nLOVEが止まらない"
    for ln in LY.prepare_lyrics(text, real).lines:
        units = SY.split_line(ln.text)
        assert units and "".join(u.text for u in units).strip() == ln.text
        assert all(u.kind in ("romaji", "english") and u.ok for u in units), (ln.text, [(u.text, u.kind) for u in units])
        assert not ln.warn


def test_long_vowels_are_written_so_they_can_be_split(real):
    """No macrons (one character for two mora, cannot be cut): 'toukyou' not 'tōkyō'."""
    t = LY.romanize_line("東京ドーム", real)
    assert t.isascii() and "toukyou" in t and "doomu" in t
    assert [u.text for u in SY.split_line("toukyou")] == ["tou", "kyou"]
