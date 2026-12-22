"""Dropped files: what goes where (pure decisions, no window)."""

from pathlib import Path

import pytest

from kugiri.app import dropping as DR


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "my music"  # a space on purpose
    d.mkdir()
    names = {"song": "歌 - song.mp3", "song2": "other.flac", "video": "clip.MP4", "lyrics": "歌詞.txt", "lrc": "l.lrc",
             "model": "model.pt", "ass": "out.ass", "doc": "notes.docx", "noext": "README"}
    out = {}
    for k, n in names.items():
        (d / n).write_bytes(b"x")
        out[k] = str(d / n)
    out["folder"] = str(tmp_path / "karaoke out")
    Path(out["folder"]).mkdir()
    return out


def test_classify(files):
    assert [DR.classify(files[k]) for k in ("song", "video", "lyrics", "lrc", "model", "ass", "doc", "noext", "folder")] == [
        "song", "song", "lyrics", "lyrics", "model", "script", "unknown", "unknown", "folder"]
    assert DR.classify("C:/does/not/exist.FLAC") == "song"  # by name only, the file need not exist here


def test_anywhere_routes_by_type(files):
    p = DR.plan_drop([files["song"]])
    assert (p.song, p.lyrics, p.model, p.message) == (files["song"], None, None, "") and p.used
    assert DR.plan_drop([files["lrc"]]).lyrics == files["lrc"]
    assert DR.plan_drop([files["model"]]).model == files["model"]
    assert DR.plan_drop([files["video"]]).song == files["video"]


def test_song_and_lyrics_together_set_both(files):
    p = DR.plan_drop([files["lyrics"], files["song"], files["model"]])
    assert (p.song, p.lyrics, p.model) == (files["song"], files["lyrics"], files["model"]) and p.message == ""


def test_conflicting_or_unusable_files_are_explained_not_guessed(files):
    p = DR.plan_drop([files["song"], files["song2"]])
    assert not p.used and "2 songs" in p.message and "one at a time" in p.message
    p = DR.plan_drop([files["song"], files["song2"], files["lyrics"]])
    assert p.song is None and p.lyrics == files["lyrics"] and "2 songs" in p.message  # what is clear is still used
    p = DR.plan_drop([files["doc"]])
    assert not p.used and "notes.docx" in p.message and "not a song, lyrics or model file" in p.message
    p = DR.plan_drop([files["song"], files["doc"]])
    assert p.song == files["song"] and "notes.docx" in p.message  # used, with a word about the other one
    p = DR.plan_drop([files["ass"]])
    assert not p.used and "Save as" in p.message
    p = DR.plan_drop([files["folder"]])
    assert not p.used and "Save as" in p.message
    assert "Nothing usable" in DR.plan_drop([]).message and "Nothing usable" in DR.plan_drop(["", "  "]).message


def test_on_a_box_the_type_must_match_and_the_message_says_where_it_belongs(files):
    for box, key in (("song", "song"), ("lyrics", "lyrics"), ("model", "model")):
        p = DR.plan_drop([files[key]], box)
        assert getattr(p, box) == files[key] and p.message == ""
    p = DR.plan_drop([files["lyrics"]], "song")
    assert not p.used and "the Song box needs an audio or video file" in p.message and "Lyrics box instead" in p.message
    p = DR.plan_drop([files["song"]], "lyrics")
    assert not p.used and "Song box instead" in p.message
    p = DR.plan_drop([files["ass"]], "model")
    assert not p.used and "Save as box instead" in p.message
    p = DR.plan_drop([files["doc"]], "song")
    assert not p.used and "notes.docx" in p.message and "audio or video" in p.message
    p = DR.plan_drop([files["song"], files["song2"]], "song")
    assert not p.used and "one file at a time" in p.message


def test_save_as_takes_a_folder_or_an_ass_file(files):
    assert DR.plan_drop([files["ass"]], "output").output == files["ass"]
    # a folder: the file is named like the current choice, else like the song, else karaoke.ass
    cur = str(Path(files["folder"]).parent / "elsewhere" / "mine.ass")
    assert DR.plan_drop([files["folder"]], "output", current_output=cur).output == str(Path(files["folder"]) / "mine.ass")
    assert DR.plan_drop([files["folder"]], "output", song=files["song"]).output == str(Path(files["folder"]) / "歌 - song.ass")
    assert DR.plan_drop([files["folder"]], "output").output == str(Path(files["folder"]) / "karaoke.ass")
    p = DR.plan_drop([files["song"]], "output")
    assert not p.used and "folder or an .ass file" in p.message


def test_summary_and_unknown_target(files):
    p = DR.plan_drop([files["song"], files["lyrics"]])
    assert DR.summary(p) == "Song: 歌 - song.mp3. Lyrics: 歌詞.txt."
    with pytest.raises(ValueError):
        DR.plan_drop([files["song"]], "nowhere")
