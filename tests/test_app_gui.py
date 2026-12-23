"""The window with its pieces added later: drag and drop, details panel, script properties, saved settings.
Needs a display (skipped without one); the window stays hidden."""

import json
import sys
import time
import types
from pathlib import Path

import pytest
from apphelp import make_manifest

tk = pytest.importorskip("tkinter")
from uika.app import dropping as DR  # noqa: E402
from uika.app import gui, store  # noqa: E402
from uika.app import guidelines as GL  # noqa: E402
from uika.app import lyrics as LY  # noqa: E402
from uika.app import worker as W  # noqa: E402
from uika.app.errors import UserError  # noqa: E402


@pytest.fixture(scope="module")
def root():
    """One hidden window for the whole module (the windows of the tests are built in it one after the other): a second
    ``Tk()`` in a process that has freed its last one often cannot find Tcl's own files again (Windows, uv's Python)."""
    try:
        r = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"no display ({e})")
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture(autouse=True)
def _free_tk_objects():
    """tkinter variables and fonts must be freed on the main thread: a garbage collection in another test's worker
    thread (``Engine.drop_models``) would otherwise free the leftovers of a destroyed window there and crash."""
    import gc

    yield
    gc.collect()


def build(root, home, monkeypatch):
    """A fresh window (no downloads) in the shared root; ``close`` removes it again."""
    monkeypatch.setattr(gui.UikaApp, "begin", lambda self, clean=False, download=None: self._after_setup())
    a = gui.UikaApp(root, home, make_manifest("http://127.0.0.1:1", {"config.json": b"{}"}, b"zip"))
    return a


def close(a):
    root = a.root
    for i in root.tk.splitlist(root.tk.call("after", "info")):  # the window's polling loop
        root.after_cancel(i)
    for w in root.winfo_children():
        w.destroy()
    root.withdraw()


@pytest.fixture
def app(root, tmp_path, monkeypatch):
    a = build(root, tmp_path / "home", monkeypatch)
    a.tmp = tmp_path
    yield a
    close(a)


def drop_event(app, data, kind="files"):
    typ = app._dnd_files if kind == "files" else app._dnd_text
    return types.SimpleNamespace(type=typ, data=data, action="copy", x_root=app.lyrics.winfo_rootx() + 5,
                                 y_root=app.lyrics.winfo_rooty() + 5)


def make(tmp, *names):
    d = tmp / "my music"
    d.mkdir(exist_ok=True)
    out = []
    for n in names:
        (d / n).write_text("ki mi no na ma e\nsa yo na ra\n" if n.endswith(".txt") else "x", encoding="utf-8")
        out.append(str(d / n))
    return out


def test_drag_and_drop_is_registered_with_tkdnd(app):
    pytest.importorskip("tkinterdnd2")
    assert app.dnd
    for w in (app.main_page, app.song_entry, app.lyrics, app.out_entry, app._drop_boxes["song"]):
        assert w.tk.call("bind", str(w), "<<Drop>>")  # a tkdnd binding is there


def test_the_window_works_without_tkdnd(root, tmp_path, monkeypatch, caplog):
    import sys

    monkeypatch.setitem(sys.modules, "tkinterdnd2", None)  # "import tkinterdnd2" fails
    with caplog.at_level("INFO", logger="uika.app"):
        a = build(root, tmp_path / "h", monkeypatch)
    try:
        assert not a.dnd and a.mode == "idle" and "drag" not in a.intro.cget("text").lower()
        assert len([r for r in caplog.records if "Drag and drop is not available" in r.message]) == 1
        a.set_song("C:/x/s.mp3")
        assert a.song_var.get() == str(Path("C:/x/s.mp3"))
    finally:
        close(a)


def test_tk_splitlist_handles_braces_spaces_and_japanese(app):
    data = "{C:/my music/歌 - song.mp3} C:/plain/l.txt {C:/with {nested} brace/x.pt}"
    assert list(app.root.tk.splitlist(data)) == ["C:/my music/歌 - song.mp3", "C:/plain/l.txt", "C:/with {nested} brace/x.pt"]


def test_dropping_a_song_and_lyrics_sets_both_and_the_title_follows(app):
    song, lyr = make(app.tmp, "歌 song.mp3", "l.txt")
    app._drop(drop_event(app, f"{{{song}}} {{{lyr}}}"), "window")
    assert app.song_var.get() == song and app.lyrics.get("1.0", "end-1c").startswith("ki mi no na ma e")
    assert app.out_var.get() == str(Path(song).with_suffix(".ass")) and app.title_var.get() == "歌 song"
    assert "Song: 歌 song.mp3. Lyrics: l.txt." in app.msg.cget("text")
    song2, = make(app.tmp, "next.flac")
    app.set_song(song2)  # the title follows the next song ...
    assert app.title_var.get() == "next"
    app.title_var.set("My own title")
    app.set_song(song)  # ... until the user has typed their own
    assert app.title_var.get() == "My own title"


def test_a_wrong_file_on_a_box_gets_a_clear_message_and_changes_nothing(app):
    song, lyr = make(app.tmp, "s.mp3", "l.txt")
    app._drop(drop_event(app, f"{{{lyr}}}"), "song")
    assert app.song_var.get() == "" and "needs an audio or video file" in app.msg.cget("text")
    assert str(app.msg.cget("style")) == "Bad.TLabel"
    app._drop(drop_event(app, f"{{{song}}} {{{lyr}}}"), "lyrics")
    assert "one file at a time" in app.msg.cget("text") and app.lyrics.get("1.0", "end-1c") == ""


def test_dropping_on_save_as_takes_a_folder_or_an_ass_name(app):
    song, = make(app.tmp, "s.mp3")
    folder = app.tmp / "target"
    folder.mkdir()
    app.set_song(song)
    app._drop(drop_event(app, f"{{{folder}}}"), "output")
    assert app.out_var.get() == str(folder / "s.ass")
    app._drop(drop_event(app, "{C:/some where/mine.ass}"), "output")
    assert app.out_var.get() == "C:/some where/mine.ass"
    app.set_song(make(app.tmp, "t.mp3")[0])  # an output chosen by the user is not replaced by the next song
    assert app.out_var.get() == "C:/some where/mine.ass"


def test_a_model_dropped_anywhere_is_remembered(app):
    model, = make(app.tmp, "m.pt")
    app._drop(drop_event(app, f"{{{model}}}"), "window")
    assert app.refiner_var.get() == model
    assert store.load_settings(app.home).refiner_path == model


def test_drops_are_ignored_while_busy(app):
    song, = make(app.tmp, "s.mp3")
    for mode in ("running", "preparing", "setup"):
        app.mode = mode
        assert app._drop(drop_event(app, f"{{{song}}}"), "window") == "refuse_drop"
        assert app._drop_enter(types.SimpleNamespace(action="copy"), "song") == "refuse_drop"
    assert app.song_var.get() == ""
    app.mode = "idle"
    assert app._drop_enter(types.SimpleNamespace(action="copy"), "song") == "copy"
    assert app._drop_boxes["song"].cget("background") == gui.ACCENT  # the hover edge
    app._drop_leave(types.SimpleNamespace(action="copy"), "song")
    assert app._drop_boxes["song"].cget("background") != gui.ACCENT and app.intro.cget("text") == app.intro_text


def test_dropped_lyrics_can_be_undone_with_one_ctrl_z(app):
    app.lyrics.insert("1.0", "typed by hand")
    app.lyrics.edit_separator()
    lyr, = make(app.tmp, "l.txt")
    app._drop(drop_event(app, f"{{{lyr}}}"), "lyrics")
    assert app.lyrics.get("1.0", "end-1c").startswith("ki mi")
    app.lyrics.edit_undo()  # one step back to what was typed
    assert app.lyrics.get("1.0", "end-1c") == "typed by hand"
    app.lyrics.edit_redo()
    assert app.lyrics.get("1.0", "end-1c").startswith("ki mi")
    app.clear_lyrics()
    assert app.lyrics.get("1.0", "end-1c") == ""
    app.lyrics.edit_undo()
    assert app.lyrics.get("1.0", "end-1c").startswith("ki mi")


def test_dropped_text_goes_into_the_lyrics(app):
    app._drop(drop_event(app, "first line\r\nsecond line", "text"), "lyrics")
    assert app.lyrics.get("1.0", "end-1c") == "first line\nsecond line"
    app.lyrics.edit_undo()
    assert app.lyrics.get("1.0", "end-1c") == ""
    assert app.lyrics_hint.winfo_manager() == "place"  # the hint is back in the empty box


def test_the_details_panel_keeps_lines_caps_them_and_follows_only_at_the_bottom(app, monkeypatch):
    monkeypatch.setattr(gui, "LOG_LINES", 50)
    app.root.deiconify()  # scrolling needs a window that is on screen
    app._show_details(True)
    app.root.update()
    p = app.log_panel
    app._handle(W.Msg("log", {"text": "from the engine", "level": "info", "t": time.time()}))
    app._handle(W.Msg("log", {"text": "output.demo: careful", "level": "warning", "t": time.time(), "src": "logger"}))
    text = p.contents()
    assert "from the engine" in text and "WARNING: output.demo: careful" in text and text[2] == ":"
    for i in range(200):
        p.add(time.time(), "info", f"line {i}")
    lines = p.contents().splitlines()
    assert len(lines) == 50 and lines[-1].endswith("line 199") and "from the engine" not in p.contents()  # capped
    p.text.yview_moveto(0.0)  # the reader scrolled up: new lines must not pull the view down
    app.root.update()
    top = p.text.yview()[0]
    p.add(time.time(), "info", "late line")
    app.root.update()
    assert p.text.yview()[0] == top
    p.text.yview_moveto(1.0)
    p.add(time.time(), "info", "at the bottom")
    app.root.update()
    assert p.text.yview()[1] >= 0.999
    p.add(time.time(), "error", "Traceback (most recent call last):\n  File x\nValueError: boom")
    assert p.contents().rstrip().splitlines()[-1].strip() == "ValueError: boom"  # every line of a traceback is there
    app.root.clipboard_clear()
    p.copy()
    assert app.root.clipboard_get() == p.contents()
    assert str(p.text.cget("state")) == "disabled"  # read-only
    app.root.withdraw()


def test_toggling_details_mid_run_shows_the_earlier_lines_and_is_remembered(app):
    app.mode = "running"
    for i in range(5):
        app._handle(W.Msg("log", {"text": f"step {i}", "level": "info", "t": time.time()}))
    assert not app.log_panel.winfo_ismapped()
    app.details_var.set(True)
    app._toggle_details()
    app.root.update_idletasks()
    assert "step 0" in app.log_panel.contents() and app.log_panel.winfo_manager() == "grid"
    assert store.load_settings(app.home).show_details is True
    app.details_var.set(False)
    app._toggle_details()
    assert app.log_panel.winfo_manager() == "" and store.load_settings(app.home).show_details is False


def test_a_failure_puts_the_whole_traceback_in_the_panel_and_opens_it_without_saving_the_choice(app):
    app.mode = "running"
    err = UserError("Something unexpected went wrong (ValueError: x).", "bug", "Traceback (most recent call last):\n  File a\nValueError: x")
    app._on_failed(err)
    assert "Traceback (most recent call last)" in app.log_panel.contents() and "ValueError: x" in app.log_panel.contents()
    assert app.details_var.get() is True and app.log_panel.winfo_manager() == "grid"
    assert store.load_settings(app.home).show_details is False  # opened for this error only


def test_bar_follows_real_progress_and_never_goes_backwards(app):
    app.mode = "running"
    app._handle(W.Msg("stage", {"index": 3, "total": 5, "text": "Listening", "value": 0.10}))
    app._handle(W.Msg("bar", {"value": 0.4, "stage": 3, "fraction": 0.5}))
    assert float(app.bar["value"]) == 400 and app.pct == 40
    app._handle(W.Msg("bar", {"value": 0.3, "stage": 3, "fraction": 0.3}))
    assert float(app.bar["value"]) == 400
    app._handle(W.Msg("bar", {"value": 1.0, "stage": 5, "fraction": 1.0}))
    assert app.pct == 100


def test_script_properties_are_remembered_except_the_title_and_other_settings_survive(app):
    store.save_settings(store.Settings("gpu", "model.pt", "D:/music", False, update_details="keep me"), app.home)
    app.settings = store.load_settings(app.home)
    app.timing_var.set("Zed, Q")
    app.prop_vars["original_script"].set("someone {x}")
    app.title_var.set("a title")
    app._save_settings()
    data = json.loads(store.settings_path(app.home).read_text(encoding="utf-8"))
    assert data["timing_by"] == "Zed, Q" and data["original_script"] == "someone {x}" and "title" not in data
    assert data["last_dir"] == "D:/music" and data["update_details"] == ""  # the window's field is the truth for its own fields
    app._remember_dir(str(app.tmp / "a" / "b.mp3"))
    assert json.loads(store.settings_path(app.home).read_text(encoding="utf-8"))["timing_by"] == "Zed, Q"
    app._toggle_details()  # replace(), not a positional rebuild: nothing else is reset
    d2 = json.loads(store.settings_path(app.home).read_text(encoding="utf-8"))
    assert d2["timing_by"] == "Zed, Q" and d2["last_dir"] == str(app.tmp / "a")


def test_a_new_window_starts_with_the_remembered_properties_and_an_empty_title(root, tmp_path, monkeypatch):
    home = tmp_path / "home"
    store.save_settings(store.Settings(timing_by="Me", synch_point="sp", show_details=True), home)
    a = build(root, home, monkeypatch)
    try:
        assert a.timing_var.get() == "Me" and a.prop_vars["synch_point"].get() == "sp" and a.title_var.get() == ""
        assert a.details_var.get() is True and a.log_panel.winfo_manager() == "grid"
    finally:
        close(a)
    props = store.load_settings(home).script_props("t")
    assert props.original_timing == "Me" and props.title == "t"


def test_the_job_gets_the_properties_of_the_window(app, monkeypatch):
    seen = {}
    monkeypatch.setattr(app.bg, "start", lambda fn, job, name="": seen.setdefault("job", job))
    app.refresh_status()
    app.status.items["ffmpeg"].path = Path("ffmpeg.exe")
    app.status.items["aligner"].path = Path("aligner")
    monkeypatch.setattr(app, "refresh_status", lambda: app.status)
    app._job_args = (Path("s.mp3"), Path("s.ass"))
    app.title_var.set("T1")
    app.timing_var.set("Me")
    app._save_settings = lambda *a: None
    app.settings = app._collect_settings()
    app._launch(["ki mi"])
    p = seen["job"].props
    assert (p.title, p.original_timing, p.original_script) == ("T1", "Me", "")


def test_properties_dialog_edits_the_same_variables(app):
    app.root.deiconify()  # a dialog of a hidden window never becomes visible
    dlg = gui.PropertiesDialog(app.root, app.prop_vars, app.px)
    try:
        assert set(dlg.entries) == {k for k, _, _ in gui.PROPS} and len(gui.PROPS) == 8
        dlg.entries["timing_by"].insert(0, "typed in the dialog")
        assert app.timing_var.get() == "typed in the dialog"
    finally:
        dlg.destroy()
        app.root.withdraw()


def test_everything_is_reachable_at_the_minimum_size(app):
    app.root.deiconify()
    try:
        app.root.geometry(f"{app.px(680)}x{app.px(560)}")
        app.song_var.set("C:/music/song.mp3")
        app.details_var.set(True)
        app._show_details(True)
        app._show_result(W.Result(Path("C:/music/song.ass"), 32, True, "cpu", ["Fine timing was not applied."], {}))
        for _ in range(5):
            app.root.update()
        L, T = app.root.winfo_rootx(), app.root.winfo_rooty()
        R, B = L + app.root.winfo_width(), T + app.root.winfo_height()
        assert (app.root.winfo_width(), app.root.winfo_height()) == (app.px(680), app.px(560))
        for w in (app.song_entry, app.lyrics, app.btn_open_lyrics, app.out_entry, app.title_entry, app.timing_entry, app.btn_props,
                  app.btn_settings, app.btn_make, app.btn_cancel, app.bar, app.msg, app.details_check, app.btn_open, app.btn_folder,
                  app.log_panel.btn_copy, app.log_panel.text):
            assert w.winfo_rootx() + w.winfo_width() <= R + 1 and w.winfo_rooty() + w.winfo_height() <= B + 1, w
    finally:
        app.root.withdraw()


BED = LY.Suggestion("beddo", "BED", "an English word")
LOVE = LY.Suggestion("rabu", "LOVE")


def lyrics_of(*rows):
    """``rows``: (text, suggestions) pairs, built by hand."""
    return LY.PreparedLyrics([LY.LyricLine(t, t, "plain", suggestions=list(s)) for t, s in rows])


@pytest.fixture
def preview(root):
    made = []

    def open_(prepared):
        root.deiconify()  # a dialog of a hidden window never becomes visible
        made.append(gui.LyricsPreview(root, prepared))
        root.update()
        return made[-1]

    yield open_
    for d in made:
        if d.winfo_exists():
            d.cancel()
    root.withdraw()


def fields_of(dlg):
    return [v.get() for v in dlg._entries]


def test_a_suggestion_is_used_in_every_line_that_has_it_and_can_be_undone(preview):
    d = preview(lyrics_of(("beddo de rabu", [BED, LOVE]), ("kimi no koe", []), ("shiroi beddo", [BED])))
    first, love, second = d._offers
    assert first.button.cget("text") == "beddo \u2192 BED" and d.bar_btn.cget("text") == "Use all"
    first.button.invoke()
    assert fields_of(d) == ["BED de rabu", "kimi no koe", "shiroi BED"]
    assert first.state == second.state == "used" and second.button.cget("text").startswith("\u2713")
    assert love.state == "open"
    second.button.invoke()  # the same decision, taken back from the other line
    assert fields_of(d) == ["beddo de rabu", "kimi no koe", "shiroi beddo"]
    assert first.state == second.state == "open"


def test_use_all_and_undo_all(preview):
    d = preview(lyrics_of(("beddo de rabu", [BED, LOVE]), ("BED to beddo", [BED])))
    d.bar_btn.invoke()
    assert fields_of(d) == ["BED de LOVE", "BED to BED"] and d.bar_btn.cget("text") == "Undo all"
    d.bar_btn.invoke()
    assert fields_of(d) == ["beddo de rabu", "BED to beddo"]  # the word that already was English stays
    assert d.bar_btn.cget("text") == "Use all"


def test_suggestions_work_on_the_field_as_edited_and_go_off_when_the_word_is_gone(preview):
    d = preview(lyrics_of(("beddo", [BED]), ("beddo", [BED])))
    a, b = d._offers
    d._entries[0].set("my beddo ni")
    d._entries[1].set("futon")
    assert b.state == "gone" and b.button.instate(["disabled"]) and a.state == "open"
    a.button.invoke()
    assert fields_of(d) == ["my BED ni", "futon"]
    d._entries[0].set("my BED ni nemuru")  # edited after using: undo keeps the edit
    a.button.invoke()
    assert fields_of(d) == ["my beddo ni nemuru", "futon"]
    d._entries[0].set("")
    assert a.state == "gone" and d.bar_btn.instate(["disabled"])
    d._entries[1].set("beddo")
    assert b.state == "open" and not b.button.instate(["disabled"]) and not d.bar_btn.instate(["disabled"])
    d.accept()
    assert d.result == ["beddo"] and not d._offers and not d._entries


@pytest.mark.skipif(sys.platform != "win32", reason="Explorer")
def test_show_in_folder_quotes_only_the_path_for_explorer(tmp_path, monkeypatch):
    ran, opened = [], []
    monkeypatch.setattr(gui.subprocess, "Popen", ran.append)
    monkeypatch.setattr(gui, "open_path", opened.append)
    song = tmp_path / "my songs, vol 2" / "a song.ass"
    song.parent.mkdir()
    song.write_text("x")
    gui.show_in_folder(song)
    assert ran == [f'explorer /select,"{song}"'] and not opened
    song.unlink()  # moved away since: its folder, not Documents
    gui.show_in_folder(song)
    assert len(ran) == 1 and opened == [song.parent]


def test_enter_splits_a_line_at_the_cursor_and_backspace_joins_it_again(preview):
    d = preview(lyrics_of(("kimi no koe", []), ("sora", [])))
    first = d._rows[0].pieces[0]
    for at in (0, len("kimi no koe")):  # nothing to cut off at either end
        first.entry.icursor(at)
        d.split(0, first)
    assert fields_of(d) == ["kimi no koe", "sora"]
    first.entry.focus_force()
    first.entry.icursor(len("kimi "))
    d.update()
    first.entry.event_generate("<Return>")
    d.update()
    assert fields_of(d) == ["kimi", "no koe", "sora"] and d.lines() == ["kimi", "no koe", "sora"]
    second = d._rows[0].pieces[1]
    second.entry.icursor(2)
    assert d.join(0, second) is None  # an ordinary Backspace
    second.entry.icursor(0)
    d.join(0, second)
    assert fields_of(d) == ["kimi no koe", "sora"] and first.entry.index("insert") == len("kimi")
    first.entry.icursor(2)  # inside a word: joined without a space
    d.split(0, first)
    d.join(0, d._rows[0].pieces[1])
    assert fields_of(d) == ["kimi no koe", "sora"]


def test_suggestions_still_work_on_a_split_line(preview):
    d = preview(lyrics_of(("beddo de rabu", [BED, LOVE])))
    bed, love = d._offers
    piece = d._rows[0].pieces[0]
    piece.entry.icursor(len("beddo "))
    d.split(0, piece)
    bed.button.invoke()
    love.button.invoke()
    assert fields_of(d) == ["BED", "de LOVE"] and bed.state == love.state == "used"
    bed.button.invoke()
    assert fields_of(d) == ["beddo", "de LOVE"]
    d.accept()
    assert d.result == ["beddo", "de LOVE"] and not d._rows


def test_the_long_line_warning_goes_once_the_line_is_split(preview):
    text = "kimi no namae wo yobu koe ga kikoeru yoru no sora ni hoshi ga"
    d = preview(LY.PreparedLyrics([LY.LyricLine(text, text, "plain", warn=GL.long_warning(text))]))
    piece = d._rows[0].pieces[0]
    assert piece.warning.winfo_manager() and "press Enter" in piece.warning.cget("text")
    piece.entry.icursor(text.index("yoru"))
    d.split(0, piece)
    assert not any(p.warning.winfo_manager() for p in d._rows[0].pieces)


def test_without_suggestions_there_is_no_bar_and_no_buttons(preview):
    d = preview(lyrics_of(("kimi no koe", [])))
    assert d.bar is None and not d._offers


def test_many_suggestions_wrap_and_the_wheel_scrolls_over_them(preview):
    many = [LY.Suggestion(f"wordword{i}", f"WORD{i}") for i in range(12)]
    text = " ".join(s.old for s in many)
    d = preview(lyrics_of((text, many), *[("beddo", [BED])] * 120))
    d.geometry("640x420")
    d.update()
    buttons = [o.button for o in d._offers[:12]]
    flow = buttons[0].master
    assert len({b.winfo_y() for b in buttons}) > 1
    assert all(b.winfo_x() + b.winfo_width() <= flow.winfo_width() for b in buttons)
    before = d._canvas.yview()[0]
    d._offers[13].button.event_generate("<MouseWheel>", delta=-120)
    d.update()
    assert d._canvas.yview()[0] > before


def test_the_guidelines_run_on_the_lyrics_only_when_switched_on(app, monkeypatch):
    monkeypatch.setattr(GL, "apply_guidelines", lambda p: lyrics_of(("beddo", [BED])))
    monkeypatch.setattr(LY, "prepare_lyrics", lambda text, rom: lyrics_of(("beddo", [])))
    jobs = []
    monkeypatch.setattr(app.bg, "start", lambda fn, *a, name="": jobs.append(fn))
    song, = make(app.tmp, "s.mp3")
    app.set_song(song)
    app.lyrics.insert("1.0", "beddo")
    for on, found in ((True, [BED]), (False, [])):
        app.km_var.set(on)
        app.mode = "idle"
        app.start()
        assert jobs[-1](None, None).lines[0].suggestions == found


def test_the_guidelines_checkbox_is_remembered_and_passed_to_the_job(app, monkeypatch):
    app.root.deiconify()
    dlg = gui.SettingsDialog(app.root, app.device_var, app.refiner_var, app._page_bg(), app.px, km_var=app.km_var,
                             on_km=app._save_settings)
    try:
        assert app.km_var.get() is True and dlg.km_check.cget("text") == "Follow the Karaoke Mugen guidelines"
        dlg.km_check.invoke()
        assert store.load_settings(app.home).km_rules is False
    finally:
        dlg.destroy()
        app.root.withdraw()
    seen = {}
    app.refresh_status()
    app.status.items["ffmpeg"].path = Path("ffmpeg.exe")
    app.status.items["aligner"].path = Path("aligner")
    monkeypatch.setattr(app, "refresh_status", lambda: app.status)
    monkeypatch.setattr(app.bg, "start", lambda fn, job, name="": seen.update(job=job))
    app._job_args = (Path("s.mp3"), Path("s.ass"))
    app._readings = {"BED": "beddo"}
    app._launch(["ki mi"])
    assert seen["job"].km_rules is False and seen["job"].readings == {"BED": "beddo"}


def test_try_harder_asks_for_its_download_and_can_be_skipped(app, monkeypatch):
    from dataclasses import replace

    started = []
    app.manifest = replace(app.manifest, vocals=make_manifest("http://127.0.0.1:1", {}, vocals=b"voc").vocals)
    monkeypatch.setattr("uika.config.DATA_DIR", app.tmp / "nodata")
    monkeypatch.setattr(app, "begin", lambda clean=False, download=None: started.append(app.settings.wants_harder()))

    def use(change):
        def wait(dlg):
            assert dlg.harder_check.cget("text") == "Try harder on difficult songs"
            if change:
                dlg.harder_check.invoke()
            dlg.destroy()
        monkeypatch.setattr(app.root, "wait_window", wait)
        app.edit_settings()

    app.root.deiconify()
    try:
        app.refresh_status()
        app._setup_item_view()
        assert not app.setup_rows["vocals"]["bar"].grid_info()
        use(False)
        assert started == [] and store.load_settings(app.home).harder == "auto"  # nobody chose
        use(True)
        assert started == [True] and store.load_settings(app.home).harder == "on"
        app.refresh_status()
        app._setup_item_view()
        assert app.setup_rows["vocals"]["bar"].grid_info() and app.status.vocals is None
        app._skip_optional()  # the download failed: go on without it, and do not ask again
        assert app.harder_var.get() is False and store.load_settings(app.home).harder == "off"
        assert "vocals" not in app.status.items
    finally:
        app.root.withdraw()


def test_try_harder_follows_the_graphics_card_until_the_user_chooses(app, monkeypatch):
    monkeypatch.setattr("uika.app.gpu.fast_gpu", lambda: True)
    app._save_settings()
    assert app.harder_var.get() is True and store.load_settings(app.home).harder == "auto"
    device = app.device_var.get()
    app.device_var.set(gui.DEVICE_LABELS["cpu"])
    app._save_settings()
    assert app.harder_var.get() is False and store.load_settings(app.home).harder == "auto"
    app.device_var.set(device)
    app._save_settings()
    assert app.harder_var.get() is True
    app.harder_var.set(False)  # a click
    app._save_settings()
    app._remember()
    app._save_settings()
    assert app.harder_var.get() is False and store.load_settings(app.home).harder == "off"


def test_no_try_harder_option_without_a_separator_in_the_manifest(app, monkeypatch):
    seen = []
    monkeypatch.setattr(app.root, "wait_window", lambda dlg: (seen.append(dlg.harder_check), dlg.destroy()))
    app.root.deiconify()
    try:
        app.edit_settings()
    finally:
        app.root.withdraw()
    assert seen == [None]


def test_nothing_is_downloaded_before_the_folder_could_be_chosen(root, tmp_path, monkeypatch):
    begin = gui.UikaApp.begin
    a = build(root, tmp_path / "home", monkeypatch)
    try:
        started = []
        monkeypatch.setattr(a.bg, "start", lambda *args, **kw: started.append(kw.get("name")))
        begin(a)
        assert a.mode == "setup" and started == [] and a.btn_setup_download.winfo_manager()
        assert "press Download" in a.setup_intro.cget("text") and "disabled" not in a.btn_setup_folder.state()
        monkeypatch.setattr(a, "begin", lambda *args, **kw: begin(a, *args, **kw))
        monkeypatch.setattr(gui.filedialog, "askdirectory", lambda **kw: str(tmp_path / "big drive"))
        a.choose_models_dir()
        assert a.models_var.get() == str(tmp_path / "big drive") and started == []
        assert store.load_settings(a.home).models_dir == str(tmp_path / "big drive")
        a.btn_setup_download.invoke()
        assert started == ["uika-setup"] and "disabled" in a.btn_setup_folder.state()
        assert not a.btn_setup_download.winfo_manager()
    finally:
        close(a)


def test_changing_the_models_folder_moves_what_is_downloaded(app, monkeypatch):
    class Moved:  # the dialog without a window: a hidden one never becomes visible
        def __init__(self, parent, old, new, px):
            self.files, self.error = gui.PV.copy_models(old, new), ""

    monkeypatch.setattr(gui, "MoveDialog", Moved)
    monkeypatch.setattr(app.root, "wait_window", lambda dlg: None)
    old, new = app.home / "models", app.tmp / "new place"
    name = Path("refiner") / ("b" * 16) / "model.pt"
    (old / name).parent.mkdir(parents=True)
    (old / name).write_bytes(b"weights")
    app.set_models_dir(new)
    assert (new / name).read_bytes() == b"weights" and not (old / name).exists()
    assert store.models_dir(app.home) == new and app.models_var.get() == str(new)
    app.default_models_dir()
    assert (old / name).is_file() and not (new / name).exists()
    assert store.load_settings(app.home).models_dir == "" and app.models_var.get() == str(old)


def test_a_folder_that_cannot_be_written_is_refused(app, monkeypatch):
    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda title, text, **kw: shown.append(text))
    blocker = app.tmp / "a file"
    blocker.write_text("x")
    app.set_models_dir(blocker / "models")
    assert shown and "cannot write" in shown[0] and store.load_settings(app.home).models_dir == ""
