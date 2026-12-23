"""The window (tkinter / ttk). Thin on purpose: every decision lives in the modules next to it.

Threads: the work runs in :class:`~uika.app.worker.Background`; the window polls its queue every 100 ms.
tkinter is only touched from the main thread.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import subprocess
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from uika.app import dropping as DR
from uika.app import guidelines as GL
from uika.app import lyrics as LY
from uika.app import provision as PV
from uika.app import refiner as RF
from uika.app import store
from uika.app.download import human_bytes
from uika.app.errors import UserError
from uika.app.fixlines import FixDialog, Player
from uika.app.manifest import Manifest, ManifestError, load_manifest
from uika.app.worker import Background, Engine, Job, Msg, Result, log_line

log = logging.getLogger("uika.app")

TITLE = "Uika"
DEVICE_LABELS = {"auto": "Automatic (graphics card if there is one)", "gpu": "Graphics card (GPU)",
                 "cpu": "Processor (CPU), slower but always works"}
MEDIA_TYPES = [("Audio and video", "*.mp3 *.flac *.wav *.m4a *.aac *.ogg *.opus *.wma *.mp4 *.mkv *.webm *.avi *.mov"),
               ("All files", "*.*")]
GOOD, WARN, BAD, MUTED, ACCENT = "#1a7f37", "#9a6700", "#cf222e", "#6e7781", "#0969da"
INTRO = "Pick a song and its lyrics. Uika times every syllable and saves a file for video players and Aegisub."
INTRO_DND = " You can drag files into this window."
LYRICS_HINT = ("Paste one sung line per text line: romaji, kana or ordinary Japanese with kanji. Kanji are turned into "
               "romaji and shown to you first, so you can fix wrong readings.")
LOG_LINES = 2000  # the details panel keeps this many lines; older ones are dropped
# the script properties of the .ass file: (settings name, label, what it is for); Title is not remembered
PROPS = (("title", "Title", "Shown at the top of the file. Follows the song's name unless you type your own."),
         ("original_script", "Original script", "Who wrote the lyrics or the script."),
         ("original_translation", "Translation", "Who translated it."),
         ("original_editing", "Editing", "Who edited it."),
         ("timing_by", "Timing by", "Who timed it."),
         ("synch_point", "Synch point", "The point of the video the timing is synchronised to."),
         ("updated_by", "Updated by", "Who changed the file last."),
         ("update_details", "Update details", "What was changed."))


MAC = sys.platform == "darwin"
FONT_PLUS = 3 if MAC else 0  # a point is one pixel on a Mac: its own 13 pt text is as large as 10 pt elsewhere
_fonts: dict[tuple[int, bool], tkfont.Font] = {}


def F(size: int = 10, bold: bool = False) -> tkfont.Font:
    """The default family at ``size`` points (named Tk fonts cannot be given a size in a tuple)."""
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = tkfont.Font(family=tkfont.nametofont("TkDefaultFont").actual("family"),
                                  size=size + FONT_PLUS, weight="bold" if bold else "normal")
    return _fonts[key]


def enable_hidpi() -> None:
    """Ask Windows not to bitmap-scale the window (sharp text on 125% / 150% screens). Before the first Tk()."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def shorten(path: Path | str, n: int = 90) -> str:
    """A long path with its middle left out (the whole path is in the details)."""
    t = str(path)
    return t if len(t) <= n else t[:12] + " … " + t[-(n - 15):]


def default_output(song: Path) -> Path:
    return song.with_suffix(".ass")


def open_path(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606 - the user asked to open their own file
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def show_in_folder(path: Path) -> None:
    if sys.platform == "win32" and path.is_file():
        # Explorer opens Documents for anything it cannot read: a relative path, forward slashes, or the quotes that
        # a list argument puts around "/select,..." when the path has a space. So: one string, only the path quoted.
        subprocess.Popen(f'explorer /select,"{os.path.abspath(path)}"')
    elif MAC and path.is_file():
        subprocess.Popen(["open", "-R", str(path)])
    else:
        open_path(path.parent)


# --------------------------------------------------------------------------------------
# Lyrics preview
# --------------------------------------------------------------------------------------


class Tooltip:
    """A small note beside the pointer while it rests on ``widget``."""

    def __init__(self, widget: tk.Misc, text: str):
        self.widget, self.text, self.win = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        for event in ("<Leave>", "<ButtonPress>", "<MouseWheel>", "<Destroy>"):  # ButtonPress: also the wheel on Linux
            widget.bind(event, self.hide, add="+")

    def show(self, _e=None) -> None:
        self.hide()
        self.win = tk.Toplevel(self.widget)
        self.win.wm_overrideredirect(True)
        tk.Label(self.win, text=self.text, background="#ffffff", relief="solid", borderwidth=1, font=F(9),
                 wraplength=360, justify="left", padx=6, pady=3).pack()
        self.win.wm_geometry(f"+{self.widget.winfo_rootx()}+{self.widget.winfo_rooty() + self.widget.winfo_height() + 2}")

    def hide(self, _e=None) -> None:
        if self.win is not None:
            win, self.win = self.win, None
            try:
                win.destroy()
            except tk.TclError:
                pass


class FlowFrame(ttk.Frame):
    """Puts its ``items`` side by side and starts a new line when the next one would not fit."""

    def __init__(self, parent: tk.Misc, gap: int = 4):
        super().__init__(parent, width=1, height=1)
        self.items: list[tk.Misc] = []
        self.gap = gap
        self.bind("<Configure>", self.arrange, add="+")

    def add(self, w: tk.Misc) -> None:
        self.items.append(w)
        w.place(x=0, y=0)
        w.bind("<Configure>", self.arrange, add="+")  # a button whose text changed takes another width
        self.arrange()

    def arrange(self, _e=None) -> None:
        width = self.winfo_width()
        x = y = line = 0
        for w in self.items:
            ww, hh = w.winfo_reqwidth(), w.winfo_reqheight()
            if x and width > 1 and x + ww > width:
                x, y, line = 0, y + line + self.gap, 0
            w.place_configure(x=x, y=y)
            x, line = x + ww + self.gap, max(line, hh)
        if int(str(self.cget("height"))) != y + line:
            self.configure(height=y + line)


SPLIT_HINT = " Click where the second line should start and press Enter."


class Piece:
    """One field of a row of the review window (a row has one until it is split)."""

    def __init__(self, frame: ttk.Frame, var: tk.StringVar, entry: tk.Entry, warning: ttk.Label | None, glue: str):
        self.frame, self.var, self.entry, self.warning = frame, var, entry, warning
        self.glue = glue  # what stood between this piece and the one before it


class Row:
    """The fields that one pasted line became. ``get`` / ``set`` treat them as one text, for the suggestion buttons:
    a split does not take a word away from its button."""

    SEP = "\x1f"  # cannot be typed, and ends a word

    def __init__(self, box: ttk.Frame, colour: str, long: bool):
        self.box, self.colour, self.long = box, colour, long
        self.pieces: list[Piece] = []

    def get(self) -> str:
        return self.SEP.join(p.var.get() for p in self.pieces)

    def set(self, text: str) -> None:
        for p, t in zip(self.pieces, text.split(self.SEP)):
            if p.var.get() != t:
                p.var.set(t)


class Offer:
    """One suggestion button of one line. ``state``: open (can be used), used (can be undone) or gone."""

    def __init__(self, row: int, var: Row, suggestion: LY.Suggestion):
        self.row, self.var, self.suggestion = row, var, suggestion
        self.key = (suggestion.old, suggestion.new)
        self.button: ttk.Button | None = None
        self.used = False
        self.before = self.after = ""  # the field around the last use, so that undo can restore it exactly
        self.state = "open"

    def refresh(self) -> None:
        s, text = self.suggestion, self.var.get()
        if self.used and GL.accept(text, LY.Suggestion(s.new, s.old)) != text:
            self.state = "used"
        elif GL.accept(text, s) != text:
            self.used, self.state = False, "open"
        else:
            self.state = "gone"
        if self.button is not None:
            mark = "\u2713 " if self.state == "used" else ""
            self.button.configure(text=f"{mark}{s.old} \u2192 {s.new}",
                                  style="Used.Small.TButton" if self.state == "used" else "Small.TButton")
            self.button.state(["disabled"] if self.state == "gone" else ["!disabled"])

    def use(self) -> None:
        if self.state == "open":
            self.before = self.var.get()
            self.after = GL.accept(self.before, self.suggestion)
            self.used = True
            self.var.set(self.after)

    def undo(self) -> None:
        if self.state == "used":
            text, s = self.var.get(), self.suggestion
            self.used = False
            # untouched since: restore it (a word that already was ``new`` before stays)
            self.var.set(self.before if text == self.after else GL.accept(text, LY.Suggestion(s.new, s.old)))


class LyricsPreview(tk.Toplevel):
    """Modal list: what was pasted on the left, what will be timed on the right (editable; Enter splits a line at
    the cursor). ``self.result`` is the list of lines after OK, or None after Cancel; ``self.readings`` how the accepted English words are sung."""

    def __init__(self, parent: tk.Misc, prepared: LY.PreparedLyrics, px=lambda n: n):
        super().__init__(parent)
        self.title("Check the lyrics")
        self.transient(parent)
        self.result: list[str] | None = None
        self.readings: dict[str, str] = {}
        self._entries: list[tk.StringVar] = []  # every field, in the order of the song
        self._rows: list[Row] = []
        self._px = px
        self._offers: list[Offer] = []
        self._traces: list[tuple[tk.StringVar, str]] = []
        self._batch = False  # several fields are being changed at once
        ttk.Style(self).configure("Used.Small.TButton", foreground=GOOD)
        self.minsize(px(640), px(420))
        self.geometry(f"{px(900)}x{px(620)}")
        c = prepared.counts()
        head = ttk.Frame(self, padding=(px(14), px(12), px(14), px(4)))
        head.pack(fill="x")
        ttk.Label(head, text="Please check these lines", font=F(13, True)).pack(anchor="w")
        bits = []
        if c["converted"]:
            bits.append(f"{c['converted']} Japanese line{'s' if c['converted'] != 1 else ''} turned into romaji")
        if c["removed"]:
            bits.append(f"{c['removed']} left out (not sung)")
        if c["cleaned"]:
            bits.append(f"{c['cleaned']} tidied")
        if prepared.blank:
            bits.append(f"{prepared.blank} blank line{'s' if prepared.blank != 1 else ''} ignored")
        self.summary = ttk.Label(head, text=("; ".join(bits) + "." if bits else ""), wraplength=px(840))
        self.summary.pack(anchor="w", pady=(2, 2))
        ttk.Label(head, wraplength=px(840), text=(
            ("The computer guesses how kanji are read, and songs often read them differently. " if c["converted"] else "")
            + "Please read the right-hand column and fix any line that is wrong (type it in romaji, the way it is sung). "
            "Words in CAPITAL LETTERS are treated as English. A line you empty is skipped. To split a line, click where "
            "the second one should start and press Enter; Backspace at the start of the new line joins them again.")
        ).pack(anchor="w")
        self.bar = self.bar_btn = None
        words = len({(s.old, s.new) for ln in prepared.lines for s in ln.suggestions})
        if words:
            self.bar = ttk.Frame(self, padding=(px(14), px(4), px(14), 0))
            self.bar.pack(fill="x")
            self.bar_btn = ttk.Button(self.bar, text="Use all", command=self.toggle_all)
            self.bar_btn.pack(side="right", padx=(px(8), 0))
            ttk.Label(self.bar, wraplength=px(720), font=F(10, True), text=(
                f"{words} spelling suggestion{'s' if words != 1 else ''}. Karaoke Mugen writes English words in English and in "
                "CAPITALS. Click the ones that are right for this song.")).pack(side="left")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=px(14), pady=px(6))
        canvas = tk.Canvas(body, highlightthickness=0, background=self._bg())
        sb = ttk.Scrollbar(body, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        inner.columnconfigure(0, weight=2, uniform="c")
        inner.columnconfigure(1, weight=3, uniform="c")
        self._canvas = canvas
        for i, ln in enumerate(prepared.lines):
            self._add_row(inner, i, ln, px)
        self._update_bar()
        for w in (canvas, inner, self):
            w.bind("<MouseWheel>", self._wheel, add="+")
            if sys.platform.startswith("linux"):  # Tk 8.6 there reports the wheel as mouse buttons 4 and 5
                w.bind("<Button-4>", lambda _e: canvas.yview_scroll(-1, "units"), add="+")
                w.bind("<Button-5>", lambda _e: canvas.yview_scroll(1, "units"), add="+")
        foot = ttk.Frame(self, padding=(px(14), px(4), px(14), px(12)))
        foot.pack(fill="x")
        self.ok_btn = ttk.Button(foot, text="Looks good, make karaoke", command=self.accept, default="active")
        self.ok_btn.pack(side="right")
        self.cancel_btn = ttk.Button(foot, text="Cancel", command=self.cancel)
        self.cancel_btn.pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self.cancel())
        self.bind("<Control-Return>", lambda e: self.accept())
        if MAC:
            self.bind("<Command-Return>", lambda e: self.accept())
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.wait_visibility()
        self.grab_set()
        self.ok_btn.focus_set()

    def _bg(self) -> str:
        return ttk.Style().lookup("TFrame", "background") or "#f0f0f0"

    def _wheel(self, e: tk.Event) -> None:
        self._canvas.yview_scroll(int(-e.delta / 120) or (-1 if e.delta > 0 else 1), "units")

    def _add_row(self, inner: tk.Misc, i: int, ln: LY.LyricLine, px) -> None:
        colour = {"converted": "#fff8c5", "removed": "#eaeef2", "cleaned": "#ddf4ff"}.get(ln.kind, "#ffffff")
        left = ttk.Frame(inner)
        left.grid(row=i, column=0, sticky="nsew", padx=(0, px(8)), pady=px(2))
        ttk.Label(left, text=ln.original, wraplength=px(330), foreground=MUTED if ln.kind == "removed" else "").pack(anchor="w")
        if ln.note:
            ttk.Label(left, text=ln.note, wraplength=px(330), foreground=MUTED, font=F(8)).pack(anchor="w")
        right = ttk.Frame(inner)
        right.grid(row=i, column=1, sticky="nsew", pady=px(2))
        right.columnconfigure(0, weight=1)
        box = ttk.Frame(right)
        box.grid(row=0, column=0, sticky="ew")
        long = bool(ln.warn) and ln.warn == GL.long_warning(ln.text)  # this warning follows the fields
        row = Row(box, colour, long)
        self._rows.append(row)
        self._add_piece(i, len(row.pieces), ln.text)
        if ln.warn and not long:
            ttk.Label(right, text=ln.warn, wraplength=px(450), foreground=BAD, font=F(8)).grid(
                row=1, column=0, sticky="w")
        if ln.suggestions:
            self._add_offers(right, i, row, ln.suggestions, px)

    def _add_piece(self, i: int, at: int, text: str, glue: str = "") -> Piece:
        """A new field as number ``at`` of row ``i``."""
        row, px = self._rows[i], self._px
        frame = ttk.Frame(row.box)
        frame.pack(fill="x", **({"after": row.pieces[at - 1].frame, "pady": (px(3), 0)} if at else {}))
        var = tk.StringVar(value=text)
        entry = tk.Entry(frame, textvariable=var, background=row.colour, relief="solid", borderwidth=1, font=F(10))
        entry.pack(fill="x", ipady=px(2))
        warning = ttk.Label(frame, wraplength=px(450), foreground=BAD, font=F(8)) if row.long else None
        piece = Piece(frame, var, entry, warning, glue)
        self._entries.insert(self._entries.index(row.pieces[at - 1].var) + 1 if at else len(self._entries), var)
        row.pieces.insert(at, piece)
        for key in ("<Return>", "<KP_Enter>"):
            entry.bind(key, lambda _e: self.split(i, piece))
        entry.bind("<Control-Return>", lambda _e: None)  # not a split: it goes on to the window's OK
        if MAC:
            entry.bind("<Command-Return>", lambda _e: None)
        entry.bind("<BackSpace>", lambda _e: self.join(i, piece))
        self._traces.append((var, var.trace_add("write", lambda *_a: self._edited(i))))
        self._warn(piece)
        return piece

    def _warn(self, piece: Piece) -> None:
        if piece.warning is None:
            return
        text = GL.long_warning(piece.var.get().strip())
        if text:
            piece.warning.configure(text=text + SPLIT_HINT)
            piece.warning.pack(anchor="w")
        else:
            piece.warning.pack_forget()

    def split(self, i: int, piece: Piece) -> str:
        """Cut the field at its cursor; what follows becomes the next line."""
        text, at = piece.var.get(), piece.entry.index("insert")
        head, tail = text[:at].rstrip(), text[at:].lstrip()
        if head and tail:  # at either end there is nothing to cut off
            glue = " " if len(head) + len(tail) < len(text) else ""
            new = self._add_piece(i, self._rows[i].pieces.index(piece) + 1, tail, glue)
            piece.var.set(head)
            new.entry.focus_set()
            new.entry.icursor(0)
            self.update_idletasks()
            if new.entry.winfo_rooty() + new.entry.winfo_height() > self._canvas.winfo_rooty() + self._canvas.winfo_height():
                self._canvas.yview_scroll(1, "units")
        return "break"

    def join(self, i: int, piece: Piece) -> str | None:
        """Backspace at the very start of a split-off field puts it back on the end of the field above."""
        pieces = self._rows[i].pieces
        n = pieces.index(piece)
        if not n or piece.entry.index("insert") or piece.entry.selection_present():
            return None  # an ordinary Backspace
        above = pieces[n - 1]
        head, tail = above.var.get(), piece.var.get()
        glue = piece.glue if head and tail else ""
        above.var.set(head + glue + tail)
        for var, name in [t for t in self._traces if t[0] is piece.var]:
            var.trace_remove("write", name)
            self._traces.remove((var, name))
        del self._entries[self._entries.index(piece.var)]
        pieces.remove(piece)
        piece.frame.destroy()
        above.entry.focus_set()
        above.entry.icursor(len(head))
        self._edited(i)
        return "break"

    def _add_offers(self, right: tk.Misc, i: int, row: Row, suggestions: list[LY.Suggestion], px) -> None:
        flow = FlowFrame(right, gap=px(4))
        flow.grid(row=2, column=0, sticky="ew", pady=(px(2), px(2)))
        for s in {(s.old, s.new): s for s in suggestions}.values():  # a word twice in a line: one button
            offer = Offer(i, row, s)
            offer.button = ttk.Button(flow, command=lambda o=offer: self.toggle(o))
            if s.why:
                Tooltip(offer.button, s.why)
            offer.refresh()
            flow.add(offer.button)
            self._offers.append(offer)

    def _edited(self, row: int) -> None:
        for p in self._rows[row].pieces:
            self._warn(p)
        for o in self._offers:
            if o.row == row:
                o.refresh()
        if not self._batch:
            self._update_bar()

    def _update_bar(self) -> None:
        if self.bar_btn is None:
            return
        states = {o.state for o in self._offers}
        self.bar_btn.configure(text="Undo all" if "used" in states and "open" not in states else "Use all")
        self.bar_btn.state(["!disabled"] if states & {"open", "used"} else ["disabled"])

    def _apply(self, offers: list[Offer], undo: bool) -> None:
        self._batch = True
        try:
            if undo:
                for o in reversed(offers):
                    o.undo()
            else:
                for o in offers:
                    o.use()
        finally:
            self._batch = False
        self._update_bar()

    def toggle(self, offer: Offer) -> None:
        """One decision per word: use (or undo) it in every line that offers it."""
        if offer.state != "gone":
            self._apply([o for o in self._offers if o.key == offer.key], undo=offer.state == "used")

    def toggle_all(self) -> None:
        undo = not any(o.state == "open" for o in self._offers)
        # longer words first, so that a phrase is taken before a word inside it
        self._apply(sorted(self._offers, key=lambda o: -len(o.suggestion.old)), undo)

    def lines(self) -> list[str]:
        return [v.get().strip() for v in self._entries if v.get().strip()]

    def accept(self) -> None:
        self.result = self.lines()
        self.readings = GL.readings([o.suggestion for o in self._offers if o.state == "used"])
        self._close()

    def cancel(self) -> None:
        self.result = None
        self._close()

    def _close(self) -> None:
        for var, name in self._traces:
            var.trace_remove("write", name)
        self._traces.clear()
        self._offers.clear()
        self._rows.clear()
        self._entries.clear()  # tkinter variables must be freed on this (the main) thread, not by a later garbage collection
        self.destroy()


# --------------------------------------------------------------------------------------
# Small widgets
# --------------------------------------------------------------------------------------


class DropBox(tk.Frame):
    """A frame around an input that shows a coloured edge while a file is dragged over it."""

    def __init__(self, parent: tk.Misc, bg: str, edge: int = 2):
        super().__init__(parent, background=bg, padx=edge, pady=edge)
        self._bg = bg

    def hover(self, on: bool) -> None:
        self.configure(background=ACCENT if on else self._bg)


class LogPanel(ttk.Frame):
    """Read-only, scrolling, time-stamped lines; keeps the last ``LOG_LINES``. It follows new lines only while the
    reader is at the bottom, so scrolling up to read is not interrupted. Fed from the window's thread only."""

    def __init__(self, parent: tk.Misc, px, bg: str):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        head = ttk.Frame(self)
        head.grid(row=0, column=0, columnspan=2, sticky="ew")
        head.columnconfigure(0, weight=1)
        ttk.Label(head, text="Details", font=F(10, True)).grid(row=0, column=0, sticky="w")
        self.btn_copy = ttk.Button(head, text="Copy", style="Small.TButton", command=self.copy)
        self.btn_copy.grid(row=0, column=1, sticky="e", pady=(0, px(2)))
        self._mono = tkfont.Font(family=tkfont.nametofont("TkFixedFont").actual("family"), size=9)  # kept alive here
        self.text = tk.Text(self, height=4, wrap="word", state="disabled", relief="solid", borderwidth=1, font=self._mono,
                            background="#ffffff")
        sb = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.grid(row=1, column=0, sticky="nsew")
        sb.grid(row=1, column=1, sticky="ns")
        self.text.tag_configure("warning", foreground=WARN)
        self.text.tag_configure("error", foreground=BAD)
        self.text.tag_configure("stamp", foreground=MUTED)

    def add(self, t: float, level: str, text: str) -> None:
        """One entry (it may span lines, like a traceback); only the first line gets the time."""
        first, *rest = log_line(t, level, text).rstrip().splitlines() or [""]
        stamp = first[:8]
        at_bottom = self.text.yview()[1] >= 0.999
        self.text.configure(state="normal")
        self.text.insert("end", stamp, "stamp")
        self.text.insert("end", first[8:] + "\n", level if level in ("warning", "error") else "")
        for ln in rest:
            self.text.insert("end", "          " + ln + "\n", level if level in ("warning", "error") else "")
        over = int(self.text.index("end-1c").split(".")[0]) - 1 - LOG_LINES
        if over > 0:
            self.text.delete("1.0", f"{over + 1}.0")
        self.text.configure(state="disabled")
        if at_bottom:
            self.text.see("end")

    def clear(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def contents(self) -> str:
        return self.text.get("1.0", "end-1c")

    def copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.contents())


class PropertiesDialog(tk.Toplevel):
    """The script properties of the file (Aegisub: Subtitles > Properties). Edits the window's own variables, so
    Title and Timing by are the same fields as on the main page."""

    def __init__(self, parent: tk.Misc, variables: dict[str, tk.StringVar], px=lambda n: n):
        super().__init__(parent)
        self.title("Script properties")
        self.transient(parent)
        self.resizable(True, False)
        self.minsize(px(520), px(200))
        body = ttk.Frame(self, padding=(px(16), px(14), px(16), px(8)))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(body, wraplength=px(560), justify="left", text=(
            "These are written at the top of the file and show in Aegisub under Subtitles > Properties. "
            "Empty ones are left out.")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, px(8)))
        self.entries: dict[str, ttk.Entry] = {}
        for i, (key, label, hint) in enumerate(PROPS):
            ttk.Label(body, text=label, font=F(10, True)).grid(row=1 + 2 * i, column=0, sticky="w", pady=(px(4), 0))
            e = ttk.Entry(body, textvariable=variables[key])
            e.grid(row=1 + 2 * i, column=1, sticky="ew", padx=(px(10), 0), pady=(px(4), 0))
            ttk.Label(body, text=hint, style="Muted.TLabel", wraplength=px(420), justify="left").grid(
                row=2 + 2 * i, column=1, sticky="w", padx=(px(10), 0))
            self.entries[key] = e
        foot = ttk.Frame(self, padding=(px(16), px(4), px(16), px(12)))
        foot.pack(fill="x")
        self.ok_btn = ttk.Button(foot, text="Close", command=self.destroy, default="active")
        self.ok_btn.pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self.destroy())
        self.wait_visibility()
        self.grab_set()
        self.entries["title"].focus_set()


class MoveDialog(tk.Toplevel):
    """Progress of moving the models to another folder. After it closed: ``files``, to remove from the old folder, or
    None if nothing was moved, with ``error`` saying why (empty after Cancel)."""

    def __init__(self, parent: tk.Misc, old: Path, new: Path, px=lambda n: n):
        super().__init__(parent)
        self.title("Moving the models")
        self.transient(parent)
        self.resizable(False, False)
        self.files: list[Path] | None = None
        self.error = ""
        self.job = Background()
        body = ttk.Frame(self, padding=(px(16), px(14), px(16), px(12)))
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Moving the models to\n{new}", wraplength=px(440), justify="left").pack(anchor="w")
        self.bar = ttk.Progressbar(body, maximum=1000, length=px(440))
        self.bar.pack(fill="x", pady=(px(10), px(10)))
        self.cancel_btn = ttk.Button(body, text="Cancel", command=self.job.cancel.set)
        self.cancel_btn.pack(side="right")
        self.bind("<Escape>", lambda e: self.job.cancel.set())
        self.protocol("WM_DELETE_WINDOW", self.job.cancel.set)
        self.wait_visibility()
        self.grab_set()

        def work(post, cancel):
            return PV.copy_models(old, new, cancel=cancel,
                                  progress=lambda done, total: post(Msg("progress", {"done": done, "total": total})))

        self.job.start(work, name="uika-move")
        self.after(50, self._poll)

    def _poll(self) -> None:
        for m in self.job.drain():
            if m.kind == "progress":
                self.bar.configure(value=int(1000 * m["done"] / m["total"]) if m["total"] else 0)
                continue
            if m.kind == "done":
                self.files = m["result"]
            elif m.kind == "failed":
                self.error = str(m["error"])
            self.destroy()
            return
        self.after(50, self._poll)


class SettingsDialog(tk.Toplevel):
    """Where the work runs, which fine-timing model file to use, whether to follow the Karaoke Mugen guidelines and
    where the downloaded models are kept. Edits the window's own variables."""

    def __init__(self, parent: tk.Misc, device_var: tk.StringVar, refiner_var: tk.StringVar, bg: str, px=lambda n: n,
                 on_device=None, on_choose=None, on_auto=None, km_var: tk.BooleanVar | None = None, on_km=None,
                 harder_var: tk.BooleanVar | None = None, harder_text: str = "",
                 models_var: tk.StringVar | None = None, on_models=None, on_default_models=None):
        super().__init__(parent)
        self.title("Settings")
        self.transient(parent)
        self.resizable(True, False)
        self.minsize(px(560), px(150))
        body = ttk.Frame(self, padding=(px(16), px(14), px(16), px(8)))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text="Run on:", font=F(10, True)).grid(row=0, column=0, sticky="w")
        self.device_box = ttk.Combobox(body, state="readonly", textvariable=device_var, values=list(DEVICE_LABELS.values()),
                                       width=40)
        self.device_box.grid(row=0, column=1, columnspan=2, sticky="w", padx=px(10))
        if on_device:
            self.device_box.bind("<<ComboboxSelected>>", on_device)
        ttk.Label(body, text="Fine-timing model file:", font=F(10, True)).grid(row=1, column=0, sticky="w", pady=(px(10), 0))
        self.model_box = DropBox(body, bg, 1)
        self.model_box.grid(row=1, column=1, sticky="ew", padx=px(10), pady=(px(10), 0))
        self.model_box.columnconfigure(0, weight=1)
        self.model_entry = ttk.Entry(self.model_box, textvariable=refiner_var)
        self.model_entry.grid(row=0, column=0, sticky="ew")
        rb = ttk.Frame(body)
        rb.grid(row=1, column=2, pady=(px(10), 0))
        ttk.Button(rb, text="Choose…", command=on_choose).pack(side="left")
        ttk.Button(rb, text="Automatic", command=on_auto).pack(side="left", padx=(px(4), 0))
        ttk.Label(body, text="Leave this on Automatic unless you were given a model file. You can also drop the .pt file "
                             "on the box.", style="Muted.TLabel", wraplength=px(500), justify="left").grid(
            row=2, column=1, columnspan=2, sticky="w", padx=px(10))
        self.msg = ttk.Label(body, text="", wraplength=px(500), justify="left")
        self.msg.grid(row=3, column=1, columnspan=2, sticky="w", padx=px(10), pady=(px(6), 0))
        self.km_check = None
        if km_var is not None:
            self.km_check = ttk.Checkbutton(body, text="Follow the Karaoke Mugen guidelines", variable=km_var, command=on_km)
            self.km_check.grid(row=4, column=1, columnspan=2, sticky="w", padx=px(10))
            ttk.Label(body, text="English in capitals, particles as wo / he, pauses timed, long lines split at pauses.",
                      style="Muted.TLabel", wraplength=px(500), justify="left").grid(
                row=5, column=1, columnspan=2, sticky="w", padx=px(10))
        self.harder_check = None
        if harder_var is not None:
            self.harder_check = ttk.Checkbutton(body, text="Try harder on difficult songs", variable=harder_var)
            self.harder_check.grid(row=6, column=1, columnspan=2, sticky="w", padx=px(10), pady=(px(8), 0))
            ttk.Label(body, text=harder_text, style="Muted.TLabel", wraplength=px(500), justify="left").grid(
                row=7, column=1, columnspan=2, sticky="w", padx=px(10))
        self.models_entry = None
        if models_var is not None:
            ttk.Label(body, text="Models folder:", font=F(10, True)).grid(row=8, column=0, sticky="w", pady=(px(10), 0))
            self.models_entry = ttk.Entry(body, textvariable=models_var, state="readonly")
            self.models_entry.grid(row=8, column=1, sticky="ew", padx=px(10), pady=(px(10), 0))
            mb = ttk.Frame(body)
            mb.grid(row=8, column=2, pady=(px(10), 0))
            ttk.Button(mb, text="Change…", command=on_models).pack(side="left")
            ttk.Button(mb, text="Default", command=on_default_models).pack(side="left", padx=(px(4), 0))
            ttk.Label(body, text="Where the downloaded models are kept. Changing it moves them there.",
                      style="Muted.TLabel", wraplength=px(500), justify="left").grid(
                row=9, column=1, columnspan=2, sticky="w", padx=px(10))
        foot = ttk.Frame(self, padding=(px(16), px(4), px(16), px(12)))
        foot.pack(fill="x")
        ttk.Button(foot, text="Close", command=self.destroy, default="active").pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.wait_visibility()
        self.grab_set()


# --------------------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------------------


class UikaApp:
    def __init__(self, root: tk.Tk, home: Path | None = None, manifest: Manifest | None = None):
        self.root = root
        self.home = home or store.app_home()
        self.manifest = manifest or load_manifest()
        self.settings = store.load_settings(self.home)
        self.bg = Background()
        self.engine = Engine()
        self.romanizer = LY.CutletRomanizer()
        self.status: PV.SetupStatus | None = None
        self.mode = "idle"  # setup | idle | preparing | running
        self.result: Result | None = None
        self.last_stage = ""
        self.t_start = 0.0
        self._retry_device: str | None = None
        self._last_lines: list[str] | None = None
        self._job_args: tuple[Path, Path] = (Path(), Path())
        self._auto_output = ""
        self._auto_title = ""
        self.intro_text = INTRO
        self._top: tk.Misc = root  # the window file dialogs belong to (a settings dialog while it is open)
        self._dialog_msg: ttk.Label | None = None
        self.pct = 0
        self.dnd = False  # drag and drop works (tkdnd loaded)
        self._drop_boxes: dict[str, DropBox] = {}
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        root.title(TITLE)
        root.minsize(min(self.px(680), root.winfo_screenwidth() - 40), min(self.px(560), root.winfo_screenheight() - 100))
        root.geometry(f"{min(self.px(860), root.winfo_screenwidth() - 40)}x{min(self.px(760), root.winfo_screenheight() - 100)}")
        self._style()
        self._wrapped: list[tuple[ttk.Label, int]] = []
        self.setup_page = ttk.Frame(root, padding=self.px(18))
        self.main_page = ttk.Frame(root, padding=self.px(12))
        self.main_page.bind("<Configure>", lambda e: self._rewrap(e.width))
        self.setup_page.bind("<Configure>", lambda e: self._rewrap(e.width))
        self.models_var = tk.StringVar(value=str(store.models_dir(self.home)))
        self._build_setup_page()
        self._build_main_page()
        self._setup_dnd()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Escape>", lambda e: self.cancel() if self.mode in ("setup", "running", "preparing") else None)
        root.after(100, self._poll)
        self.begin()

    # ---- helpers ----

    def px(self, n: float) -> int:
        return int(round(n * getattr(self, "scale", 1.0)))

    def _style(self) -> None:
        st = ttk.Style(self.root)
        if sys.platform == "win32" and "vista" in st.theme_names():
            st.theme_use("vista")
        elif sys.platform.startswith("linux") and "clam" in st.theme_names():
            st.theme_use("clam")  # the plainest of the built-in ones; Tk's default there looks like 1995
        elif MAC:
            self._light_windows()
        _fonts.clear()
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
            f = tkfont.nametofont(name)
            f.configure(size=10 + FONT_PLUS)
        tkfont.nametofont("TkFixedFont").configure(size=10 + FONT_PLUS)
        st.configure("Big.TButton", padding=(self.px(18), self.px(6)), font=F(11, True))
        st.configure("TButton", padding=(self.px(10), self.px(4)))
        st.configure("Small.TButton", padding=(self.px(8), self.px(1)))
        self._link_font = tkfont.Font(family=F(10).actual("family"), size=10 + FONT_PLUS,
                                      underline=True)  # kept: a style keeps no reference
        st.configure("Link.TLabel", foreground=ACCENT, font=self._link_font)
        st.map("Link.TLabel", foreground=[("disabled", MUTED)])
        st.configure("Title.TLabel", font=F(16, True))
        st.configure("Good.TLabel", foreground=GOOD)
        st.configure("Warn.TLabel", foreground=WARN)
        st.configure("Bad.TLabel", foreground=BAD)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("Accent.TLabel", foreground=ACCENT, font=F(10, True))

    def _light_windows(self) -> None:
        """macOS: keep every window light. The window's own colours are for a white background (dark mode: white on white)."""
        def light(w) -> None:
            try:
                self.root.tk.call("::tk::unsupported::MacWindowStyle", "appearance", w, "aqua")
            except tk.TclError as e:
                log.info("cannot set the light appearance: %s", e)

        light(self.root)
        self.root.bind_class("Toplevel", "<Map>", lambda e: light(e.widget), add="+")

    def _reg(self, label: ttk.Label, offset: int = 40) -> ttk.Label:
        """Keep ``label`` wrapped to the window's width (minus ``offset`` pixels of margin and columns)."""
        self._wrapped.append((label, self.px(offset)))
        return label

    def _rewrap(self, width: int) -> None:
        keep = []
        for label, off in self._wrapped:
            try:
                label.configure(wraplength=max(self.px(200), width - off))
                keep.append((label, off))
            except tk.TclError:  # destroyed (old result)
                pass
        self._wrapped = keep

    def _show(self, page: ttk.Frame) -> None:
        for p in (self.setup_page, self.main_page):
            p.pack_forget()
        page.pack(fill="both", expand=True)

    def _set(self, label: ttk.Label, text: str, style: str = "TLabel") -> None:
        label.configure(text=text, style=style)

    # ---- setup page ----

    def _build_setup_page(self) -> None:
        f = self.setup_page
        f.columnconfigure(1, weight=1)
        ttk.Label(f, text="Setting up Uika", style="Title.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        self.setup_intro = self._reg(ttk.Label(f, wraplength=self.px(760), justify="left"))
        self.setup_intro.grid(row=1, column=0, columnspan=3, sticky="w", pady=(self.px(6), self.px(14)))
        where = ttk.Frame(f)
        where.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, self.px(6)))
        where.columnconfigure(1, weight=1)
        ttk.Label(where, text="Models folder", font=F(10, True)).grid(row=0, column=0, sticky="w")
        self.setup_models = ttk.Entry(where, textvariable=self.models_var, state="readonly")
        self.setup_models.grid(row=0, column=1, sticky="ew", padx=self.px(8))
        self.btn_setup_folder = ttk.Button(where, text="Change…", command=self.choose_models_dir)
        self.btn_setup_folder.grid(row=0, column=2)
        self.btn_setup_default = ttk.Button(where, text="Default", command=self.default_models_dir)
        self.btn_setup_default.grid(row=0, column=3, padx=(self.px(4), 0))
        self.setup_rows: dict[str, dict[str, ttk.Widget]] = {}
        for i, key in enumerate(("ffmpeg", "aligner", "refiner", "vocals")):
            r = 3 + i * 2
            name = ttk.Label(f, text=PV.LABELS[key], font=F(10, True))
            name.grid(row=r, column=0, sticky="w", pady=(self.px(6), 0))
            state = ttk.Label(f, text="", style="Muted.TLabel")
            state.grid(row=r, column=1, columnspan=2, sticky="e", pady=(self.px(6), 0))
            bar = ttk.Progressbar(f, maximum=1000, length=self.px(300))
            bar.grid(row=r + 1, column=0, columnspan=3, sticky="ew", pady=(self.px(2), 0))
            self.setup_rows[key] = {"name": name, "state": state, "bar": bar}
        self.setup_error = self._reg(ttk.Label(f, text="", style="Bad.TLabel", wraplength=self.px(760), justify="left"))
        self.setup_error.grid(row=11, column=0, columnspan=3, sticky="w", pady=(self.px(14), 0))
        btns = ttk.Frame(f)
        btns.grid(row=12, column=0, columnspan=3, sticky="e", pady=(self.px(14), 0))
        self.btn_setup_download = ttk.Button(btns, text="Download", command=lambda: self.begin(download=True),
                                             default="active")
        self.btn_setup_cancel = ttk.Button(btns, text="Cancel", command=self.cancel)
        self.btn_setup_retry = ttk.Button(btns, text="Try again (continue download)",
                                          command=lambda: self.begin(download=True))
        self.btn_setup_clean = ttk.Button(btns, text="Start again from scratch",
                                          command=lambda: self.begin(True, download=True))
        self.btn_setup_skip = ttk.Button(btns, text="Continue without it", command=self._skip_optional)
        self.btn_setup_quit = ttk.Button(btns, text="Quit", command=self.on_close)
        for b in (*self._setup_button_row(), self.btn_setup_folder, self.btn_setup_default):
            b.bind("<Return>", lambda e: e.widget.invoke())
        f.rowconfigure(13, weight=1)

    def _setup_button_row(self) -> tuple[ttk.Button, ...]:
        return (self.btn_setup_download, self.btn_setup_cancel, self.btn_setup_retry, self.btn_setup_clean,
                self.btn_setup_skip, self.btn_setup_quit)

    def _setup_buttons(self, *shown: ttk.Button) -> None:
        for b in self._setup_button_row():
            b.pack_forget()
        for b in shown:
            b.pack(side="left", padx=(self.px(8), 0))
        if shown:
            shown[0].focus_set()
        for b in (self.btn_setup_folder, self.btn_setup_default):  # not while files are being written there
            b.state(["disabled"] if self.btn_setup_cancel in shown else ["!disabled"])

    def _setup_item_view(self) -> None:
        assert self.status
        for key, row in self.setup_rows.items():
            it = self.status.items.get(key)
            for w in row.values():  # the voice separator is only listed if it is wanted
                w.grid() if it else w.grid_remove()
            if it is None:
                continue
            bar: ttk.Progressbar = row["bar"]  # type: ignore[assignment]
            state: ttk.Label = row["state"]  # type: ignore[assignment]
            if it.ready:
                bar.configure(value=1000)
                self._set(state, "Ready. " + it.detail, "Good.TLabel")
            elif not it.can_download:
                bar.configure(value=0)
                self._set(state, it.detail, "Warn.TLabel")
            else:
                bar.configure(value=0)
                self._set(state, f"{it.detail}, {human_bytes(it.download_bytes)}", "Muted.TLabel")

    def refresh_status(self) -> PV.SetupStatus:
        explicit = RF.explicit_setting(self.settings.refiner_path)
        self.status = PV.check_setup(self.home, self.manifest, explicit, vocals=self.settings.wants_harder())
        return self.status

    def begin(self, clean: bool = False, download: bool | None = None) -> None:
        """Look at what is there; open the main page, or download what is missing. ``download``: False waits for the
        Download button; None does that only before the very first download, when the folder can still be chosen."""
        if clean:
            PV.clean_partial(self.home, self.manifest)
        st = self.refresh_status()
        if not st.missing:
            self._after_setup()
            return
        self.mode = "setup"
        self._show(self.setup_page)
        self.setup_error.configure(text="")
        if download is None:
            download = not PV.first_download(self.home, st)
        n = st.download_bytes
        self.setup_intro.configure(text=(
            f"Uika needs to download a few things, once: about {human_bytes(n)} in all. After that it works without "
            "an internet connection. " + ("If the download stops, run Uika again and it continues where it stopped."
                                          if download else
                                          "Choose where to keep the models if you like, then press Download.")))
        self._setup_item_view()
        if not download:
            self._setup_buttons(self.btn_setup_download, self.btn_setup_skip if st.ready else self.btn_setup_quit)
            return
        self._setup_buttons(self.btn_setup_cancel)
        explicit = RF.explicit_setting(self.settings.refiner_path)
        harder = self.settings.wants_harder()

        def job(post, cancel):
            def prog(key: str, done: int, total: int) -> None:
                post(Msg("progress", {"key": key, "done": done, "total": total}))
            return PV.run_setup(self.home, self.manifest, explicit_refiner=explicit, progress=prog, cancel=cancel,
                                vocals=harder)

        self.bg.start(job, name="uika-setup")

    def _on_setup_progress(self, m: Msg) -> None:
        row = self.setup_rows[m["key"]]
        done, total = m["done"], m["total"]
        row["bar"].configure(value=int(1000 * done / total) if total else 0)  # type: ignore[union-attr]
        self._set(row["state"], f"Downloading {human_bytes(done)} of {human_bytes(total)}", "TLabel")  # type: ignore[arg-type]

    def _on_setup_done(self, res: PV.SetupResult) -> None:
        st = self.refresh_status()
        if not res.errors and not st.missing:
            self._after_setup()
            return
        self._setup_item_view()
        msgs = [f"{PV.LABELS[k]}: {e}" for k, e in res.errors.items()]
        self.setup_error.configure(text="\n\n".join(msgs) or "Some downloads are still missing.")
        self._setup_stopped()
        self.mode = "setup"

    def _setup_stopped(self) -> None:
        """The buttons after a download that failed or was stopped: only optional things missing -> one can go on."""
        assert self.status
        self._setup_buttons(self.btn_setup_retry, self.btn_setup_clean,
                            self.btn_setup_skip if self.status.ready else self.btn_setup_quit)

    def _skip_optional(self) -> None:
        if self.settings.wants_harder() and self.refresh_status().vocals is None:  # do not ask again at every start
            self.harder_var.set(False)
            self._remember()
        self.refresh_status()
        self._after_setup()

    def _after_setup(self) -> None:
        self.mode = "idle"
        self._refresh_banner()
        self._show(self.main_page)
        self.song_entry.focus_set()

    # ---- main page ----

    def _build_main_page(self) -> None:
        f = self.main_page
        f.columnconfigure(1, weight=1)
        px = self.px
        bg = self._page_bg()
        ttk.Label(f, text="Uika", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        self.banner = self._reg(ttk.Label(f, text="", style="Muted.TLabel", wraplength=px(400), justify="right"), 300)
        self.banner.grid(row=0, column=1, sticky="e", padx=px(8))
        self.btn_settings = ttk.Button(f, text="Settings…", command=self.edit_settings)
        self.btn_settings.grid(row=0, column=2, sticky="ew")
        self.intro = self._reg(ttk.Label(f, text=self.intro_text, wraplength=px(780)))
        self.intro.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, px(8)))
        self.song_var, self.out_var = tk.StringVar(), tk.StringVar()
        ttk.Label(f, text="1. Song", font=F(10, True)).grid(row=2, column=0, sticky="w")
        song_box = DropBox(f, bg)
        song_box.grid(row=2, column=1, sticky="ew", padx=px(6), pady=px(1))
        song_box.columnconfigure(0, weight=1)
        self.song_entry = ttk.Entry(song_box, textvariable=self.song_var)
        self.song_entry.grid(row=0, column=0, sticky="ew")
        self.btn_song = ttk.Button(f, text="Choose song…", underline=7, command=self.choose_song)
        self.btn_song.grid(row=2, column=2, sticky="ew")
        lab = ttk.Frame(f)
        lab.grid(row=3, column=0, sticky="nw", pady=(px(6), 0))
        ttk.Label(lab, text="2. Lyrics", font=F(10, True)).pack(anchor="w")
        self.btn_clear = ttk.Label(lab, text="Clear", style="Link.TLabel", cursor="hand2")  # a link: it takes little room
        self.btn_clear.pack(anchor="w", pady=(px(2), 0))
        self.btn_clear.bind("<Button-1>", lambda e: self.clear_lyrics())
        lyr_box = DropBox(f, bg)
        lyr_box.grid(row=3, column=1, sticky="nsew", padx=px(6), pady=(px(6), px(1)))
        lyr_box.rowconfigure(0, weight=1)
        lyr_box.columnconfigure(0, weight=1)
        box = ttk.Frame(lyr_box)
        box.grid(row=0, column=0, sticky="nsew")
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.lyrics = tk.Text(box, height=2, wrap="word", undo=True, font=F(10), relief="solid", borderwidth=1)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.lyrics.yview)
        self.lyrics.configure(yscrollcommand=sb.set)
        self.lyrics.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.lyrics.bind("<Tab>", lambda e: (e.widget.tk_focusNext().focus(), "break")[1])
        self.lyrics.bind("<Shift-Tab>", lambda e: (e.widget.tk_focusPrev().focus(), "break")[1])
        # the hint lives inside the empty lyrics box (it takes no room of its own and goes away with the first text)
        self.lyrics_hint = tk.Label(self.lyrics, text=LYRICS_HINT, justify="left", anchor="nw", background="#ffffff",
                                    foreground=MUTED, font=F(10), cursor="xterm")
        self.lyrics_hint.place(x=px(4), y=px(2))
        self.lyrics_hint.bind("<Button-1>", lambda e: self.lyrics.focus_set())
        self.lyrics.bind("<Configure>", lambda e: self.lyrics_hint.configure(wraplength=max(px(120), e.width - px(12))), add="+")
        self.lyrics.bind("<<Modified>>", self._lyrics_modified)
        self.btn_open_lyrics = ttk.Button(f, text="Open .txt file…", underline=0, command=self.open_lyrics_file)
        self.btn_open_lyrics.grid(row=3, column=2, sticky="new", pady=(px(6), 0))
        ttk.Label(f, text="3. Save as", font=F(10, True)).grid(row=5, column=0, sticky="w", pady=(px(6), 0))
        out_box = DropBox(f, bg)
        out_box.grid(row=5, column=1, sticky="ew", padx=px(6), pady=(px(6), px(1)))
        out_box.columnconfigure(0, weight=1)
        self.out_entry = ttk.Entry(out_box, textvariable=self.out_var)
        self.out_entry.grid(row=0, column=0, sticky="ew")
        self.btn_out = ttk.Button(f, text="Change…", command=self.choose_output)
        self.btn_out.grid(row=5, column=2, sticky="ew", pady=(px(6), 0))
        # script properties: the two that matter on the main page, the rest in a dialog
        self.prop_vars = {k: tk.StringVar(value=getattr(self.settings, k, "")) for k, _, _ in PROPS}
        self.title_var, self.timing_var = self.prop_vars["title"], self.prop_vars["timing_by"]
        ttk.Label(f, text="File info", font=F(10, True)).grid(row=6, column=0, sticky="w", pady=(px(6), 0))
        info = ttk.Frame(f)
        info.grid(row=6, column=1, sticky="ew", padx=px(8), pady=(px(6), 0))
        info.columnconfigure(1, weight=3)
        info.columnconfigure(3, weight=2)
        ttk.Label(info, text="Title").grid(row=0, column=0, sticky="w")
        self.title_entry = ttk.Entry(info, textvariable=self.title_var, width=12)
        self.title_entry.grid(row=0, column=1, sticky="ew", padx=(px(6), px(14)))
        ttk.Label(info, text="Timing by").grid(row=0, column=2, sticky="w")
        self.timing_entry = ttk.Entry(info, textvariable=self.timing_var, width=10)
        self.timing_entry.grid(row=0, column=3, sticky="ew", padx=(px(6), 0))
        self.btn_props = ttk.Button(f, text="Script properties…", command=self.edit_properties)
        self.btn_props.grid(row=6, column=2, sticky="ew", pady=(px(6), 0))
        for w in (self.title_entry, self.timing_entry):
            w.bind("<FocusOut>", self._remember)
        # settings live in a dialog (device, model file); their variables belong to the window
        self.device_var = tk.StringVar(value=DEVICE_LABELS[self.settings.device])
        self.refiner_var = tk.StringVar(value=self.settings.refiner_path)
        self._readings: dict[str, str] = {}  # of the lyrics being timed: {"BED": "beddo"}
        self.km_var = tk.BooleanVar(value=self.settings.km_rules)
        self._harder_shown = self.settings.wants_harder()  # what the checkbox shows without a click of the user
        self.harder_var = tk.BooleanVar(value=self._harder_shown)
        self._drop_boxes = {"song": song_box, "lyrics": lyr_box, "output": out_box}
        # go
        go = ttk.Frame(f)
        go.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(px(8), 0))
        go.columnconfigure(2, weight=1)
        self.btn_make = ttk.Button(go, text="Make karaoke", style="Big.TButton", underline=0, command=self.start, default="active")
        self.btn_make.grid(row=0, column=0)
        self.btn_cancel = ttk.Button(go, text="Cancel", command=self.cancel)
        self.btn_cancel.grid(row=0, column=1, padx=(px(8), 0))
        self.btn_cancel.state(["disabled"])
        self.step_label = ttk.Label(go, text="", font=F(10, True))
        self.step_label.grid(row=0, column=2, sticky="w", padx=px(14))
        self.bar = ttk.Progressbar(f, maximum=1000)
        self.bar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(px(6), 0))
        self.msg = self._reg(ttk.Label(f, text="", wraplength=px(500), justify="left"), 170)
        self.msg.grid(row=9, column=0, columnspan=2, sticky="w", pady=(px(4), 0))
        self.details_var = tk.BooleanVar(value=self.settings.show_details)
        self.details_check = ttk.Checkbutton(f, text="Show details", variable=self.details_var, command=self._toggle_details)
        self.details_check.grid(row=9, column=2, sticky="e", pady=(px(4), 0))
        self.result_box = ttk.Frame(f)
        self.result_box.grid(row=10, column=0, columnspan=3, sticky="ew")
        self.result_box.columnconfigure(0, weight=1)
        self.log_panel = LogPanel(f, px, bg)
        f.rowconfigure(3, weight=1, minsize=px(40))
        self._show_details(self.details_var.get())
        self._lyrics_modified()
        for w in (self.btn_song, self.btn_open_lyrics, self.btn_out, self.btn_make, self.btn_cancel,
                  self.btn_props, self.btn_settings):
            w.bind("<Return>", lambda e: e.widget.invoke())
        self.root.bind("<Alt-s>", lambda e: self.btn_song.invoke())
        self.root.bind("<Alt-o>", lambda e: self.btn_open_lyrics.invoke())
        self.root.bind("<Alt-m>", lambda e: self.btn_make.invoke())
        self.root.bind("<Control-Return>", lambda e: self.btn_make.invoke())
        if MAC:
            self.root.bind("<Command-Return>", lambda e: self.btn_make.invoke())

    def _lyrics_modified(self, _e=None) -> None:
        self.lyrics.edit_modified(False)
        if self.lyrics.get("1.0", "end-1c"):
            self.lyrics_hint.place_forget()
        else:
            self.lyrics_hint.place(x=self.px(4), y=self.px(2))

    def _page_bg(self) -> str:
        return ttk.Style().lookup("TFrame", "background") or "#f0f0f0"

    def _refresh_banner(self) -> None:
        st = self.status or self.refresh_status()
        c = st.refiner
        if c.available:
            self._set(self.banner, "Fine timing: ready", "Good.TLabel")
        else:
            self._set(self.banner, "Fine timing: not available yet. Songs are timed with the first stage only "
                                   "(less precise).", "Warn.TLabel")

    # ---- settings ----

    def _device_key(self) -> str:
        v = self.device_var.get()
        return next((k for k, lab in DEVICE_LABELS.items() if lab == v), "auto")

    def _collect_settings(self) -> store.Settings:
        """The settings as the window shows them now (every field the window does not own stays as it was)."""
        props = {k: v.get().strip() for k, v in self.prop_vars.items() if k != "title"}  # the title is not remembered
        return replace(self.settings, device=self._device_key(), refiner_path=self.refiner_var.get().strip(),
                       km_rules=self.km_var.get(), harder=self._harder_choice(), **props).normalised()

    def _harder_choice(self) -> str:
        """The user's own choice once the checkbox was clicked; until then as it was (at first "auto")."""
        on = self.harder_var.get()
        return self.settings.harder if on == self._harder_shown else "on" if on else "off"

    def _save_settings(self, _e=None) -> None:
        self.settings = self._collect_settings()
        store.save_settings(self.settings, self.home)
        self._harder_shown = self.settings.wants_harder()  # another device can change it
        self.harder_var.set(self._harder_shown)
        self.refresh_status()
        self._refresh_banner()

    def _remember(self, _e=None) -> None:
        """Save the remembered script properties (cheap: no check of the downloads)."""
        self.settings = self._collect_settings()
        self._harder_shown = self.harder_var.get()
        store.save_settings(self.settings, self.home)

    def _toggle_details(self) -> None:
        on = self.details_var.get()
        self._show_details(on)
        self.settings = replace(self.settings, show_details=on)
        store.save_settings(self.settings, self.home)

    def _show_details(self, on: bool) -> None:
        """Show or hide the details panel (the lines stay either way)."""
        self.details_var.set(on)
        if on:
            self.log_panel.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(self.px(6), 0))
            self.main_page.rowconfigure(11, weight=1, minsize=self.px(56))
        else:
            self.log_panel.grid_remove()
            self.main_page.rowconfigure(11, weight=0, minsize=0)

    def _log(self, text: str, level: str = "info") -> None:
        self.log_panel.add(time.time(), level, text)

    def edit_properties(self) -> None:
        dlg = PropertiesDialog(self.root, self.prop_vars, self.px)
        self.root.wait_window(dlg)
        self._remember()

    def edit_settings(self) -> None:
        v = self.manifest.vocals
        size = "" if v is None or PV.vocals_file(self.home, self.manifest) else (
            f" Downloads {human_bytes(v.file.size or 0)} once, when you close this window.")
        dlg = SettingsDialog(self.root, self.device_var, self.refiner_var, self._page_bg(), self.px, self._save_settings,
                             self.choose_refiner, self.reset_refiner, self.km_var, self._save_settings,
                             self.harder_var if v else None,
                             "If Uika is unsure about many lines, it takes the instruments out and listens again to the "
                             "voice alone. Takes a few seconds with a graphics card; without one, about four times the length of the song." + size,
                             self.models_var, self.choose_models_dir, self.default_models_dir)
        before = store.models_dir(self.home)
        dlg.model_entry.bind("<FocusOut>", self._save_settings)
        self._top, self._dialog_msg, self._drop_boxes["model"] = dlg, dlg.msg, dlg.model_box
        if self.dnd:
            self._register_drop(dlg.model_box, "model")
            self._register_drop(dlg.model_entry, "model")
        self.root.wait_window(dlg)
        self._top, self._dialog_msg = self.root, None
        self._drop_boxes.pop("model", None)
        self._save_settings()
        if self.settings.wants_harder() and self.manifest.vocals and self.status and self.status.vocals is None:
            self.begin(download=True)
        elif store.models_dir(self.home) != before and self.status and not self.status.ready:
            self.begin()

    def choose_models_dir(self) -> None:
        start = store.models_dir(self.home)
        while not start.is_dir() and start.parent != start:
            start = start.parent
        p = filedialog.askdirectory(parent=self._top, title="Folder for the models", initialdir=str(start))
        if p:
            self.set_models_dir(store.models_folder_for(Path(p)))

    def default_models_dir(self) -> None:
        self.set_models_dir(self.home / "models")

    def set_models_dir(self, new: Path) -> None:
        """Keep the models in ``new`` from now on; what is downloaded already moves there."""
        old = store.models_dir(self.home)
        if new == old:
            return
        try:
            PV.check_writable(new)
        except OSError as e:
            messagebox.showerror(TITLE, f"Uika cannot write to this folder:\n{new}\n\n{e}", parent=self._top)
            return
        files: list[Path] = []
        if PV.model_files(old):
            self.engine.drop_models()  # a loaded model keeps its file open
            dlg = MoveDialog(self._top, old, new, self.px)
            self.root.wait_window(dlg)
            if self._top is not self.root:
                self._top.grab_set()  # the settings dialog is the modal one again
            if dlg.files is None:
                if dlg.error:
                    messagebox.showerror(TITLE, dlg.error, parent=self._top)
                return
            files = dlg.files
        self.settings = replace(self.settings, models_dir="" if new == self.home / "models" else str(new))
        store.save_settings(self.settings, self.home)
        if store.models_dir(self.home) != new:  # the old files are only removed once the choice is kept
            messagebox.showerror(TITLE, "The choice could not be saved, so the old folder stays in use.", parent=self._top)
            return
        PV.remove_moved(old, files, keep=self.settings.refiner_path)
        self.models_var.set(str(new))
        log.info("models folder: %s", new)
        if self.mode == "setup":
            self.begin(download=False)

    def choose_refiner(self) -> None:
        p = filedialog.askopenfilename(parent=self._top, title="Fine-timing model file",
                                       filetypes=[("Model file", "*.pt"), ("All files", "*.*")])
        if p:
            self.refiner_var.set(p)
            self._save_settings()

    def reset_refiner(self) -> None:
        self.refiner_var.set("")
        self._save_settings()

    # ---- inputs ----

    def _start_dir(self) -> str | None:
        d = self.settings.last_dir
        return d if d and Path(d).is_dir() else None

    def _remember_dir(self, p: str) -> None:
        self.settings.last_dir = str(Path(p).parent)
        store.save_settings(self.settings, self.home)

    def set_song(self, path: str | Path) -> None:
        p = Path(path)
        self.song_var.set(str(p))
        if not self.out_var.get() or self.out_var.get() == self._auto_output:
            self._auto_output = str(default_output(p))
            self.out_var.set(self._auto_output)
        if not self.title_var.get().strip() or self.title_var.get() == self._auto_title:  # not one the user typed
            self._auto_title = p.stem
            self.title_var.set(self._auto_title)

    def set_lyrics(self, text: str) -> None:
        """Replace the lyrics. Ctrl+Z brings back what was there (the delete and the insert are one undo step)."""
        box = self.lyrics
        box.configure(autoseparators=False)
        try:
            box.edit_separator()
            box.delete("1.0", "end")
            box.insert("1.0", text)
            box.edit_separator()
        finally:
            box.configure(autoseparators=True)

    def clear_lyrics(self) -> None:
        if self.mode != "idle":
            return
        self.lyrics.edit_separator()
        self.lyrics.delete("1.0", "end")
        self.lyrics.edit_separator()

    def set_output(self, path: str | Path) -> None:
        self.out_var.set(str(path))

    def choose_song(self) -> None:
        p = filedialog.askopenfilename(parent=self.root, title="Choose the song", initialdir=self._start_dir(),
                                       filetypes=MEDIA_TYPES)
        if p:
            self.set_song(p)
            self._remember_dir(p)

    def open_lyrics_file(self) -> None:
        p = filedialog.askopenfilename(parent=self.root, title="Open lyrics", initialdir=self._start_dir(),
                                       filetypes=[("Text files", "*.txt *.lrc"), ("All files", "*.*")])
        if p:
            try:
                self.set_lyrics(LY.read_text_file(p))
            except OSError as e:
                messagebox.showerror(TITLE, f"Could not read that file:\n{e}", parent=self.root)

    def choose_output(self) -> None:
        cur = Path(self.out_var.get() or "song.ass")
        p = filedialog.asksaveasfilename(parent=self.root, title="Save the karaoke file as", defaultextension=".ass",
                                         initialdir=str(cur.parent) if cur.parent.is_dir() else self._start_dir(),
                                         initialfile=cur.name, filetypes=[("Aegisub subtitles", "*.ass")],
                                         confirmoverwrite=False)
        if p:
            self.out_var.set(p)

    # ---- drag and drop ----

    def _setup_dnd(self) -> None:
        """Let files be dropped on the window and on each input. Without tkdnd the window works as before."""
        try:
            from tkinterdnd2 import DND_FILES, DND_TEXT, TkinterDnD

            TkinterDnD._require(self.root)  # loads tkdnd into this Tk (a plain Tk() is enough)
        except Exception as e:  # the package is missing or tkdnd cannot load
            log.info("Drag and drop is not available (%s: %s); files can still be chosen with the buttons.",
                     type(e).__name__, e)
            return
        self._dnd_files, self._dnd_text = DND_FILES, DND_TEXT
        try:
            for target, widgets in {"window": [self.main_page], "song": [self._drop_boxes["song"], self.song_entry],
                                    "lyrics": [self._drop_boxes["lyrics"], self.lyrics],
                                    "output": [self._drop_boxes["output"], self.out_entry]}.items():
                for w in widgets:
                    self._register_drop(w, target)
        except Exception as e:
            log.info("Drag and drop could not be set up (%s: %s).", type(e).__name__, e)
            return
        self.dnd = True
        self.intro_text = INTRO + INTRO_DND
        self._set(self.intro, self.intro_text)

    def _register_drop(self, w: tk.Misc, target: str) -> None:
        """Make ``w`` accept files (the lyrics box also text) as ``target`` (see :mod:`uika.app.dropping`)."""
        w.drop_target_register(*((self._dnd_files, self._dnd_text) if w is self.lyrics else (self._dnd_files,)))
        w.dnd_bind("<<DropEnter>>", lambda e, t=target: self._drop_enter(e, t))
        w.dnd_bind("<<DropLeave>>", lambda e, t=target: self._drop_leave(e, t))
        w.dnd_bind("<<Drop>>", lambda e, t=target: self._drop(e, t))

    def _hover(self, where: str | None) -> None:
        """Show what a drop would do: a coloured edge on the box under the mouse, and a line of help on top."""
        for t, box in self._drop_boxes.items():
            box.hover(t == where)
        if where is None:
            self._set(self.intro, self.intro_text)
        elif where == "window":
            self._set(self.intro, DR.WINDOW_HELP, "Accent.TLabel")
        else:
            self._set(self.intro, DR.HOVER[where], "Accent.TLabel")

    def _drop_enter(self, e, target: str):
        if self.mode != "idle":
            return "refuse_drop"
        self._hover(target)
        return e.action

    def _drop_leave(self, e, target: str):
        self._hover(None)
        return e.action

    def _drop(self, e, target: str):
        self._hover(None)
        if self.mode != "idle":
            self._log("Something was dropped on the window while Uika was busy. It was ignored.", "warning")
            return "refuse_drop"
        try:
            if e.type == self._dnd_text:
                self._drop_text(e)
            else:
                paths = list(self.root.tk.splitlist(e.data))  # handles {names with spaces} and any characters
                self.apply_drop(DR.plan_drop(paths, None if target == "window" else target,
                                             current_output=self.out_var.get(), song=self.song_var.get()))
        except Exception as ex:  # a bad drop must never take the window down
            log.exception("drop failed")
            self._error(f"That drop did not work ({type(ex).__name__}: {ex}).")
        return e.action

    def _drop_text(self, e) -> None:
        """Dropped text (not files) goes into the lyrics where it was dropped; Ctrl+Z takes it out again."""
        text = str(e.data).replace("\r\n", "\n")
        if not text.strip():
            return
        box = self.lyrics
        try:
            at = box.index(f"@{int(e.x_root) - box.winfo_rootx()},{int(e.y_root) - box.winfo_rooty()}")
        except tk.TclError:
            at = "end-1c"
        box.edit_separator()
        box.insert(at, text)
        box.edit_separator()
        self._clear_result()
        self._set(self.msg, "Lyrics: text added.", "Good.TLabel")

    def apply_drop(self, plan: DR.DropPlan) -> None:
        """Carry out a :func:`~uika.app.dropping.plan_drop` plan; the message area says what happened."""
        problems = [plan.message] if plan.message else []
        got = DR.DropPlan(message="")
        if plan.song is not None:
            self.set_song(plan.song)
            self._remember_dir(plan.song)
            got.song = plan.song
        if plan.lyrics is not None:
            try:
                if Path(plan.lyrics).stat().st_size > 2_000_000:
                    raise ValueError("it is too large to be a lyrics file")
                self.set_lyrics(LY.read_text_file(plan.lyrics))
                got.lyrics = plan.lyrics
            except (OSError, ValueError) as ex:
                problems.append(f'"{Path(plan.lyrics).name}" could not be read as lyrics: {ex}')
        if plan.model is not None:
            self.refiner_var.set(plan.model)
            self._save_settings()
            got.model = plan.model
        if plan.output is not None:
            self.set_output(plan.output)
            got.output = plan.output
        if got.used:
            self._clear_result()
        taken = DR.summary(got)
        self._log(f"Dropped: {taken or 'nothing used'}" + ("".join(" " + p for p in problems)),
                  "warning" if problems else "info")
        text = " ".join([taken, *problems]) if got.used else (" ".join(problems) or "Nothing usable was dropped.")
        style = ("Warn.TLabel" if problems else "Good.TLabel") if got.used else "Bad.TLabel"
        for label in (self.msg, self._dialog_msg):  # the dialog, if one is open, shows it too
            if label is not None:
                self._set(label, text, style)

    # ---- running ----

    def _lock(self, busy: bool) -> None:
        state = ["disabled"] if busy else ["!disabled"]
        for w in (self.btn_song, self.btn_open_lyrics, self.btn_out, self.btn_make, self.btn_clear, self.song_entry,
                  self.out_entry, self.title_entry, self.timing_entry, self.btn_props, self.btn_settings):
            w.state(state)
        self.lyrics.configure(state="disabled" if busy else "normal")
        self.btn_cancel.state(["!disabled"] if busy else ["disabled"])

    def _error(self, text: str) -> None:
        self._set(self.msg, text, "Bad.TLabel")

    def ask_overwrite(self, path: Path) -> bool:
        return messagebox.askyesno(TITLE, f"{path.name} already exists.\n\nReplace it?", parent=self.root, icon="warning",
                                   default="no")

    def review_lyrics(self, prepared: LY.PreparedLyrics) -> list[str] | None:
        dlg = LyricsPreview(self.root, prepared, self.px)
        self.root.wait_window(dlg)
        gc.collect()
        self._readings = dlg.readings
        return dlg.result

    def start(self, device_override: str | None = None) -> None:
        if self.mode != "idle":
            return
        song = Path(self.song_var.get().strip().strip('"'))
        out = Path(self.out_var.get().strip().strip('"')) if self.out_var.get().strip() else None
        text = self.lyrics.get("1.0", "end")
        self._clear_result()
        if not self.song_var.get().strip() or not song.is_file():
            self._error("Please choose a song first (the file was not found)." if self.song_var.get().strip()
                        else "Please choose a song first.")
            self.song_entry.focus_set()
            return
        if not text.strip():
            self._error("Please paste the lyrics, or open a .txt file.")
            self.lyrics.focus_set()
            return
        if out is None:
            self._error("Please say where to save the file.")
            return
        if out.suffix.lower() != ".ass":
            out = out.with_name(out.name + ".ass")
            self.out_var.set(str(out))
        if out.exists() and not self.ask_overwrite(out):
            return
        self._retry_device = device_override
        self.mode = "preparing"
        self._lock(True)
        self._remember()
        if device_override is None:  # a retry on the CPU keeps the lines of the failed try
            self.log_panel.clear()
        self._log(f"Starting: {song.name}" + (f" (again, on {device_override})" if device_override else ""))
        self.bar.configure(value=0)
        self.pct = 0
        self.last_stage = ""
        self._set(self.msg, "", "TLabel")
        self.t_start = time.monotonic()
        self._job_args = (song, out)
        if device_override and self._last_lines:  # "try again on the CPU": the lyrics were already checked
            self._launch(self._last_lines)
            return
        self._set(self.step_label, "Reading the lyrics…")
        self.root.configure(cursor="watch")
        rom, km = self.romanizer, self.settings.km_rules

        def read(post, cancel):
            prepared = LY.prepare_lyrics(text, rom)
            return GL.apply_guidelines(prepared) if km else prepared

        self.bg.start(read, name="uika-lyrics")

    def _on_prepared(self, prepared: LY.PreparedLyrics) -> None:
        self.root.configure(cursor="")
        lines = prepared.sung
        c = prepared.counts()
        self._log(f"Lyrics: {len(lines)} lines to time; {c['converted']} converted from Japanese, {c['removed']} left out, "
                  f"{c['cleaned']} tidied, {prepared.blank} blank")
        self._readings = {}
        if prepared.needs_review:
            lines = self.review_lyrics(prepared)
            if lines is None:
                self._finish_idle("Cancelled. Nothing was made.")
                return
        if not lines:
            self._finish_idle("There are no lyrics left to time.", error=True)
            return
        self._launch(lines)

    def _launch(self, lines: list[str]) -> None:
        self._last_lines = list(lines)
        song, out = self._job_args
        st = self.refresh_status()
        ff, al = st.items["ffmpeg"].path, st.items["aligner"].path
        if ff is None or al is None:
            self._finish_idle("Setup is not finished. Restart Uika to download the missing files.", error=True)
            return
        device = self._retry_device or self.settings.device
        job = Job(song, lines, out, ff, al, device, st.refiner.path, st.refiner.note,
                  self.settings.script_props(self.title_var.get().strip()), km_rules=self.settings.km_rules,
                  readings=self._readings, vocals=st.vocals)
        self.mode = "running"
        self.t_start = time.monotonic()
        self.bar.configure(value=0)
        self.bg.start(self.engine.run, job, name="uika-job")

    def cancel(self) -> None:
        if self.bg.running:
            self.bg.cancel.set()
            if self.mode == "running":
                self._set(self.step_label, "Stopping… (finishing the current step)")
            elif self.mode == "setup":
                self._set(self.setup_error, "Stopping…")

    def _finish_idle(self, text: str = "", error: bool = False) -> None:
        self.mode = "idle"
        self.root.configure(cursor="")
        self._lock(False)
        self.bar.configure(value=0)
        self._set(self.step_label, "")
        self._set(self.msg, text, "Bad.TLabel" if error else "TLabel")
        self.btn_make.focus_set()

    def _clear_result(self) -> None:
        for w in self.result_box.winfo_children():
            w.destroy()
        self.result = None

    def _show_result(self, r: Result) -> None:
        self.result = r
        self._finish_idle()
        self.bar.configure(value=1000)
        fine = "Fine timing used." if r.refined else "Fine timing not used (first stage only)."
        self._set(self.msg, f"Done. {r.summary()} {'' if r.fixed else fine}".rstrip(), "Good.TLabel")
        px = self.px
        box = self.result_box
        self._reg(ttk.Label(box, text=f"Saved: {shorten(r.out)}", wraplength=px(780), justify="left")).grid(
            row=0, column=0, sticky="w", pady=(px(2), 0))
        bf = ttk.Frame(box)
        bf.grid(row=1, column=0, sticky="w", pady=(px(2), 0))
        b1 = ttk.Button(bf, text="Open the file", command=lambda: self._safe(open_path, r.out))
        b2 = ttk.Button(bf, text="Show in folder", command=lambda: self._safe(show_in_folder, r.out))
        b1.pack(side="left")
        b2.pack(side="left", padx=(px(8), 0))
        for b in (b1, b2):
            b.bind("<Return>", lambda e: e.widget.invoke())
        self.btn_open, self.btn_folder, self.btn_fix = b1, b2, None
        if r.rows:
            self.btn_fix = ttk.Button(bf, text="Fix lines…", command=self.fix_lines)
            self.btn_fix.pack(side="left", padx=(px(8), 0))
            self.btn_fix.bind("<Return>", lambda e: e.widget.invoke())
        row = 2
        for n in r.notes:
            self._reg(ttk.Label(box, text=n, wraplength=px(780), justify="left",
                                style="Bad.TLabel" if r.mismatch and "match" in n else "Warn.TLabel")).grid(
                row=row, column=0, sticky="w", pady=(px(2), 0))
            row += 1

    def ask_fixes(self, r: Result) -> dict[int, float] | None:
        job = self.engine.last_job
        player = Player(job.song, job.ffmpeg) if job is not None and Player.available() else None
        dlg = FixDialog(self.root, r.rows, player, self.px)
        self.root.wait_window(dlg)
        gc.collect()
        return dlg.result

    def ask_edited(self, path: Path) -> bool | None:
        """The file was changed in another program: True = replace it, False = write another file, None = stop."""
        return messagebox.askyesnocancel(TITLE, (
            f"{path.name} was changed after Uika saved it (in Aegisub, perhaps).\n\nYes: replace it. Those changes are lost.\n"
            "No: keep it and save the new timing as another file.\nCancel: do nothing."), parent=self.root, icon="warning",
            default="no")

    def fix_lines(self) -> None:
        """Time single lines again from the rough start times the user gives."""
        r = self.result
        if self.mode != "idle" or r is None or not r.rows:
            return
        hints = self.ask_fixes(r)
        if not hints:
            return
        out = None
        if self.engine.edited_since():
            replace_it = self.ask_edited(r.out)
            if replace_it is None:
                return
            if not replace_it:
                out = next(p for n in range(2, 1000) if not (p := r.out.with_name(f"{r.out.stem} ({n}).ass")).exists())
        self.mode = "running"
        self._lock(True)
        self.last_stage, self.pct = "", 0
        self.t_start = time.monotonic()
        self.bar.configure(value=0)
        self._set(self.msg, "", "TLabel")
        self._log(f"Timing {len(hints)} line{'s' if len(hints) != 1 else ''} again")
        self.bg.start(self.engine.retime, hints, out, name="uika-fix")

    def _safe(self, fn, path: Path) -> None:
        try:
            fn(path)
        except OSError as e:
            messagebox.showerror(TITLE, f"Could not open it:\n{e}", parent=self.root)

    def _on_failed(self, err: UserError) -> None:
        log.error("job failed: %s\n%s", err, err.detail)
        was_job = self.mode in ("running", "preparing")
        if self.mode == "setup":
            self._on_setup_done(PV.SetupResult({"aligner": err}))
            return
        self._finish_idle(str(err), error=True)
        self._log(str(err), "error")
        if err.detail:
            self._log(err.detail.strip(), "error")  # the whole traceback, not a cut-off
        if err.kind == "gpu" and was_job:
            self.engine.drop_models()
            if messagebox.askyesno(TITLE, f"{err}\n\nTry again now with the processor (CPU)?", parent=self.root):
                self.root.after(50, lambda: self.start("cpu"))
        elif err.detail:
            self._show_details(True)  # open for this error only: the saved choice is the checkbox's own

    # ---- queue ----

    def _poll(self) -> None:
        try:
            for m in self.bg.drain():
                self._handle(m)
            if self.mode == "running":
                secs = int(time.monotonic() - self.t_start)
                if self.last_stage:
                    self._set(self.step_label, f"{self.last_stage}  ({secs // 60}:{secs % 60:02d})  {self.pct}%")
        finally:
            self.root.after(100, self._poll)

    def _handle(self, m: Msg) -> None:
        k = m.kind
        if k == "progress" and self.mode == "setup":
            self._on_setup_progress(m)
        elif k == "stage":
            self.last_stage = f"Step {m['index']} of {m['total']}: {m['text']}"
            self._set_bar(m.get("value", (m["index"] - 1) / m["total"]))
        elif k == "bar":
            self._set_bar(m["value"])
        elif k == "log":
            if m.get("src") != "logger":  # records of the uika loggers already reach the log file
                log.info(m["text"])
            self.log_panel.add(m.get("t") or time.time(), m.get("level", "info"), m["text"])
        elif k == "done":
            res = m["result"]
            if isinstance(res, PV.SetupResult):
                self._on_setup_done(res)
            elif isinstance(res, LY.PreparedLyrics):
                self._on_prepared(res)
            elif isinstance(res, Result):
                self._clear_result()
                self._show_result(res)
        elif k == "failed":
            self._on_failed(m["error"])
        elif k == "cancelled":
            if self.mode == "setup":
                self.refresh_status()
                self._setup_item_view()
                self.setup_error.configure(text="Download stopped. What was downloaded so far is kept.")
                self._setup_stopped()
            else:
                self._finish_idle("Cancelled. Nothing was saved.")

    def _set_bar(self, value: float) -> None:
        """The bar follows the real work (never backwards within a run)."""
        v = int(1000 * min(1.0, max(0.0, value)))
        if v >= float(self.bar["value"]) or self.mode != "running":
            self.bar.configure(value=v)
            self.pct = v // 10

    def on_close(self) -> None:
        self._remember()
        if self.bg.running and self.mode in ("running", "preparing"):
            if not messagebox.askyesno(TITLE, "A song is still being timed. Quit anyway?", parent=self.root, default="no"):
                return
        self.bg.cancel.set()
        self.root.destroy()


def _setup_logging() -> None:
    try:
        p = store.log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=str(p), level=logging.INFO, encoding="utf-8",
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    except OSError:
        pass


def run_gui() -> int:
    store.adopt_old_home(store.app_home())  # before anything creates the folder's contents
    _setup_logging()
    os.environ.setdefault("TQDM_DISABLE", "1")  # no progress bars in the log file (there is no console)
    enable_hidpi()
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"Cannot open a window: {e}", file=sys.stderr)
        return 1

    def report(exc, val, tb):
        import traceback

        text = "".join(traceback.format_exception(exc, val, tb))
        log.error("unhandled error in the window:\n%s", text)
        messagebox.showerror(TITLE, f"Something went wrong:\n\n{val}\n\nDetails are in\n{store.log_path()}", parent=root)

    root.report_callback_exception = report
    try:
        app = UikaApp(root)
    except ManifestError as e:
        messagebox.showerror(TITLE, f"The app's download list is damaged:\n\n{e}")
        return 1
    except Exception as e:
        log.exception("start-up failed")
        messagebox.showerror(TITLE, f"Uika could not start:\n\n{type(e).__name__}: {e}\n\nDetails are in\n{store.log_path()}")
        return 1
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return 0
