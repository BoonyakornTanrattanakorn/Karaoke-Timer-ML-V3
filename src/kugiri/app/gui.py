"""The window (tkinter / ttk). Thin on purpose: every decision lives in the modules next to it.

Threads: the work runs in :class:`~kugiri.app.worker.Background`; the window polls its queue every 100 ms.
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
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from kugiri.app import lyrics as LY
from kugiri.app import provision as PV
from kugiri.app import refiner as RF
from kugiri.app import store
from kugiri.app.download import human_bytes
from kugiri.app.errors import UserError
from kugiri.app.manifest import Manifest, ManifestError, load_manifest
from kugiri.app.worker import CHECK_MEANING, Background, Engine, Job, Msg, Result

log = logging.getLogger("kugiri.app")

TITLE = "Kugiri"
DEVICE_LABELS = {"auto": "Automatic (graphics card if there is one)", "gpu": "Graphics card (GPU)",
                 "cpu": "Processor (CPU), slower but always works"}
MEDIA_TYPES = [("Audio and video", "*.mp3 *.flac *.wav *.m4a *.aac *.ogg *.opus *.wma *.mp4 *.mkv *.webm *.avi *.mov"),
               ("All files", "*.*")]
GOOD, WARN, BAD, MUTED = "#1a7f37", "#9a6700", "#cf222e", "#6e7781"


_fonts: dict[tuple[int, bool], tkfont.Font] = {}


def F(size: int = 10, bold: bool = False) -> tkfont.Font:
    """The default family at ``size`` points (named Tk fonts cannot be given a size in a tuple)."""
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = tkfont.Font(family=tkfont.nametofont("TkDefaultFont").actual("family"), size=size,
                                  weight="bold" if bold else "normal")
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
    if sys.platform == "win32":
        subprocess.Popen(["explorer", f"/select,{path}"])
    else:
        open_path(path.parent)


# --------------------------------------------------------------------------------------
# Lyrics preview
# --------------------------------------------------------------------------------------


class LyricsPreview(tk.Toplevel):
    """Modal list: what was pasted on the left, what will be timed on the right (editable). ``self.result`` is the
    list of lines after OK, or None after Cancel."""

    def __init__(self, parent: tk.Misc, prepared: LY.PreparedLyrics, px=lambda n: n):
        super().__init__(parent)
        self.title("Check the lyrics")
        self.transient(parent)
        self.result: list[str] | None = None
        self._entries: list[tk.StringVar] = []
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
            "The computer guesses how kanji are read, and songs often read them differently. Please read the right-hand "
            "column and fix any line that is wrong (type it in romaji, the way it is sung). Words in CAPITAL LETTERS "
            "are treated as English. A line you empty is skipped.")).pack(anchor="w")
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
        for w in (canvas, inner, self):
            w.bind("<MouseWheel>", self._wheel, add="+")
        foot = ttk.Frame(self, padding=(px(14), px(4), px(14), px(12)))
        foot.pack(fill="x")
        self.ok_btn = ttk.Button(foot, text="Looks good, make karaoke", command=self.accept, default="active")
        self.ok_btn.pack(side="right")
        self.cancel_btn = ttk.Button(foot, text="Cancel", command=self.cancel)
        self.cancel_btn.pack(side="right", padx=(0, px(8)))
        self.bind("<Escape>", lambda e: self.cancel())
        self.bind("<Control-Return>", lambda e: self.accept())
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
        var = tk.StringVar(value=ln.text)
        self._entries.append(var)
        right = ttk.Frame(inner)
        right.grid(row=i, column=1, sticky="nsew", pady=px(2))
        right.columnconfigure(0, weight=1)
        e = tk.Entry(right, textvariable=var, background=colour, relief="solid", borderwidth=1,
                     font=F(10))
        e.grid(row=0, column=0, sticky="ew", ipady=px(2))
        if ln.warn:
            ttk.Label(right, text=ln.warn, wraplength=px(450), foreground=BAD, font=F(8)).grid(
                row=1, column=0, sticky="w")

    def lines(self) -> list[str]:
        return [v.get().strip() for v in self._entries if v.get().strip()]

    def accept(self) -> None:
        self.result = self.lines()
        self._close()

    def cancel(self) -> None:
        self.result = None
        self._close()

    def _close(self) -> None:
        self._entries.clear()  # tkinter variables must be freed on this (the main) thread, not by a later garbage collection
        self.destroy()


# --------------------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------------------


class KugiriApp:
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
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        root.title(TITLE)
        root.minsize(min(self.px(680), root.winfo_screenwidth() - 40), min(self.px(560), root.winfo_screenheight() - 100))
        root.geometry(f"{min(self.px(860), root.winfo_screenwidth() - 40)}x{min(self.px(760), root.winfo_screenheight() - 100)}")
        self._style()
        self._wrapped: list[tuple[ttk.Label, int]] = []
        self.setup_page = ttk.Frame(root, padding=self.px(18))
        self.main_page = ttk.Frame(root, padding=self.px(16))
        self.main_page.bind("<Configure>", lambda e: self._rewrap(e.width))
        self.setup_page.bind("<Configure>", lambda e: self._rewrap(e.width))
        self._build_setup_page()
        self._build_main_page()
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
        _fonts.clear()
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
            f = tkfont.nametofont(name)
            f.configure(size=10)
        tkfont.nametofont("TkFixedFont").configure(size=10)
        st.configure("Big.TButton", padding=(self.px(18), self.px(8)), font=F(11, True))
        st.configure("TButton", padding=(self.px(10), self.px(4)))
        st.configure("Title.TLabel", font=F(16, True))
        st.configure("Good.TLabel", foreground=GOOD)
        st.configure("Warn.TLabel", foreground=WARN)
        st.configure("Bad.TLabel", foreground=BAD)
        st.configure("Muted.TLabel", foreground=MUTED)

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
        ttk.Label(f, text="Setting up Kugiri", style="Title.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
        self.setup_intro = self._reg(ttk.Label(f, wraplength=self.px(760), justify="left"))
        self.setup_intro.grid(row=1, column=0, columnspan=3, sticky="w", pady=(self.px(6), self.px(14)))
        self.setup_rows: dict[str, dict[str, ttk.Widget]] = {}
        for i, key in enumerate(("ffmpeg", "aligner", "refiner")):
            r = 2 + i * 2
            name = ttk.Label(f, text=PV.LABELS[key], font=F(10, True))
            name.grid(row=r, column=0, sticky="w", pady=(self.px(6), 0))
            state = ttk.Label(f, text="", style="Muted.TLabel")
            state.grid(row=r, column=1, columnspan=2, sticky="e", pady=(self.px(6), 0))
            bar = ttk.Progressbar(f, maximum=1000, length=self.px(300))
            bar.grid(row=r + 1, column=0, columnspan=3, sticky="ew", pady=(self.px(2), 0))
            self.setup_rows[key] = {"name": name, "state": state, "bar": bar}
        self.setup_error = self._reg(ttk.Label(f, text="", style="Bad.TLabel", wraplength=self.px(760), justify="left"))
        self.setup_error.grid(row=10, column=0, columnspan=3, sticky="w", pady=(self.px(14), 0))
        btns = ttk.Frame(f)
        btns.grid(row=11, column=0, columnspan=3, sticky="e", pady=(self.px(14), 0))
        self.btn_setup_cancel = ttk.Button(btns, text="Cancel", command=self.cancel)
        self.btn_setup_retry = ttk.Button(btns, text="Try again (continue download)", command=lambda: self.begin(False))
        self.btn_setup_clean = ttk.Button(btns, text="Start again from scratch", command=lambda: self.begin(True))
        self.btn_setup_skip = ttk.Button(btns, text="Continue without the fine-timing model", command=self._skip_refiner)
        self.btn_setup_quit = ttk.Button(btns, text="Quit", command=self.on_close)
        for b in (self.btn_setup_cancel, self.btn_setup_retry, self.btn_setup_clean, self.btn_setup_skip, self.btn_setup_quit):
            b.bind("<Return>", lambda e: e.widget.invoke())
        f.rowconfigure(12, weight=1)

    def _setup_buttons(self, *shown: ttk.Button) -> None:
        for b in (self.btn_setup_cancel, self.btn_setup_retry, self.btn_setup_clean, self.btn_setup_skip, self.btn_setup_quit):
            b.pack_forget()
        for b in shown:
            b.pack(side="left", padx=(self.px(8), 0))
        if shown:
            shown[0].focus_set()

    def _setup_item_view(self) -> None:
        assert self.status
        for key, row in self.setup_rows.items():
            it = self.status.items[key]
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
        self.status = PV.check_setup(self.home, self.manifest, explicit)
        return self.status

    def begin(self, clean: bool = False) -> None:
        """Look at what is there; open the main page, or download what is missing."""
        if clean:
            PV.clean_partial(self.home, self.manifest)
        st = self.refresh_status()
        if not st.missing:
            self._after_setup()
            return
        self.mode = "setup"
        self._show(self.setup_page)
        self.setup_error.configure(text="")
        n = st.download_bytes
        self.setup_intro.configure(text=(
            f"Kugiri needs to download a few things, once: about {human_bytes(n)} in all. After that it works without "
            "an internet connection. If the download stops, run Kugiri again and it continues where it stopped."))
        self._setup_item_view()
        self._setup_buttons(self.btn_setup_cancel)
        explicit = RF.explicit_setting(self.settings.refiner_path)

        def job(post, cancel):
            def prog(key: str, done: int, total: int) -> None:
                post(Msg("progress", {"key": key, "done": done, "total": total}))
            return PV.run_setup(self.home, self.manifest, explicit_refiner=explicit, progress=prog, cancel=cancel)

        self.bg.start(job, name="kugiri-setup")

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
        if res.ok and st.ready:  # only the optional fine-timing model failed
            self._setup_buttons(self.btn_setup_retry, self.btn_setup_clean, self.btn_setup_skip)
        else:
            self._setup_buttons(self.btn_setup_retry, self.btn_setup_clean, self.btn_setup_quit)
        self.mode = "setup"

    def _skip_refiner(self) -> None:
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
        ttk.Label(f, text="Kugiri", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        self.banner = self._reg(ttk.Label(f, text="", style="Muted.TLabel", wraplength=px(560), justify="right"), 190)
        self.banner.grid(row=0, column=1, columnspan=2, sticky="e")
        self._reg(ttk.Label(f, text="Pick a song and its lyrics. Kugiri times every syllable and saves a file you can open in Aegisub.",
                            wraplength=px(780))).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, px(10)))
        self.song_var, self.out_var = tk.StringVar(), tk.StringVar()
        ttk.Label(f, text="1. Song", font=F(10, True)).grid(row=2, column=0, sticky="w")
        self.song_entry = ttk.Entry(f, textvariable=self.song_var)
        self.song_entry.grid(row=2, column=1, sticky="ew", padx=px(8), pady=px(3))
        self.btn_song = ttk.Button(f, text="Choose song…", underline=7, command=self.choose_song)
        self.btn_song.grid(row=2, column=2, sticky="ew")
        ttk.Label(f, text="Any audio or video file.", style="Muted.TLabel").grid(row=3, column=1, sticky="w", padx=px(8))
        ttk.Label(f, text="2. Lyrics", font=F(10, True)).grid(row=4, column=0, sticky="nw", pady=(px(10), 0))
        box = ttk.Frame(f)
        box.grid(row=4, column=1, rowspan=2, sticky="nsew", padx=px(8), pady=(px(10), px(3)))
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.lyrics = tk.Text(box, height=10, wrap="word", undo=True, font=F(10), relief="solid", borderwidth=1)
        sb = ttk.Scrollbar(box, orient="vertical", command=self.lyrics.yview)
        self.lyrics.configure(yscrollcommand=sb.set)
        self.lyrics.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.lyrics.bind("<Tab>", lambda e: (e.widget.tk_focusNext().focus(), "break")[1])
        self.lyrics.bind("<Shift-Tab>", lambda e: (e.widget.tk_focusPrev().focus(), "break")[1])
        self.btn_open_lyrics = ttk.Button(f, text="Open .txt file…", underline=0, command=self.open_lyrics_file)
        self.btn_open_lyrics.grid(row=4, column=2, sticky="new", pady=(px(10), 0))
        self.btn_clear = ttk.Button(f, text="Clear", command=lambda: self.lyrics.delete("1.0", "end"))
        self.btn_clear.grid(row=5, column=2, sticky="new", pady=(px(4), 0))
        self._reg(ttk.Label(f, text=("Paste one sung line per text line: romaji, kana or ordinary Japanese with kanji. Kanji are "
                                     "turned into romaji and shown to you first, so you can fix wrong readings."),
                            style="Muted.TLabel", wraplength=px(700)), 130).grid(row=6, column=1, columnspan=2, sticky="w", padx=px(8))
        ttk.Label(f, text="3. Save as", font=F(10, True)).grid(row=7, column=0, sticky="w", pady=(px(10), 0))
        self.out_entry = ttk.Entry(f, textvariable=self.out_var)
        self.out_entry.grid(row=7, column=1, sticky="ew", padx=px(8), pady=(px(10), px(3)))
        self.btn_out = ttk.Button(f, text="Change…", command=self.choose_output)
        self.btn_out.grid(row=7, column=2, sticky="ew", pady=(px(10), 0))
        # settings
        sf = ttk.LabelFrame(f, text="Settings", padding=px(8))
        sf.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(px(12), 0))
        sf.columnconfigure(3, weight=1)
        ttk.Label(sf, text="Run on:").grid(row=0, column=0, sticky="w")
        self.device_var = tk.StringVar(value=DEVICE_LABELS[self.settings.device])
        self.device_box = ttk.Combobox(sf, state="readonly", textvariable=self.device_var, values=list(DEVICE_LABELS.values()),
                                       width=40)
        self.device_box.grid(row=0, column=1, columnspan=2, sticky="w", padx=px(8))
        self.device_box.bind("<<ComboboxSelected>>", self._save_settings)
        ttk.Label(sf, text="Fine-timing model file:").grid(row=1, column=0, sticky="w", pady=(px(6), 0))
        self.refiner_var = tk.StringVar(value=self.settings.refiner_path)
        self.refiner_entry = ttk.Entry(sf, textvariable=self.refiner_var)
        self.refiner_entry.grid(row=1, column=1, columnspan=3, sticky="ew", padx=px(8), pady=(px(6), 0))
        self.refiner_entry.bind("<FocusOut>", self._save_settings)
        rb = ttk.Frame(sf)
        rb.grid(row=1, column=4, pady=(px(6), 0))
        ttk.Button(rb, text="Choose…", command=self.choose_refiner).pack(side="left")
        ttk.Button(rb, text="Automatic", command=self.reset_refiner).pack(side="left", padx=(px(4), 0))
        ttk.Label(sf, text="Leave this on Automatic unless you were given a model file.", style="Muted.TLabel").grid(
            row=2, column=1, columnspan=4, sticky="w", padx=px(8))
        # go
        go = ttk.Frame(f)
        go.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(px(14), 0))
        go.columnconfigure(2, weight=1)
        self.btn_make = ttk.Button(go, text="Make karaoke", style="Big.TButton", underline=0, command=self.start, default="active")
        self.btn_make.grid(row=0, column=0)
        self.btn_cancel = ttk.Button(go, text="Cancel", command=self.cancel)
        self.btn_cancel.grid(row=0, column=1, padx=(px(8), 0))
        self.btn_cancel.state(["disabled"])
        self.step_label = ttk.Label(go, text="", font=F(10, True))
        self.step_label.grid(row=0, column=2, sticky="w", padx=px(14))
        self.bar = ttk.Progressbar(f, maximum=1000)
        self.bar.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(px(8), 0))
        self.msg = self._reg(ttk.Label(f, text="", wraplength=px(780), justify="left"))
        self.msg.grid(row=11, column=0, columnspan=3, sticky="w", pady=(px(6), 0))
        self.result_box = ttk.Frame(f)
        self.result_box.grid(row=12, column=0, columnspan=3, sticky="ew")
        self.result_box.columnconfigure(0, weight=1)
        self.detail = tk.Text(f, height=4, wrap="word", state="disabled", relief="flat", background=self._detail_bg(),
                              font=F(9))
        f.rowconfigure(4, weight=1)
        f.rowconfigure(5, weight=0)
        for w in (self.btn_song, self.btn_open_lyrics, self.btn_out, self.btn_make, self.btn_cancel, self.btn_clear):
            w.bind("<Return>", lambda e: e.widget.invoke())
        self.root.bind("<Alt-s>", lambda e: self.btn_song.invoke())
        self.root.bind("<Alt-o>", lambda e: self.btn_open_lyrics.invoke())
        self.root.bind("<Alt-m>", lambda e: self.btn_make.invoke())
        self.root.bind("<Control-Return>", lambda e: self.btn_make.invoke())

    def _detail_bg(self) -> str:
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

    def _save_settings(self, _e=None) -> None:
        self.settings = store.Settings(self._device_key(), self.refiner_var.get().strip(), self.settings.last_dir)
        store.save_settings(self.settings, self.home)
        self.refresh_status()
        self._refresh_banner()

    def choose_refiner(self) -> None:
        p = filedialog.askopenfilename(parent=self.root, title="Fine-timing model file",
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

    def set_lyrics(self, text: str) -> None:
        self.lyrics.delete("1.0", "end")
        self.lyrics.insert("1.0", text)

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

    # ---- running ----

    def _lock(self, busy: bool) -> None:
        state = ["disabled"] if busy else ["!disabled"]
        for w in (self.btn_song, self.btn_open_lyrics, self.btn_out, self.btn_make, self.btn_clear, self.song_entry,
                  self.out_entry, self.device_box, self.refiner_entry):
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
        self.bar.configure(value=0)
        self._set(self.msg, "", "TLabel")
        self.t_start = time.monotonic()
        self._job_args = (song, out)
        if device_override and self._last_lines:  # "try again on the CPU": the lyrics were already checked
            self._launch(self._last_lines)
            return
        self._set(self.step_label, "Reading the lyrics…")
        self.root.configure(cursor="watch")
        rom = self.romanizer
        self.bg.start(lambda post, cancel: LY.prepare_lyrics(text, rom), name="kugiri-lyrics")

    def _on_prepared(self, prepared: LY.PreparedLyrics) -> None:
        self.root.configure(cursor="")
        lines = prepared.sung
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
            self._finish_idle("Setup is not finished. Restart Kugiri to download the missing files.", error=True)
            return
        device = self._retry_device or self.settings.device
        job = Job(song, lines, out, ff, al, device, st.refiner.path, st.refiner.note)
        self.mode = "running"
        self.t_start = time.monotonic()
        self.bar.configure(value=0)
        self.bg.start(self.engine.run, job, name="kugiri-job")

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
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.configure(state="disabled")
        self.detail.grid_remove()
        self.result = None

    def _show_result(self, r: Result) -> None:
        self.result = r
        self._finish_idle()
        self.bar.configure(value=1000)
        self._set(self.msg, "Done. " + r.summary(), "Good.TLabel")
        px = self.px
        box = self.result_box
        self._reg(ttk.Label(box, text=f"Saved: {r.out}", wraplength=px(780))).grid(row=0, column=0, sticky="w", pady=(px(4), 0))
        row = 1
        if r.check:
            self._reg(ttk.Label(box, text=CHECK_MEANING, wraplength=px(780), justify="left")).grid(
                row=row, column=0, sticky="w", pady=(px(4), 0))
            row += 1
        ttk.Label(box, text="Fine timing: " + ("used." if r.refined else "not used (first stage only)."),
                  style="Muted.TLabel").grid(row=row, column=0, sticky="w", pady=(px(4), 0))
        row += 1
        for n in r.notes:
            self._reg(ttk.Label(box, text=n, wraplength=px(780), justify="left",
                                style="Bad.TLabel" if r.mismatch and "match" in n else "Warn.TLabel")).grid(
                row=row, column=0, sticky="w", pady=(px(2), 0))
            row += 1
        bf = ttk.Frame(box)
        bf.grid(row=row, column=0, sticky="w", pady=(px(8), 0))
        b1 = ttk.Button(bf, text="Open the file", command=lambda: self._safe(open_path, r.out))
        b2 = ttk.Button(bf, text="Show in folder", command=lambda: self._safe(show_in_folder, r.out))
        b1.pack(side="left")
        b2.pack(side="left", padx=(px(8), 0))
        for b in (b1, b2):
            b.bind("<Return>", lambda e: e.widget.invoke())
        self.btn_open, self.btn_folder = b1, b2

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
        if err.kind == "gpu" and was_job:
            self.engine.drop_models()
            if messagebox.askyesno(TITLE, f"{err}\n\nTry again now with the processor (CPU)?", parent=self.root):
                self.root.after(50, lambda: self.start("cpu"))
        elif err.detail:
            self._append_detail(err.detail)

    def _append_detail(self, text: str) -> None:
        self.detail.configure(state="normal")
        self.detail.insert("end", text.strip()[-1200:] + "\n")
        self.detail.configure(state="disabled")
        self.detail.grid(row=13, column=0, columnspan=3, sticky="ew", pady=(self.px(6), 0))

    # ---- queue ----

    def _poll(self) -> None:
        try:
            for m in self.bg.drain():
                self._handle(m)
            if self.mode == "running":
                secs = int(time.monotonic() - self.t_start)
                if self.last_stage:
                    self._set(self.step_label, f"{self.last_stage}  ({secs // 60}:{secs % 60:02d})")
        finally:
            self.root.after(100, self._poll)

    def _handle(self, m: Msg) -> None:
        k = m.kind
        if k == "progress" and self.mode == "setup":
            self._on_setup_progress(m)
        elif k == "stage":
            self.last_stage = f"Step {m['index']} of {m['total']}: {m['text']}"
            self.bar.configure(value=int(1000 * (m["index"] - 1) / m["total"]))
        elif k == "log":
            log.info(m["text"])
        elif k == "done":
            res = m["result"]
            if isinstance(res, PV.SetupResult):
                self._on_setup_done(res)
            elif isinstance(res, LY.PreparedLyrics):
                self._on_prepared(res)
            elif isinstance(res, Result):
                self._show_result(res)
        elif k == "failed":
            self._on_failed(m["error"])
        elif k == "cancelled":
            if self.mode == "setup":
                self.refresh_status()
                self._setup_item_view()
                self.setup_error.configure(text="Download stopped. What was downloaded so far is kept.")
                self._setup_buttons(self.btn_setup_retry, self.btn_setup_clean, self.btn_setup_quit)
            else:
                self._finish_idle("Cancelled. Nothing was saved.")

    def on_close(self) -> None:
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
        app = KugiriApp(root)
    except ManifestError as e:
        messagebox.showerror(TITLE, f"The app's download list is damaged:\n\n{e}")
        return 1
    except Exception as e:
        log.exception("start-up failed")
        messagebox.showerror(TITLE, f"Kugiri could not start:\n\n{type(e).__name__}: {e}\n\nDetails are in\n{store.log_path()}")
        return 1
    root.lift()
    root.attributes("-topmost", True)
    root.after(300, lambda: root.attributes("-topmost", False))
    root.mainloop()
    return 0
