"""The "Fix lines" window: pick lines that are timed wrong and say about when each one starts.

The rough time can be typed, or the song can be played and Space pressed when the line starts. Half a second off is
good enough (see :mod:`kugiri.output.retime`). This window only collects the times; ``KugiriApp`` starts the work.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from kugiri.output.retime import LineRow, format_time, parse_time

LEAD_MS = 4000  # play from this long before the time in the box
PLAY_S = 60
WHAT = ("Pick a line that is timed wrong and say about when it starts; half a second off is fine. Kugiri then times only "
        "these lines again. Leave lines that are right alone: they can only get worse.")


class Player:
    """Plays a piece of the song with the system's own sound player: Windows' API, or a small command-line player that
    macOS and most Linux desktops have. No player found = no Play button."""

    def __init__(self, song: Path, ffmpeg: Path):
        self.song, self.ffmpeg = song, ffmpeg
        self._dir: tempfile.TemporaryDirectory | None = None
        self._n = 0
        self._from = 0.0
        self._t0: float | None = None
        self._proc: subprocess.Popen | None = None  # the running player (not on Windows)

    @staticmethod
    def command() -> list[str] | None:
        """The command-line player that takes a WAV file as its last argument (Linux and macOS)."""
        names = (["afplay"],) if sys.platform == "darwin" else (["pw-play"], ["paplay"], ["aplay", "-q"])
        return next((c for c in names if shutil.which(c[0])), None)

    @classmethod
    def available(cls) -> bool:
        return sys.platform == "win32" or cls.command() is not None

    def play(self, start_ms: float) -> None:
        """Raises RuntimeError / OSError if the piece cannot be read or played."""
        self.stop()
        if self._dir is None:
            self._dir = tempfile.TemporaryDirectory(prefix="kugiri_play_", ignore_cleanup_errors=True)
        self._n += 1
        wav = Path(self._dir.name) / f"{self._n}.wav"
        start = max(0.0, start_ms)
        r = subprocess.run([str(self.ffmpeg), "-nostdin", "-v", "error", "-y", "-ss", f"{start / 1000:.3f}", "-t", str(PLAY_S),
                            "-i", str(self.song), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(wav)],
                           capture_output=True, text=True, errors="replace",
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0 or not wav.is_file() or wav.stat().st_size < 1000:
            raise RuntimeError(r.stderr.strip()[:200] or "there is no sound at that time")
        if sys.platform == "win32":
            import winsound

            winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            cmd = self.command()
            if cmd is None:
                raise RuntimeError("no sound player was found")
            self._proc = subprocess.Popen([*cmd, str(wav)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL)
        self._from, self._t0 = start, time.monotonic()

    def position(self) -> float | None:
        """Where the song is now (ms), None if nothing plays."""
        if self._t0 is None:
            return None
        gone = time.monotonic() - self._t0
        if gone > PLAY_S:
            self._t0 = None
            return None
        return self._from + gone * 1000.0

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait()
            self._proc = None
        elif self._t0 is not None and sys.platform == "win32":
            import winsound

            winsound.PlaySound(None, winsound.SND_PURGE)
        self._t0 = None

    def close(self) -> None:
        self.stop()
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None


class FixDialog(tk.Toplevel):
    """``self.result`` after OK: ``{LineRow.line: about when it starts (ms)}``; None after Cancel."""

    def __init__(self, parent: tk.Misc, rows: list[LineRow], player: Player | None = None, px=lambda n: n):
        super().__init__(parent)
        self.title("Fix lines")
        self.transient(parent)
        self.result: dict[int, float] | None = None
        self.hints: dict[int, float] = {}
        self.rows = {r.line: r for r in rows}
        self.player = player
        self._sel: int | None = None
        self._after: str | None = None
        self._shown = ""  # what the time box was filled with: only a changed time is a hint
        self.minsize(px(600), px(400))
        self.geometry(f"{px(780)}x{px(560)}")
        body = ttk.Frame(self, padding=(px(14), px(12), px(14), px(10)))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        ttk.Label(body, text=WHAT, wraplength=px(740), justify="left").grid(row=0, column=0, sticky="w")
        box = ttk.Frame(body)
        box.grid(row=1, column=0, sticky="nsew", pady=(px(8), 0))
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        ttk.Style(self).configure("Fix.Treeview", rowheight=px(22))
        self.tree = ttk.Treeview(box, columns=("now", "hint", "text"), show="headings", selectmode="browse",
                                 style="Fix.Treeview")
        for col, head, width, grow in (("now", "Starts at", 80, False), ("hint", "You say", 80, False),
                                       ("text", "Line", 510, True)):
            self.tree.heading(col, text=head, anchor="w")
            self.tree.column(col, width=px(width), stretch=grow, anchor="w")
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        row = ttk.Frame(body)
        row.grid(row=2, column=0, sticky="w", pady=(px(8), 0))
        ttk.Label(row, text="This line starts at about").pack(side="left")
        self.time_var = tk.StringVar(self)
        self.entry = ttk.Entry(row, textvariable=self.time_var, width=10)
        self.entry.pack(side="left", padx=px(6))
        self.btn_set = ttk.Button(row, text="Set", command=self.commit)
        self.btn_set.pack(side="left")
        self.btn_clear = ttk.Button(row, text="Clear", command=self.clear)
        self.btn_clear.pack(side="left", padx=(px(4), px(16)))
        self.btn_play = ttk.Button(row, text="Play", command=self.toggle_play)
        self.btn_now = ttk.Button(row, text="It starts now (Space)", command=self.tap)
        if player is not None:
            self.btn_play.pack(side="left")
            self.btn_now.pack(side="left", padx=(px(4), 0))
            self.bind("<space>", self._space)
        self.msg = ttk.Label(body, wraplength=px(740), justify="left", style="Muted.TLabel")
        self.msg.grid(row=3, column=0, sticky="w", pady=(px(4), 0))
        foot = ttk.Frame(body)
        foot.grid(row=4, column=0, sticky="e", pady=(px(8), 0))
        self.btn_ok = ttk.Button(foot, text="Time these lines again", command=self.ok)
        self.btn_ok.pack(side="left")
        ttk.Button(foot, text="Cancel", command=self.destroy).pack(side="left", padx=(px(8), 0))
        self.entry.bind("<Return>", lambda e: self.commit())
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Destroy>", self._closed)
        self._fill()
        self._say()
        self.wait_visibility()
        self.grab_set()
        self.tree.focus_set()

    # ---- list ----

    def _values(self, r: LineRow) -> tuple[str, ...]:
        h = self.hints.get(r.line)
        return format_time(r.start_ms), "" if h is None else format_time(h), r.text

    def _fill(self) -> None:
        for r in self.rows.values():
            self.tree.insert("", "end", iid=str(r.line), values=self._values(r))
        if self.rows:
            self.select(next(iter(self.rows)))

    def select(self, line: int) -> None:
        self.tree.selection_set(str(line))
        self.tree.focus(str(line))
        self.tree.see(str(line))

    def _selected(self, _e=None) -> None:
        sel = self.tree.selection()
        line = int(sel[0]) if sel else None
        if line == self._sel:
            return
        if self._sel is not None and self.time_var.get() != self._shown:
            self.commit()  # typed but not set yet
        self._sel = line
        self._show_time()

    def _show_time(self) -> None:
        if self._sel is not None:
            self._shown = format_time(self.hints.get(self._sel, self.rows[self._sel].start_ms))
            self.time_var.set(self._shown)

    def _say(self, text: str = "", bad: bool = False) -> None:
        if not text:
            text = ("Press Play and then Space when the line starts, or type a time such as 1:23.4."
                    if self.player is not None else "Type a time such as 1:23.4.")
        self.msg.configure(text=text, style="Bad.TLabel" if bad else "Muted.TLabel")
        n = len(self.hints)
        self.btn_ok.configure(text=f"Time {n} line{'s' if n != 1 else ''} again" if n else "Time these lines again")
        self.btn_ok.state(["!disabled"] if n else ["disabled"])

    # ---- times ----

    def commit(self) -> bool:
        """Take the time in the box for the selected line."""
        if self._sel is None:
            return False
        ms = parse_time(self.time_var.get())
        if ms is None:
            self._say(f"\"{self.time_var.get()}\" is not a time. Type minutes and seconds, such as 1:23.4.", bad=True)
            return False
        self._set(ms)
        return True

    def _set(self, ms: float) -> None:
        assert self._sel is not None
        self.hints[self._sel] = ms
        self.tree.item(str(self._sel), values=self._values(self.rows[self._sel]))
        self._show_time()
        self._say()

    def clear(self) -> None:
        if self._sel is not None and self.hints.pop(self._sel, None) is not None:
            self.tree.item(str(self._sel), values=self._values(self.rows[self._sel]))
        self._show_time()
        self._say()

    # ---- listening ----

    def toggle_play(self) -> None:
        if self.player is None:
            return
        if self.player.position() is not None:
            self._stop()
            return
        ms = parse_time(self.time_var.get())
        if ms is None:
            self.commit()  # says what is wrong
            return
        try:
            self.player.play(ms - LEAD_MS)
        except (OSError, RuntimeError) as e:
            self._say(f"This part of the song could not be played: {e}", bad=True)
            return
        self.btn_play.configure(text="Stop")
        self.tree.focus_set()  # on a button Space would press the button
        self._tick()

    def _tick(self) -> None:
        pos = self.player.position() if self.player is not None else None
        if pos is None:
            self._stop()
            return
        self.msg.configure(text=f"Playing {format_time(pos)}. Press Space when the line starts.", style="TLabel")
        self._after = self.after(100, self._tick)

    def _stop(self) -> None:
        if self.player is not None:
            self.player.stop()
        if self._after:
            self.after_cancel(self._after)
            self._after = None
        self.btn_play.configure(text="Play")
        self._say()

    def tap(self) -> None:
        pos = self.player.position() if self.player is not None else None
        if pos is None:
            self._say("Press Play first, then press Space when the line starts.", bad=True)
            return
        self._stop()
        if self._sel is not None:
            self._set(pos)

    def _space(self, e) -> str | None:
        if self.player is not None and self.player.position() is not None:
            self.tap()
            return "break"
        return None

    # ---- end ----

    def ok(self) -> None:
        if self.time_var.get() != self._shown and not self.commit():
            return
        if self.hints:
            self.result = dict(self.hints)
            self.destroy()

    def _closed(self, e) -> None:
        if e.widget is self and self._after:
            self.after_cancel(self._after)
            self._after = None
        if e.widget is self and self.player is not None:
            self.player.close()
            self.player = None
