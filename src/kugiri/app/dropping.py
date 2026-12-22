"""What to do with files dropped on the window: pure decisions, no tkinter (the window only carries them out).

:func:`plan_drop` gets the dropped paths (already split into a list) and where they landed: ``target`` is the box
under the mouse (``"song"``, ``"lyrics"``, ``"model"``, ``"output"``) or ``None`` for anywhere else in the window.
It returns a :class:`DropPlan`: what to set, and a plain-language ``message`` for everything that was not used.

* Anywhere in the window the file type decides: audio / video -> song, ``.txt`` / ``.lrc`` -> lyrics, ``.pt`` ->
  fine-timing model. A song and a lyrics file dropped together set both. Two files of the same kind, or files
  that need to go somewhere else, are not guessed at: nothing of that kind is used, and the message says why.
* On a box the file must be of that box's type, otherwise the message says what the box wants and where the
  file belongs. The "Save as" box also takes a folder (the file is named like the current one) or an ``.ass`` file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MEDIA_EXTS = frozenset(
    ".mp3 .flac .wav .m4a .aac .ogg .oga .opus .wma .aif .aiff .ape .wv .mka .ac3 .mp2 .m4b "
    ".mp4 .m4v .mkv .webm .avi .mov .wmv .flv .mpg .mpeg .ts .3gp".split())
LYRICS_EXTS = frozenset((".txt", ".lrc", ".text"))
MODEL_EXTS = frozenset((".pt",))
SCRIPT_EXTS = frozenset((".ass",))

TARGETS = ("song", "lyrics", "model", "output")
WANTS = {"song": "an audio or video file", "lyrics": "a text file (.txt or .lrc)",
         "model": "a model file (.pt)", "output": "a folder or an .ass file"}
HOVER = {"song": "Drop it here to use it as the song.", "lyrics": "Drop it here to use it as the lyrics.",
         "model": "Drop it here to use it as the fine-timing model.",
         "output": "Drop a folder or an .ass file here to choose where to save."}
BOX = {"song": "the Song box", "lyrics": "the Lyrics box", "model": "the fine-timing model box",
       "output": "the Save as box"}
KIND_NAMES = {"song": "an audio or video file", "lyrics": "a text file", "model": "a model file",
              "script": "an .ass file", "folder": "a folder"}
WINDOW_HELP = ("Drop an audio or video file for the song, a .txt or .lrc file for the lyrics, or a .pt file for the "
               "fine-timing model.")


@dataclass
class DropPlan:
    song: str | None = None
    lyrics: str | None = None
    model: str | None = None
    output: str | None = None
    message: str = ""  # what was not used and why; may be set although something was
    text: str | None = None  # dropped text (not files) for the lyrics box

    @property
    def used(self) -> bool:
        return any(v is not None for v in (self.song, self.lyrics, self.model, self.output, self.text))


def classify(path: str | Path) -> str:
    """``song`` | ``lyrics`` | ``model`` | ``script`` | ``folder`` | ``unknown``."""
    p = Path(path)
    ext = p.suffix.lower()
    if p.is_dir():
        return "folder"
    if ext in MEDIA_EXTS:
        return "song"
    if ext in LYRICS_EXTS:
        return "lyrics"
    if ext in MODEL_EXTS:
        return "model"
    if ext in SCRIPT_EXTS:
        return "script"
    return "unknown"


def _names(paths: Sequence[str]) -> str:
    shown = [Path(p).name or str(p) for p in paths[:3]]
    return ", ".join(shown) + (f" and {len(paths) - 3} more" if len(paths) > 3 else "")


def output_for_folder(folder: str | Path, current_output: str = "", song: str = "") -> str:
    """The file to save in a dropped folder: named like the current choice, else like the song, else ``karaoke.ass``."""
    name = Path(current_output).name if current_output.strip() else ""
    if not name and song.strip():
        name = Path(song).stem + ".ass"
    return str(Path(folder) / (name or "karaoke.ass"))


def _on_box(paths: list[str], target: str, current_output: str, song: str) -> DropPlan:
    if len(paths) > 1:
        return DropPlan(message=f"Please drop one file at a time on {BOX[target]} ({len(paths)} were dropped).")
    path = paths[0]
    kind = classify(path)
    ok = {"song": kind == "song", "lyrics": kind == "lyrics", "model": kind == "model",
          "output": kind in ("folder", "script")}[target]
    if not ok:
        name = Path(path).name or path
        if kind == "unknown":
            return DropPlan(message=f'"{name}" is not {WANTS[target]}, which is what {BOX[target]} needs.')
        wrong = f'"{name}" is {KIND_NAMES[kind]}, but {BOX[target]} needs {WANTS[target]}.'
        if kind in ("song", "lyrics", "model"):
            wrong += f" Drop it on {BOX[kind]} instead."
        elif kind in ("folder", "script"):
            wrong += f" Drop it on {BOX['output']} instead."
        return DropPlan(message=wrong)
    if target == "output":
        return DropPlan(output=output_for_folder(path, current_output, song) if kind == "folder" else path)
    return DropPlan(**{target: path})


def _in_window(paths: list[str]) -> DropPlan:
    got: dict[str, list[str]] = {}
    for p in paths:
        got.setdefault(classify(p), []).append(p)
    plan, notes = DropPlan(), []
    for kind in ("song", "lyrics", "model"):
        files = got.get(kind, [])
        if len(files) == 1:
            setattr(plan, kind, files[0])
        elif files:
            plural = {"song": "songs", "lyrics": "lyrics files", "model": "model files"}[kind]
            notes.append(f"{len(files)} {plural} were dropped ({_names(files)}), and only one can be used. "
                         "Please drop one at a time.")
    for kind in ("script", "folder"):
        if got.get(kind):
            notes.append(f"{_names(got[kind])} cannot be used here. To choose where the file is saved, drop "
                         f"{'it' if len(got[kind]) == 1 else 'one of them'} on the Save as box.")
    if got.get("unknown"):
        notes.append(f"{_names(got['unknown'])} {'is' if len(got['unknown']) == 1 else 'are'} not a song, lyrics or "
                     f"model file, so {'it was' if len(got['unknown']) == 1 else 'they were'} left out. " + WINDOW_HELP)
    plan.message = " ".join(notes)
    return plan


def plan_drop(paths: Sequence[str], target: str | None = None, *, current_output: str = "", song: str = "") -> DropPlan:
    """Decide what dropped ``paths`` do (see the module docstring). ``current_output`` / ``song``: what the Save as
    and Song boxes hold now, to name a file in a dropped folder."""
    items = [str(p) for p in paths if str(p).strip()]
    if not items:
        return DropPlan(message="Nothing usable was dropped.")
    if target is not None and target not in TARGETS:
        raise ValueError(f"unknown drop target {target!r}")
    if target is None:
        return _in_window(items)
    return _on_box(items, target, current_output, song)


def summary(plan: DropPlan) -> str:
    """One line for what was taken, e.g. ``Song: a.mp3. Lyrics: a.txt.``"""
    bits = []
    for label, v in (("Song", plan.song), ("Lyrics", plan.lyrics), ("Fine-timing model", plan.model),
                     ("Save as", plan.output)):
        if v is not None:
            bits.append(f"{label}: {Path(v).name or v}.")
    if plan.text is not None:
        bits.append("Lyrics: text added.")
    return " ".join(bits)
