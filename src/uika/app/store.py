"""Where the app keeps its files, and the settings that survive a restart.

``%LOCALAPPDATA%\\Uika`` on Windows (``~/.local/share/uika`` elsewhere); the environment variable
``UIKA_APP_HOME`` overrides it. Everything the app downloads goes below it:

    tools/ffmpeg/<version>/ffmpeg.exe
    models/aligner/<revision>/...        (Hugging Face files of the Stage A model)
    models/refiner/<sha256 prefix>/...   (Stage B)
    models/vocals/<sha256 prefix>/...    (voice separator, only with "try harder")
                                         (folders of earlier models are removed after a download)
    settings.json
    uika-app.log

The user can have the ``models`` folder somewhere else (setting ``models_dir``); everything else stays.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ENV_HOME = "UIKA_APP_HOME"
DEVICES = ("auto", "gpu", "cpu")
HARDER = ("auto", "on", "off")
MODELS_DIR_NAME = "Uika models"  # made inside a chosen folder that already has other things in it
MODEL_KINDS = ("aligner", "refiner", "vocals")  # the folders in the models folder


def app_home() -> Path:
    env = os.environ.get(ENV_HOME)
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Uika"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "uika"


def adopt_old_home(home: Path) -> None:
    """The app was called Kugiri up to 0.2.1: move the downloaded models, ffmpeg and the settings from its folder, so
    that an update does not download them again. What the new folder already has is left alone."""
    if os.environ.get(ENV_HOME):
        return
    old = home.with_name("Kugiri" if sys.platform == "win32" else "kugiri")
    for name in ("models", "tools", "settings.json"):
        try:
            if (old / name).exists() and not (home / name).exists():
                home.mkdir(parents=True, exist_ok=True)
                (old / name).rename(home / name)
        except OSError:
            pass  # in use or not allowed: the app downloads it again


MAX_TEXT = 500  # longest value kept for a free-text setting


@dataclass
class Settings:
    device: str = "auto"  # auto | gpu | cpu
    refiner_path: str = ""  # explicit Stage B model file; "" = automatic
    last_dir: str = ""  # where the file dialogs start
    show_details: bool = False  # the log panel of the window
    km_rules: bool = True  # follow the Karaoke Mugen guidelines (spelling of the lyrics, layout of the file)
    harder: str = "auto"  # doubtful songs: listen again to the voice alone. auto | on | off, see wants_harder
    # script properties of the .ass file that are remembered (the title is not: it follows the song)
    original_script: str = ""
    original_translation: str = ""
    original_editing: str = ""
    timing_by: str = ""  # "Original Timing"
    synch_point: str = ""
    updated_by: str = ""
    update_details: str = ""
    models_dir: str = ""  # where the downloaded models are; "" = "models" in the app's folder

    def normalised(self) -> Settings:
        """The same settings with unknown or damaged values replaced by the defaults."""
        out = {}
        for f in fields(self):
            v, default = getattr(self, f.name), getattr(Settings(), f.name)
            if isinstance(default, bool):
                out[f.name] = v if isinstance(v, bool) else default
            else:
                out[f.name] = str(v or "")[:MAX_TEXT] if isinstance(v, str) or v is None else default
        if out["device"] not in DEVICES:
            out["device"] = "auto"
        if out["harder"] not in HARDER:
            out["harder"] = "auto"
        return replace(self, **out)

    def wants_harder(self, device: str | None = None) -> bool:
        """"Try harder" on or off. As long as the user has not chosen: on if there is a graphics card that does it in
        seconds. ``device``: used instead of the setting."""
        if self.harder != "auto":
            return self.harder == "on"
        from uika.app.gpu import fast_gpu

        return (device or self.device) != "cpu" and fast_gpu()

    def script_props(self, title: str = ""):
        """The remembered properties plus ``title`` as :class:`uika.output.ass_writer.ScriptProps`."""
        from uika.output.ass_writer import ScriptProps

        return ScriptProps(title, self.original_script, self.original_translation, self.original_editing,
                           self.timing_by, self.synch_point, self.updated_by, self.update_details)


def settings_path(home: Path | None = None) -> Path:
    return (home or app_home()) / "settings.json"


def load_settings(home: Path | None = None) -> Settings:
    """Missing or damaged settings file -> defaults (never an error: this is only a convenience)."""
    try:
        data = json.loads(settings_path(home).read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in Settings.__dataclass_fields__}  # unknown keys: ignored
        if data.get("try_harder") is True and "harder" not in data:  # until 2026-12 it was a yes / no, off at first
            known["harder"] = "on"
        return Settings(**known).normalised()  # wrong types: back to the default of that one setting
    except (OSError, ValueError, TypeError, AttributeError):
        return Settings()


def save_settings(s: Settings, home: Path | None = None) -> None:
    p = settings_path(home)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(asdict(s.normalised()), indent=1), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass  # a settings file that cannot be written must not stop a song


def models_dir(home: Path) -> Path:
    """Where the downloaded models are kept: the user's choice, else ``models`` in the app's folder."""
    chosen = load_settings(home).models_dir
    return Path(chosen) if chosen else home / "models"


def models_folder_for(picked: Path) -> Path:
    """The models folder when the user picks ``picked``: that folder if it is new, empty or holds only models, else a
    folder of its own inside it (nobody wants ``aligner`` and ``vocals`` among their documents)."""
    if picked.name == MODELS_DIR_NAME:
        return picked
    try:
        others = any(p.name not in MODEL_KINDS for p in picked.iterdir())
    except OSError:
        others = False  # not there yet
    return picked / MODELS_DIR_NAME if others else picked


def log_path(home: Path | None = None) -> Path:
    return (home or app_home()) / "uika-app.log"
