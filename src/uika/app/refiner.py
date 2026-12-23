"""Which Stage B (fine timing) model to use, if any.

Order: the explicit setting (option / ``UIKA_REFINER`` / settings file), the copy the app downloaded, then
``data/refine/joint_v3_avg`` of a repository checkout. None of them: the app still times songs, with Stage A only,
and says so. The model is published by editing ``models.json`` (url, sha256, size): nothing here changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from uika.app.manifest import FileSpec, RefinerSpec
from uika.app.store import models_dir

ENV_REFINER = "UIKA_REFINER"


@dataclass(frozen=True)
class RefinerChoice:
    path: Path | None
    source: str  # setting | downloaded | local | none
    note: str = ""  # plain sentence for the window / log (empty when all is as expected)

    @property
    def available(self) -> bool:
        return self.path is not None


def refiner_dir(home: Path, spec: RefinerSpec) -> Path:
    return models_dir(home) / "refiner" / (spec.key or "unpublished")


def downloaded_refiner(home: Path, spec: RefinerSpec) -> Path | None:
    """model.pt of the downloaded copy, if every file of the manifest that has a url is there with its size."""
    if not spec.downloadable:
        return None
    d = refiner_dir(home, spec)
    for f in spec.files:
        if f.downloadable and f.required and not _file_ok(d / f.name, f):
            return None
    m = d / "model.pt"
    return m if m.is_file() else None


def _file_ok(p: Path, spec: FileSpec) -> bool:
    try:
        return p.is_file() and (spec.size is None or p.stat().st_size == spec.size)
    except OSError:
        return False


def local_refiner(spec: RefinerSpec, data_dir: Path | None = None) -> Path | None:
    if data_dir is None:
        from uika.config import DATA_DIR

        data_dir = DATA_DIR
    if not spec.local_dir:
        return None
    p = data_dir / spec.local_dir / "model.pt"
    return p if p.is_file() else None


def explicit_setting(settings_value: str = "", cli_value: str | None = None) -> str:
    """Option beats environment beats settings file."""
    return (cli_value or os.environ.get(ENV_REFINER) or settings_value or "").strip()


def resolve_refiner(home: Path, spec: RefinerSpec, explicit: str = "", data_dir: Path | None = None) -> RefinerChoice:
    note = ""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return RefinerChoice(p, "setting")
        note = f"The fine-timing file you chose was not found ({explicit}). "
    d = downloaded_refiner(home, spec)
    if d is not None:
        return RefinerChoice(d, "downloaded", note)
    loc = local_refiner(spec, data_dir)
    if loc is not None:
        return RefinerChoice(loc, "local", note)
    return RefinerChoice(None, "none", note + NO_REFINER)


NO_REFINER = ("The fine-timing model is not available yet, so songs are timed with the first stage only. "
              "That already gives usable timing, but less precise than it will be with the fine-timing model.")
