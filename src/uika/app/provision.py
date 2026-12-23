"""First-run setup: find out what is missing (no network), then download it.

Three things are needed: ffmpeg (skipped when it is on PATH), the Stage A aligner model (Hugging Face files at a
pinned revision, skipped when the same revision is already in the Hugging Face cache) and, when ``models.json``
has a url for it, the Stage B refiner. A fourth, the voice separator, only with "try harder". Everything lands in the
per-user app folder, each file written under a temporary name and renamed only when complete and verified. Models of
earlier versions are removed then. After this the app never needs the network. The models can be kept in a folder of
the user's choice (:func:`uika.app.store.models_dir`) and moved there later (:func:`copy_models`).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from uika.app import ffmpeg as FF
from uika.app import refiner as RF
from uika.app.download import DownloadError, ensure_free_space, human_bytes
from uika.app.download import download_file
from uika.app.errors import Cancelled, UserError
from uika.app.manifest import FileSpec, Manifest
from uika.app.store import MODEL_KINDS, models_dir

ORDER = ("ffmpeg", "refiner", "aligner", "vocals")  # small first: quick feedback, and the big one resumes alone
LABELS = {"ffmpeg": "ffmpeg (reads your song)", "aligner": "Listening model (finds where words are sung)",
          "refiner": "Fine-timing model", "vocals": "Voice separator (for difficult songs)"}
Progress = Callable[[str, int, int], None]  # item key, bytes done, bytes total (all files of the item)


# --------------------------------------------------------------------------------------
# Where things are
# --------------------------------------------------------------------------------------


def aligner_dir(home: Path, m: Manifest) -> Path:
    return models_dir(home) / "aligner" / m.aligner.revision


def hf_hub_cache() -> Path:
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        return Path(env)
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache"),
                                                        "huggingface")
    return Path(hf_home) / "hub"


def _complete(folder: Path, files: tuple[FileSpec, ...]) -> bool:
    try:
        return all((folder / f.name).is_file() and (f.size is None or (folder / f.name).stat().st_size == f.size)
                   for f in files)
    except OSError:
        return False


def hf_cache_aligner(m: Manifest) -> Path | None:
    """The pinned revision in the user's Hugging Face cache, if complete (the cache folder is named by commit)."""
    snap = hf_hub_cache() / ("models--" + m.aligner.repo.replace("/", "--")) / "snapshots" / m.aligner.revision
    return snap if _complete(snap, m.aligner.files) else None


def aligner_ready_dir(home: Path, m: Manifest) -> Path | None:
    d = aligner_dir(home, m)
    if _complete(d, m.aligner.files):
        return d
    return hf_cache_aligner(m)


def vocals_dir(home: Path, m: Manifest) -> Path:
    assert m.vocals and m.vocals.file.sha256
    return models_dir(home) / "vocals" / m.vocals.file.sha256[:16]


def vocals_file(home: Path, m: Manifest, data_dir: Path | None = None) -> Path | None:
    """The voice separator: the downloaded copy, or the one in the project's data folder."""
    if m.vocals is None:
        return None
    if data_dir is None:
        from uika.config import DATA_DIR

        data_dir = DATA_DIR
    places = [vocals_dir(home, m) / m.vocals.file.name]
    if m.vocals.local_path:
        places.append(data_dir / m.vocals.local_path)
    return next((p for p in places if _complete(p.parent, (replace(m.vocals.file, name=p.name),))), None)


# --------------------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------------------


@dataclass
class ItemStatus:
    key: str
    label: str
    ready: bool
    required: bool
    download_bytes: int = 0  # still to fetch (0 when ready)
    can_download: bool = True
    detail: str = ""
    path: Path | None = None


@dataclass
class SetupStatus:
    items: dict[str, ItemStatus] = field(default_factory=dict)
    refiner: RF.RefinerChoice = field(default_factory=lambda: RF.RefinerChoice(None, "none"))

    @property
    def ready(self) -> bool:
        return all(i.ready for i in self.items.values() if i.required)

    @property
    def vocals(self) -> Path | None:
        """The voice separator, if it is wanted and there."""
        return self.items["vocals"].path if "vocals" in self.items else None

    @property
    def missing(self) -> list[ItemStatus]:
        return [i for i in self.items.values() if not i.ready and i.can_download]

    @property
    def download_bytes(self) -> int:
        return sum(i.download_bytes for i in self.missing)


def check_setup(home: Path, m: Manifest, explicit_refiner: str = "", data_dir: Path | None = None,
                vocals: bool = False) -> SetupStatus:
    """What is there and what must be downloaded. Looks at files only: no network, no model loading. ``vocals``: the
    user wants "try harder", so the voice separator is one of the items."""
    st = SetupStatus()
    ff = FF.find_ffmpeg(home, m.ffmpeg)
    if ff is not None:
        st.items["ffmpeg"] = ItemStatus("ffmpeg", LABELS["ffmpeg"], True, True, detail="Found on this computer", path=ff)
    else:
        can = m.ffmpeg.platform == sys.platform
        st.items["ffmpeg"] = ItemStatus(
            "ffmpeg", LABELS["ffmpeg"], False, True, m.ffmpeg.size if can else 0, can,
            "Not downloaded yet" if can else "Not found. Please install ffmpeg and start Uika again.")
    ad = aligner_ready_dir(home, m)
    if ad is not None:
        where = "Found in your Hugging Face cache" if ad != aligner_dir(home, m) else "Downloaded"
        st.items["aligner"] = ItemStatus("aligner", LABELS["aligner"], True, True, detail=where, path=ad)
    else:
        have = sum((aligner_dir(home, m) / f.name).stat().st_size for f in m.aligner.files
                   if (aligner_dir(home, m) / f.name).is_file())
        st.items["aligner"] = ItemStatus("aligner", LABELS["aligner"], False, True,
                                         max(0, m.aligner.total_bytes - have), True,
                                         "Not downloaded yet" if not have else "Download was interrupted; it will continue")
    choice = RF.resolve_refiner(home, m.refiner, explicit_refiner, data_dir)
    st.refiner = choice
    if choice.available:
        st.items["refiner"] = ItemStatus("refiner", LABELS["refiner"], True, False, detail=_refiner_where(choice),
                                         path=choice.path)
    elif m.refiner.downloadable:
        st.items["refiner"] = ItemStatus("refiner", LABELS["refiner"], False, False, m.refiner.total_bytes, True,
                                         "Not downloaded yet")
    else:
        st.items["refiner"] = ItemStatus("refiner", LABELS["refiner"], False, False, 0, False,
                                         "Not available yet (timing uses the first stage only)")
    if vocals and m.vocals is not None:
        vf = vocals_file(home, m, data_dir)
        st.items["vocals"] = ItemStatus("vocals", LABELS["vocals"], vf is not None, False,
                                        0 if vf else m.vocals.file.size or 0, True,
                                        "Not downloaded yet" if vf is None
                                        else "Downloaded" if vf.parent == vocals_dir(home, m)
                                        else "Using the copy in the project's data folder", vf)
    return st


def _refiner_where(c: RF.RefinerChoice) -> str:
    return {"setting": "Using the file you chose", "downloaded": "Downloaded",
            "local": "Using the copy in the project's data folder"}.get(c.source, "")


# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------


def _fetch_files(folder: Path, files: list[FileSpec], key: str, progress: Progress | None, cancel, session,
                 allow_http: bool, optional_ok: bool = False) -> None:
    total = sum(f.size or 0 for f in files)
    base = 0
    try:
        ensure_free_space(folder, total, what=LABELS[key])
    except DownloadError as e:
        raise UserError(str(e), "space") from e
    for f in files:
        assert f.url and f.sha256
        dest = folder / f.name
        if dest.is_file() and (f.size is None or dest.stat().st_size == f.size):
            base += f.size or dest.stat().st_size
            continue

        def cb(done: int, _total: int, _base: int = base) -> None:
            if progress:
                progress(key, _base + done, total)

        try:
            download_file(f.url, dest, sha256=f.sha256, size=f.size, progress=cb, cancel=cancel, session=session,
                          allow_http=allow_http, what=f"{LABELS[key]}: {f.name}")
        except DownloadError as e:
            if optional_ok and not f.required:
                continue
            raise UserError(str(e), e.kind) from e
        base += f.size or dest.stat().st_size
    if progress:
        progress(key, total, total)


@dataclass
class SetupResult:
    errors: dict[str, UserError] = field(default_factory=dict)

    @property
    def ok(self) -> bool:  # the required things are there
        return not any(k in self.errors for k in ("ffmpeg", "aligner"))


def run_setup(home: Path, m: Manifest, *, explicit_refiner: str = "", progress: Progress | None = None,
              cancel: threading.Event | None = None, session=None, allow_http: bool = False,
              data_dir: Path | None = None, only: tuple[str, ...] | None = None, vocals: bool = False) -> SetupResult:
    """Download whatever is missing. Raises :class:`Cancelled`; other problems are collected in the result
    (stopping at the first failure of a required item, since the others would fail the same way)."""
    res = SetupResult()
    st = check_setup(home, m, explicit_refiner, data_dir, vocals)
    for key in ORDER:
        item = st.items.get(key)
        if item is None or item.ready or not item.can_download or (only and key not in only):
            continue
        try:
            if key == "ffmpeg":
                def cb(d: int, t: int) -> None:
                    if progress:
                        progress("ffmpeg", d, t)
                FF.install_ffmpeg(home, m.ffmpeg, progress=cb, cancel=cancel, session=session, allow_http=allow_http)
                if progress:
                    progress("ffmpeg", m.ffmpeg.size, m.ffmpeg.size)
            elif key == "aligner":
                folder = aligner_dir(home, m)
                _fetch_files(folder, list(m.aligner.files), key, progress, cancel, session, allow_http)
            elif key == "vocals":
                assert m.vocals
                _fetch_files(vocals_dir(home, m), [m.vocals.file], key, progress, cancel, session, allow_http)
            else:
                folder = RF.refiner_dir(home, m.refiner)
                files = [f for f in m.refiner.files if f.downloadable]
                _fetch_files(folder, files, key, progress, cancel, session, allow_http, optional_ok=True)
        except UserError as e:
            res.errors[key] = e
            if item.required:
                break
        except DownloadError as e:
            res.errors[key] = UserError(str(e), e.kind)
            if item.required:
                break
    if not res.errors:
        remove_old_models(home, m, explicit_refiner)
    return res


def remove_old_models(home: Path, m: Manifest, explicit_refiner: str = "") -> list[Path]:
    """Delete the model folders of earlier versions of the app (up to 1.3 GB each). Only folders the app itself made
    (named by a commit or a checksum), and never the one with the model file the user chose. A file that is in use
    stays and goes next time."""
    keep = {aligner_dir(home, m), RF.refiner_dir(home, m.refiner)}
    if m.vocals is not None:
        keep.add(vocals_dir(home, m))
    chosen = Path(explicit_refiner).expanduser().resolve() if explicit_refiner else None
    gone = []
    for d in _own_folders(models_dir(home)):
        if d not in keep and not (chosen and chosen.is_relative_to(d.resolve())):
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d)
    return gone


def _own_folders(root: Path) -> list[Path]:
    """The folders the app itself made in a models folder (named by a commit or a checksum). Nothing else in there is
    ever moved or deleted: the folder can be one the user chose."""
    return [d for kind, digits in zip(MODEL_KINDS, (40, 16, 16)) for d in (root / kind).glob("*")
            if re.fullmatch(rf"[0-9a-f]{{{digits}}}", d.name) and d.is_dir() and not d.is_symlink()]


# --------------------------------------------------------------------------------------
# Another folder for the models
# --------------------------------------------------------------------------------------


def model_files(root: Path) -> list[Path]:
    """The downloaded model files in ``root``, half-downloaded ones included."""
    return [p for d in _own_folders(root) for p in sorted(d.rglob("*")) if p.is_file()]


def first_download(home: Path, st: SetupStatus) -> bool:
    """Models are needed and none was ever downloaded to the models folder: time to ask where they should go."""
    return any(i.key != "ffmpeg" for i in st.missing) and not model_files(models_dir(home))


def check_writable(folder: Path) -> None:
    """Make ``folder`` and write a file in it, or raise :class:`OSError`."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder):
        pass


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def copy_models(old: Path, new: Path, *, progress: Callable[[int, int], None] | None = None,
                cancel: threading.Event | None = None) -> list[Path]:
    """Put the downloaded models of ``old`` into ``new`` as well: linked on the same drive (instant, no extra space),
    else copied. Returns the files of ``old`` that are now in ``new`` too; remove them with :func:`remove_moved` once
    the setting points to ``new``. On a failure or Cancel, what was put in ``new`` is taken out again."""
    if _same(old, new):
        return []
    files = [f for f in model_files(old) if not _same(f.parent.parent, new / f.parent.parent.relative_to(old))]
    made: list[Path] = []
    tmp: Path | None = None
    try:
        total, done = sum(f.stat().st_size for f in files), 0
        if files and os.stat(old).st_dev != os.stat(new).st_dev:
            ensure_free_space(new, total, what="the models")
        for f in files:
            dest, size = new / f.relative_to(old), f.stat().st_size
            if not (dest.is_file() and dest.stat().st_size == size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".moving")
                tmp.unlink(missing_ok=True)
                try:
                    os.link(f, tmp)
                except OSError:
                    with open(f, "rb") as src, open(tmp, "wb") as out:
                        copied = done
                        while chunk := src.read(4 * 1024 * 1024):
                            if cancel is not None and cancel.is_set():
                                raise Cancelled()
                            out.write(chunk)
                            copied += len(chunk)
                            if progress:
                                progress(copied, total)
                os.replace(tmp, dest)
                made.append(dest)
            done += size
            if progress:
                progress(done, total)
    except (OSError, DownloadError, Cancelled) as e:
        for p in ([tmp] if tmp else []) + made:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(e, Cancelled):
            raise
        raise UserError(f"The models could not be moved, so they stay where they were. {e}", "disk") from e
    return files


def remove_moved(old: Path, files: list[Path], keep: str = "") -> None:
    """Delete what :func:`copy_models` returned, and the folders that are empty then. ``keep``: the model file the user
    chose, which stays where they pointed to. A file that is in use stays too."""
    chosen = Path(keep).expanduser() if keep else None
    for f in files:
        if chosen is None or not _same(f, chosen):
            try:
                f.unlink()
            except OSError:
                pass
    for d in _own_folders(old) + [old / kind for kind in MODEL_KINDS]:
        try:
            d.rmdir()  # only if empty
        except OSError:
            pass


def clean_partial(home: Path, m: Manifest, keys: tuple[str, ...] = ORDER) -> None:
    """'Start again from scratch': remove half-downloaded pieces (never finished files) of the given items."""
    folders = []
    if "aligner" in keys:
        folders.append(aligner_dir(home, m))
    if "refiner" in keys:
        folders.append(RF.refiner_dir(home, m.refiner))
    if "vocals" in keys and m.vocals is not None:
        folders.append(vocals_dir(home, m))
    if "ffmpeg" in keys:
        folders.append(FF.tools_dir(home) / "_download")
        folders.append(FF.tools_dir(home) / f"_extract-{m.ffmpeg.version}")
    for d in folders:
        if d.is_dir():
            for p in d.glob("*.part"):
                p.unlink(missing_ok=True)
            if d.name.startswith("_extract"):
                shutil.rmtree(d, ignore_errors=True)


def summary_line(st: SetupStatus) -> str:
    n = st.download_bytes
    return f"One-time download: about {human_bytes(n)}" if n else "Everything is in place."
