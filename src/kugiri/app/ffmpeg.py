"""ffmpeg: use the one on PATH, else the pinned build the app downloaded into its own folder (Windows), else the one
that came with the program's parts (Linux and macOS: the imageio-ffmpeg package, pinned in uv.lock).

The Windows build comes as a zip with a few hundred files; only ``bin/ffmpeg.exe`` (and the licence text) is
kept. The archive is never extracted as a whole: the one member we want is copied, in chunks, to a name that
this module chooses, so a hostile archive cannot write anywhere else.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

from kugiri.app.download import Progress, download_file
from kugiri.app.errors import Cancelled, UserError
from kugiri.app.manifest import FfmpegSpec
from kugiri.output.adapter import bundled_ffmpeg

MAX_EXE_BYTES = 600 * 1024 * 1024  # a real ffmpeg.exe is ~100 MB; anything wildly bigger is not what we pinned
EXE_NAME = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"


def tools_dir(home: Path) -> Path:
    return home / "tools" / "ffmpeg"


def installed_ffmpeg(home: Path, spec: FfmpegSpec) -> Path | None:
    """The app's own copy (this manifest's version first, then any older one)."""
    root = tools_dir(home)
    exact = root / spec.version / EXE_NAME
    if exact.is_file():
        return exact
    for p in sorted(root.glob(f"*/{EXE_NAME}"), reverse=True) if root.is_dir() else []:
        if p.is_file():
            return p
    return None


def find_ffmpeg(home: Path, spec: FfmpegSpec) -> Path | None:
    """ffmpeg on PATH, else the app's copy, else the one from the imageio-ffmpeg package, else None."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return Path(on_path)
    return installed_ffmpeg(home, spec) or bundled_ffmpeg()


def _check_runs(exe: Path) -> None:
    try:
        r = subprocess.run([str(exe), "-version"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as e:
        raise UserError(f"The downloaded ffmpeg does not start ({e}). Antivirus software may have blocked it.",
                        "ffmpeg") from e
    if r.returncode != 0 or "ffmpeg version" not in r.stdout[:200]:
        raise UserError("The downloaded ffmpeg did not run correctly.", "ffmpeg", (r.stderr or r.stdout)[:300])


def extract_ffmpeg(zip_path: Path, out_dir: Path, *, cancel: threading.Event | None = None) -> Path:
    """Copy ``bin/ffmpeg.exe`` (+ licence files) out of the zip into ``out_dir`` (created, must be new).
    Returns the exe. Raises :class:`UserError` for an archive that is not what we expect."""
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        raise UserError(f"The downloaded ffmpeg archive is damaged ({e}).", "ffmpeg") from e
    with zf:
        # member -> the name it gets in out_dir (chosen here, never taken from the archive)
        targets = {"exe": EXE_NAME, "license": "LICENSE.txt", "readme": "README.txt"}
        wanted: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            parts = info.filename.replace("\\", "/").split("/")
            if info.is_dir() or "" in parts or ".." in parts or ":" in parts[0]:
                continue
            if len(parts) >= 2 and parts[-2:] == ["bin", EXE_NAME]:
                key = "exe"
            elif len(parts) == 2 and parts[1].lower() in ("license", "license.txt"):
                key = "license"
            elif len(parts) == 2 and parts[1].lower() == "readme.txt":
                key = "readme"
            else:
                continue
            if key in wanted:
                raise UserError("The ffmpeg archive has an unexpected layout (two copies of the same file).", "ffmpeg")
            wanted[key] = info
        if "exe" not in wanted:
            raise UserError("The ffmpeg archive does not contain bin/ffmpeg.exe.", "ffmpeg")
        out_dir.mkdir(parents=True)
        for key, info in wanted.items():
            if info.file_size > MAX_EXE_BYTES:
                raise UserError("The ffmpeg archive contains a file that is far larger than expected.", "ffmpeg")
            written = 0
            with zf.open(info) as src, open(out_dir / targets[key], "wb") as dst:
                while chunk := src.read(1 << 20):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    written += len(chunk)
                    if written > info.file_size:
                        raise UserError("The ffmpeg archive is inconsistent (a file is larger than it says).", "ffmpeg")
                    dst.write(chunk)
        return out_dir / EXE_NAME


def install_ffmpeg(home: Path, spec: FfmpegSpec, *, progress: Progress | None = None,
                   cancel: threading.Event | None = None, session=None, allow_http: bool = False) -> Path:
    """Download (resumable, SHA-256 checked) and install the pinned ffmpeg. Returns the exe path."""
    if spec.platform != sys.platform:
        raise UserError("Kugiri can only download ffmpeg for Windows. Please install ffmpeg yourself "
                        "(for example with your package manager) and start Kugiri again.", "ffmpeg")
    root = tools_dir(home)
    final = root / spec.version
    exe = final / EXE_NAME
    if exe.is_file():
        return exe
    zip_dest = root / "_download" / f"ffmpeg-{spec.version}.zip"
    download_file(spec.url, zip_dest, sha256=spec.sha256, size=spec.size, progress=progress, cancel=cancel,
                  session=session, allow_http=allow_http, what="ffmpeg")
    work = root / f"_extract-{spec.version}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        extract_ffmpeg(zip_dest, work, cancel=cancel)
        _check_runs(work / EXE_NAME)
        shutil.rmtree(final, ignore_errors=True)
        os.replace(work, final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    try:
        zip_dest.unlink()
        zip_dest.parent.rmdir()
    except OSError:
        pass
    return exe
