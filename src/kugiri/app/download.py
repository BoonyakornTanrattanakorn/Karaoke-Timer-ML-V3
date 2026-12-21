"""Download one file over HTTPS: resumable, checked against a SHA-256, cancellable, written under a temporary
name and renamed only when complete and verified.

* ``<dest>.part`` holds the bytes so far. A new call (after a Cancel, a lost connection or a restart of the
  app) asks the server for the rest with a ``Range`` header and hashes what is already there.
* Dropped connections and server errors (5xx, 429) are retried with a pause, resuming each time.
* If the finished file has the wrong checksum, one clean attempt from byte 0 follows (a stale or damaged partial
  file is the usual cause); if that is wrong too, the user gets :class:`DownloadError` ``kind="hash"`` and the
  partial file is gone, so the next try starts clean.
* Nothing unchecked is ever kept: ``sha256`` is required.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from kugiri.app.errors import Cancelled

USER_AGENT = "kugiri-setup/1"
CHUNK = 1 << 20  # reading the file back for its checksum
DEFAULT_RETRIES = 5
DEFAULT_PAUSE = 2.0  # seconds before a retry, times the number of failures so far
NET_CHUNK = 1 << 16  # a dropped connection loses at most one network chunk of progress
Progress = Callable[[int, int], None]  # bytes done, bytes expected (0 = unknown)


class DownloadError(Exception):
    """``kind``: network | http | hash | size | disk | space | insecure. ``str(e)`` is fit for the user."""

    def __init__(self, message: str, kind: str = "network"):
        super().__init__(message)
        self.kind = kind


def human_bytes(n: float) -> str:
    if n < 1000:
        return f"{int(n)} bytes"
    for unit in ("KB", "MB", "GB"):
        n /= 1000
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if n >= 100 else f"{n:.1f} {unit}"
    return f"{n:.1f} GB"  # unreachable


def part_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part")


def file_sha256(path: Path, *, progress: Progress | None = None, cancel: threading.Event | None = None) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    return h.hexdigest()


def ensure_free_space(folder: Path, need: int, *, what: str = "the download") -> None:
    """Raise a plain message when the disk obviously cannot hold ``need`` more bytes."""
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if need and free < need * 1.05 + 50_000_000:
        raise DownloadError(
            f"There is not enough free disk space for {what}: about {human_bytes(need)} needed on "
            f"{probe.anchor or probe}, {human_bytes(free)} free. Free some space and try again.", "space")


def _sleep(seconds: float, cancel: threading.Event | None) -> None:
    if cancel is None:
        time.sleep(seconds)
    elif cancel.wait(seconds):
        raise Cancelled()


def download_file(
    url: str,
    dest: str | Path,
    *,
    sha256: str,
    size: int | None = None,
    progress: Progress | None = None,
    cancel: threading.Event | None = None,
    session: Any = None,
    allow_http: bool = False,
    retries: int | None = None,
    pause: float | None = None,
    timeout: tuple[float, float] = (15.0, 30.0),
    what: str = "",
) -> Path:
    """Fetch ``url`` to ``dest`` (see the module docstring). Returns ``dest``.

    ``size`` (bytes, optional but recommended) enables the progress total, the free-space check and the
    "too short / too long" checks. Raises :class:`DownloadError`, or :class:`Cancelled` (the partial file stays so
    the next call continues where this one stopped)."""
    if not sha256:
        raise ValueError("download_file needs a sha256")
    if not allow_http and not url.lower().startswith("https://"):
        raise DownloadError("Refusing to download over an unencrypted connection.", "insecure")
    dest = Path(dest)
    part = part_path(dest)
    sha256 = sha256.lower()
    pause = DEFAULT_PAUSE if pause is None else pause
    retries = DEFAULT_RETRIES if retries is None else retries
    label = what or dest.name
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise DownloadError(f"Cannot create the folder {dest.parent}: {e}", "disk") from e

    sess = session or requests.Session()
    last_report = 0.0

    def report(done: int, total: int, force: bool = False) -> None:
        nonlocal last_report
        now = time.monotonic()
        if progress and (force or now - last_report >= 0.1):
            last_report = now
            progress(done, total)

    if dest.exists():  # an earlier run finished; trust it only if it still has the right content
        if (size is None or dest.stat().st_size == size) and file_sha256(dest, cancel=cancel) == sha256:
            report(dest.stat().st_size, dest.stat().st_size, True)
            return dest
        dest.unlink()

    clean_retry_used = False
    failures = 0
    while True:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:
            part.unlink()
            have = 0
        if size is not None:
            ensure_free_space(dest.parent, size - have, what=label)
        started_from = have
        try:
            hasher = hashlib.sha256()
            if have:  # hash what an earlier attempt already wrote
                with open(part, "rb") as f:
                    got = 0
                    while chunk := f.read(CHUNK):
                        if cancel is not None and cancel.is_set():
                            raise Cancelled()
                        hasher.update(chunk)
                        got += len(chunk)
                report(have, size or 0, True)
            total = size or 0
            if not (size is not None and have == size):  # a complete partial file needs no request
                headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
                if have:
                    headers["Range"] = f"bytes={have}-"
                with sess.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as r:
                    if not allow_http and not str(r.url).lower().startswith("https://"):
                        raise DownloadError("The server redirected to an unencrypted address; refusing.", "insecure")
                    status = r.status_code
                    if status == 416 and have:  # our partial file does not fit what the server has
                        part.unlink()
                        continue
                    if status in (429,) or status >= 500:
                        raise requests.ConnectionError(f"server answered {status}")
                    if status >= 400:
                        raise DownloadError(
                            f"The server refused the download of {label} (HTTP {status}). "
                            "The file may have moved; try again later.", "http")
                    if status == 206:
                        cr = r.headers.get("Content-Range", "")
                        if not cr.startswith(f"bytes {have}-"):
                            part.unlink()  # not the piece we asked for: start clean
                            continue
                        if not total:
                            tail = r.headers.get("Content-Length")
                            total = have + int(tail) if tail and tail.isdigit() else 0
                    else:  # 200: the server sent the whole file (no resume support, or a fresh start)
                        if have:
                            have = 0
                            hasher = hashlib.sha256()
                        if not total:
                            cl = r.headers.get("Content-Length")
                            total = int(cl) if cl and cl.isdigit() else 0
                    if size is None and total:
                        ensure_free_space(dest.parent, total - have, what=label)
                    mode = "ab" if have else "wb"
                    with open(part, mode) as out:
                        done = have
                        for chunk in r.iter_content(NET_CHUNK):
                            if cancel is not None and cancel.is_set():
                                raise Cancelled()
                            if not chunk:
                                continue
                            try:
                                out.write(chunk)
                            except OSError as e:
                                raise DownloadError(f"Could not write to {part.parent}: {e}", "disk") from e
                            hasher.update(chunk)
                            done += len(chunk)
                            if size is not None and done > size:
                                raise DownloadError(f"{label} is larger than expected; refusing it.", "size")
                            report(done, total)
                        out.flush()
                        os.fsync(out.fileno())
            got_size = part.stat().st_size
            if size is not None and got_size > size:
                raise DownloadError(f"{label} is larger than expected; refusing it.", "size")
            if size is not None and got_size < size:
                raise requests.ConnectionError(f"connection ended after {got_size} of {size} bytes")
            report(got_size, size or got_size, True)
        except Cancelled:
            raise
        except DownloadError as e:
            if e.kind == "size":
                part.unlink(missing_ok=True)
            raise
        except (requests.RequestException, OSError) as e:
            failures += 1
            if failures > retries:
                raise DownloadError(
                    f"The connection to the server failed while downloading {label}. "
                    "Check your internet connection and try again; the download "
                    "continues where it stopped.", "network") from e
            _sleep(min(pause * failures, 15.0), cancel)
            continue

        if hasher.hexdigest() != sha256:
            part.unlink(missing_ok=True)
            if started_from and not clean_retry_used:
                clean_retry_used = True  # the resumed bytes may be the bad ones: once from scratch
                continue
            raise DownloadError(
                f"{label} was downloaded but its checksum is wrong, so it was thrown away. "
                "Try again; if it keeps happening, the file on the server may have changed.", "hash")
        try:
            os.replace(part, dest)
        except OSError as e:
            raise DownloadError(f"Could not save {dest}: {e}", "disk") from e
        return dest
