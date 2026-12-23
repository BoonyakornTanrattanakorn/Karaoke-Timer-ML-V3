"""File writes that survive a power cut or a frozen PC.

A rename alone is not enough: Windows may keep the new name but lose the data still in its write cache, which
leaves a file of the right size full of zeros that looks finished. So: write a temporary file, flush it to the
disk, then rename.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import IO, Callable


def write_durable(path: str | Path, write: Callable[[IO[bytes]], object]) -> None:
    """``write(f)`` fills a binary temporary file next to ``path``, which then replaces ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_text_durable(path: str | Path, text: str) -> None:
    write_durable(path, lambda f: f.write(text.encode("utf-8")))
