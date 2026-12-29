"""Is there a graphics card on which "try harder" takes seconds? Asked before anything is downloaded and without
loading Torch, which takes seconds itself."""

from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
from functools import lru_cache

MIN_MEMORY_MB = 5900  # a "6 GB" card reports a little less than 6144; the separator needs up to 4.4 GB
MIN_COMPUTE = 7.5  # RTX 20 / GTX 16 series: older cards are not supported by the PyTorch build of the app


def cpu_build() -> bool:
    """Is the PyTorch without graphics card support installed (the "processor only" version of the app)?"""
    try:
        return importlib.metadata.version("torch").endswith("+cpu")
    except importlib.metadata.PackageNotFoundError:
        return False


@lru_cache(maxsize=1)
def fast_gpu() -> bool:
    if cpu_build():
        return False
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and good_enough(r.stdout)


def good_enough(text: str) -> bool:
    """The answer of ``nvidia-smi``: ``memory, compute capability`` per card. Torch uses the first one."""
    try:
        memory, compute = text.strip().splitlines()[0].split(",")
        return float(memory) >= MIN_MEMORY_MB and float(compute) >= MIN_COMPUTE
    except (IndexError, ValueError):
        return False
