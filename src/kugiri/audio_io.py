"""Audio file reading shared by Stage A and the feature build."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """``(float32 [N, channels], sample rate)``, same samples as ``soundfile.read(path)``.

    The file is read in one go and decoded from memory. Decoding straight from the file reads it in many small
    pieces, and with several processes on one hard disk each piece costs a seek (about 4x slower per song).
    """
    import soundfile as sf

    return sf.read(io.BytesIO(Path(path).read_bytes()), dtype="float32", always_2d=True)
