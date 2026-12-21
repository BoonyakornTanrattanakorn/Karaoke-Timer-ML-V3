"""Stop Windows from sleeping while a long job runs (the display may still turn off).

Only affects the calling process: the request ends with it, and no power setting is changed.
Sleep breaks a live CUDA context ("Sticky error detected"), so every later GPU call fails.
"""

from __future__ import annotations

import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake() -> bool:
    """Hold off idle sleep until this thread exits. Call it from the main thread. No-op off Windows."""
    if sys.platform != "win32":
        return False
    import ctypes

    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes, fn.restype = [ctypes.c_uint], ctypes.c_uint
    return bool(fn(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
