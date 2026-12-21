"""Stop Windows from sleeping while a long job runs (the display may still turn off).

Only affects the calling process: the request ends with it, and no power setting is changed.
Sleep breaks a live CUDA context ("Sticky error detected"), so every later GPU call fails.

A chain of jobs needs one request for the whole chain: between two jobs nothing holds one, and a PC whose idle
timer ran out long ago sleeps at once. Hold it for a whole script with

    python -m kugiri.keepawake --pid <PID of the script>
"""

from __future__ import annotations

import argparse
import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF


def keep_awake() -> bool:
    """Hold off idle sleep until this thread exits. Call it from the main thread. No-op off Windows."""
    if sys.platform != "win32":
        return False
    import ctypes

    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes, fn.restype = [ctypes.c_uint], ctypes.c_uint
    return bool(fn(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))


def wait_for_process(pid: int) -> bool:
    """Block until process ``pid`` exits. False if there is no such process (or not on Windows)."""
    if sys.platform != "win32":
        return False
    import ctypes

    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k.OpenProcess(SYNCHRONIZE, False, pid)
    if not h:
        return False
    try:
        k.WaitForSingleObject(h, INFINITE)
    finally:
        k.CloseHandle(h)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Keep the PC awake until another process exits.")
    ap.add_argument("--pid", type=int, required=True)
    a = ap.parse_args(argv)
    keep_awake()
    if not wait_for_process(a.pid):
        print(f"no process {a.pid}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
