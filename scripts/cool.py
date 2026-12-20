"""Keep the machine quiet: run a command (or attach to PIDs) at a reduced duty cycle.

Windows only. Every ``period`` seconds the process tree runs for ``duty * period`` and is
suspended for the rest (NtSuspendProcess), which lowers average GPU and CPU load and therefore fan
noise, at the cost of proportionally longer runtimes. It also lowers the priority and restricts
the tree to ``--cores`` logical CPUs.

    uv run python scripts/cool.py --duty 0.6 -- uv run python -m kugiri.data.separate ...
    uv run python scripts/cool.py --duty 0.6 --pid 1234 --pid 5678
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time

import psutil

ntdll = ctypes.WinDLL("ntdll")
kernel32 = ctypes.WinDLL("kernel32")
PROCESS_SUSPEND_RESUME = 0x0800


def _call(fn, pid: int) -> None:
    h = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, pid)
    if h:
        fn(h)
        kernel32.CloseHandle(h)


def tree(roots: list[int]) -> list[psutil.Process]:
    out = []
    for pid in roots:
        try:
            p = psutil.Process(pid)
            out.append(p)
            out.extend(p.children(recursive=True))
        except psutil.NoSuchProcess:
            pass
    return out


def tame(procs: list[psutil.Process], cores: int) -> None:
    cpus = list(range(min(cores, psutil.cpu_count())))
    for p in procs:
        try:
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            p.cpu_affinity(cpus)
        except (psutil.Error, OSError):
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--duty", type=float, default=0.6, help="fraction of time running (0-1]")
    ap.add_argument("--period", type=float, default=1.0, help="seconds per run/pause cycle")
    ap.add_argument("--cores", type=int, default=6, help="logical CPUs the tree may use")
    ap.add_argument("--pid", type=int, action="append", default=[], help="attach to running PIDs")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    child = subprocess.Popen(cmd) if cmd else None
    roots = a.pid + ([child.pid] if child else [])
    if not roots:
        ap.error("give a command or --pid")
    run_s = a.period * max(0.05, min(1.0, a.duty))
    pause_s = a.period - run_s
    last_tame = 0.0
    try:
        while True:
            procs = tree(roots)
            if child is not None and child.poll() is not None:
                break
            if child is None and not any(p.is_running() for p in procs):
                break
            if time.monotonic() - last_tame > 30:  # new children appear over time
                tame(procs, a.cores)
                last_tame = time.monotonic()
            if pause_s > 0:
                for p in procs:
                    _call(ntdll.NtSuspendProcess, p.pid)
                time.sleep(pause_s)
                for p in procs:
                    _call(ntdll.NtResumeProcess, p.pid)
            time.sleep(run_s)
    finally:
        for p in tree(roots):
            _call(ntdll.NtResumeProcess, p.pid)
    return child.returncode if child else 0


if __name__ == "__main__":
    sys.exit(main())
