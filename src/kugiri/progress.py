"""Live progress bars for the long jobs (download, Stage A), read from their state file and logs.

    uv run --no-sync python -m kugiri.progress                 # both, redrawn in place; Ctrl+C is safe
    uv run --no-sync python -m kugiri.progress --only stage-a --plain --every 60 --exit-when-done

It only reads, so it can be started and stopped at any time without touching the jobs.
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from kugiri.config import DATA_DIR, MANIFEST_DIR

LINE = re.compile(r"^\[(\d+)/(\d+)\] \S+ (\S+)", re.M)
SHARD_LOG = re.compile(r"^(.+)_shard_\d+$")
WINDOW_S = 600  # speed is averaged over the last 10 minutes
STALE_S = 600


@dataclass
class Job:
    name: str
    done: int
    total: int
    problems: int = 0
    rate: float = 0.0  # songs/s, a first guess until the viewer has watched for a while
    idle_s: float = 0.0  # since the last sign of life

    @property
    def finished(self) -> bool:
        return self.total > 0 and self.done >= self.total


def stage_a_jobs(log_dir: Path, now: float) -> list[Job]:
    """One job per ``<name>_shard_<i>.log`` group; a song line is ``[n/total] kid message``."""
    groups: dict[str, list[Path]] = {}
    for p in sorted(log_dir.glob("*_shard_*.log")):
        if m := SHARD_LOG.match(p.stem):
            groups.setdefault(m[1], []).append(p)
    jobs = []
    for name, paths in groups.items():
        job = Job(name.replace("stage_a", "Stage A").replace("_", " "), 0, 0, idle_s=float("inf"))
        for p in paths:
            text = p.read_text(encoding="utf-8", errors="replace")
            rows = LINE.findall(text)
            st = p.stat()
            job.idle_s = min(job.idle_s, now - st.st_mtime)
            if not rows:
                continue
            job.done += int(rows[-1][0])
            job.total += int(rows[-1][1])
            job.problems += sum(r[2] == "SKIPPED" for r in rows) + text.count(" FAILED(")
            fresh = sum(r[2] != "cached" for r in rows)
            job.rate += fresh / max(st.st_mtime - st.st_ctime, 1.0)
        jobs.append(job)
    return jobs


def download_job(state: Path, song_list: Path, now: float) -> Job | None:
    if not state.exists() or not song_list.exists():
        return None
    want = {Path(s.strip()).name.removesuffix(".kara.json")
            for s in song_list.read_text(encoding="utf-8").splitlines() if s.strip()}
    con = sqlite3.connect(f"{state.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute("select kid, status, extracted_at from files where status in ('extracted','failed')").fetchall()
    finally:
        con.close()
    rows = [r for r in rows if r[0] in want]
    times = [datetime.fromisoformat(r[2]).timestamp() for r in rows if r[1] == "extracted" and r[2]]
    return Job("Download", len(rows), len(want), sum(r[1] == "failed" for r in rows),
               sum(t > now - WINDOW_S for t in times) / WINDOW_S, now - max(times, default=now))


def fmt_time(s: float) -> str:
    m = int(s // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m" if m else "<1m"


def render(job: Job, width: int = 30) -> str:
    frac = min(job.done / job.total, 1.0) if job.total else 0.0
    fill = int(frac * width)
    s = f"{job.name:<11} [{'#' * fill}{'.' * (width - fill)}] {int(frac * 1000) / 10:5.1f}%  {job.done:,}/{job.total:,}"
    if job.finished:
        s += "  finished"
    elif job.idle_s > STALE_S:
        s += f"  NO ACTIVITY for {fmt_time(job.idle_s)}"
    elif job.rate > 0:
        s += f"  {job.rate:.2f} songs/s  about {fmt_time((job.total - job.done) / job.rate)} left"
    return s + (f"  ({job.problems} skipped/failed)" if job.problems else "")


class Speed:
    """Replaces a job's first-guess rate by the one observed over the last ``WINDOW_S`` seconds."""

    def __init__(self) -> None:
        self.seen: dict[str, deque[tuple[float, int]]] = {}

    def update(self, job: Job, now: float) -> None:
        q = self.seen.setdefault(job.name, deque())
        q.append((now, job.done))
        while now - q[0][0] > WINDOW_S:
            q.popleft()
        if now - q[0][0] >= 60:
            job.rate = (job.done - q[0][1]) / (now - q[0][0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("download", "stage-a"))
    ap.add_argument("--every", type=float, default=5.0, help="seconds between updates")
    ap.add_argument("--once", action="store_true", help="print once and exit")
    ap.add_argument("--plain", action="store_true", help="append lines instead of redrawing (for logs)")
    ap.add_argument("--exit-when-done", action="store_true", help="exit once every job is finished or inactive")
    ap.add_argument("--log-dir", type=Path, default=MANIFEST_DIR / "full_run")
    ap.add_argument("--list", type=Path, default=DATA_DIR / "ja_vocal.txt", help="song list of the download")
    a = ap.parse_args(argv)

    speed, drawn = Speed(), 0
    plain = a.plain or a.once or not sys.stdout.isatty()
    if not plain:
        os.system("")  # turns on ANSI codes in older Windows consoles
    try:
        while True:
            now = time.time()
            jobs = [] if a.only == "download" else stage_a_jobs(a.log_dir, now)
            if a.only != "stage-a" and (d := download_job(MANIFEST_DIR / "fetch_state.sqlite", a.list, now)):
                jobs.insert(0, d)
            for j in jobs:
                speed.update(j, now)
            lines = [render(j) for j in jobs] or ["no jobs found"]
            stamp = time.strftime("%H:%M:%S")
            if plain:
                print("\n".join(f"{stamp}  {s}" for s in lines), flush=True)
            else:
                up = f"\x1b[{drawn}A" if drawn else ""
                print(up + "\n".join(f"\x1b[2K{s}" for s in [*lines, f"updated {stamp}, Ctrl+C closes this view only"]), flush=True)
                drawn = len(lines) + 1
            if a.once or (a.exit_when_done and all(j.finished or j.idle_s > STALE_S for j in jobs)):
                return 0
            time.sleep(a.every)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
