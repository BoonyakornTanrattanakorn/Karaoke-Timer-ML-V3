"""Live progress bars for every long job, read from the download state file and the job logs.

    uv run --no-sync python -m kugiri.progress                 # running and waiting jobs; Ctrl+C is safe
    uv run --no-sync python -m kugiri.progress --all           # finished ones too
    uv run --no-sync python -m kugiri.progress --only train --plain --every 60 --exit-when-done

Any ``*.log`` in the log folder with ``[n/total]`` lines is shown, so a new job only has to write its log there
(an empty log shows as waiting). It only reads, so it can be started and stopped at any time.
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

LINE = re.compile(r"^\[(\d+)/(\d+)\] (\S+) (\S+)", re.M)
SHARD_LOG = re.compile(r"_shard_\d+$")
EPOCH = re.compile(r"^\[\d+/\d+\] epoch-(\d+) loss (\S+)", re.M)
NAMES = {"meta": "Song list"}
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
    unit: str = "songs"
    note: str = ""
    ended: bool = False  # stopped on purpose before the total (early stopping)

    @property
    def finished(self) -> bool:
        if self.ended or (self.total > 0 and self.done >= self.total):
            return True
        return self.idle_s > STALE_S and self.done >= 0.999 * self.total > 0  # a few songs that cannot be had


def log_jobs(log_dir: Path, now: float) -> list[Job]:
    """One job per log (``<name>_shard_<i>.log`` are summed), oldest first, waiting ones last."""
    groups: dict[str, list[Path]] = {}
    for p in sorted(log_dir.glob("*.log")):
        groups.setdefault(SHARD_LOG.sub("", p.stem), []).append(p)
    jobs = []
    for name, paths in groups.items():
        title = NAMES.get(name, name.replace("stage_a", "Stage A").replace("_", " "))
        job, texts = Job(title[:1].upper() + title[1:], 0, 0, idle_s=float("inf")), []
        for p in paths:
            text = p.read_text(encoding="utf-8", errors="replace")
            texts.append(text)
            rows = LINE.findall(text)
            st = p.stat()
            job.idle_s = min(job.idle_s, now - st.st_mtime)
            if not rows:
                continue
            job.done += int(rows[-1][0])
            job.total += int(rows[-1][1])
            job.problems += sum(r[3] == "SKIPPED" for r in rows) + text.count(" FAILED(")
            if ep := EPOCH.findall(text):
                job.unit, job.note = "steps", f"epoch {ep[-1][0]}, loss {ep[-1][1]}"
                job.ended = "early stop at epoch" in text
            per_line = rows[-1][2] not in ("meta",) and not ep
            fresh = sum(r[3] != "cached" for r in rows) if per_line else int(rows[-1][0])
            job.rate += fresh / max(st.st_mtime - st.st_ctime, 1.0)
        if job.total or not any(t.strip() for t in texts):
            jobs.append((not job.total, min(p.stat().st_ctime for p in paths), job))
        elif job.idle_s <= STALE_S:
            job.note = "starting"
            jobs.append((False, min(p.stat().st_ctime for p in paths), job))
    return [j for *_, j in sorted(jobs, key=lambda x: x[:2])]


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
    if not job.total:
        return f"{job.name:<12} {job.note or 'waiting'}"
    frac = min(job.done / job.total, 1.0) if job.total else 0.0
    fill = int(frac * width)
    s = f"{job.name:<12} [{'#' * fill}{'.' * (width - fill)}] {int(frac * 1000) / 10:5.1f}%  {job.done:,}/{job.total:,}"
    if job.finished:
        s += "  finished"
    elif job.idle_s > STALE_S:
        s += f"  NO ACTIVITY for {fmt_time(job.idle_s)}"
    elif job.rate > 0:
        s += f"  {job.rate:.2f} {job.unit}/s  about {fmt_time((job.total - job.done) / job.rate)} left"
    if job.note:
        s += f"  {job.note}"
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
    ap.add_argument("--only", metavar="NAME", help="only jobs whose name contains this, e.g. train")
    ap.add_argument("--all", action="store_true", help="also show finished jobs")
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
            jobs = log_jobs(a.log_dir, now)
            if (d := download_job(MANIFEST_DIR / "fetch_state.sqlite", a.list, now)):
                jobs.insert(0, d)
            if a.only:
                jobs = [j for j in jobs if a.only.replace("-", " ").lower() in j.name.lower()]
            for j in jobs:
                speed.update(j, now)
            lines = [render(j) for j in jobs if a.all or not j.finished] or ["nothing running" if jobs else "no jobs found"]
            stamp = time.strftime("%H:%M:%S")
            if plain:
                print("\n".join(f"{stamp}  {s}" for s in lines), flush=True)
            else:
                up = f"\x1b[{drawn}A" if drawn else ""
                body = "\n".join(f"\x1b[2K{s}" for s in [*lines, f"updated {stamp}, Ctrl+C closes this view only"])
                print(up + body + "\x1b[J", flush=True)  # the list may have become shorter
                drawn = len(lines) + 1
            if a.once or (a.exit_when_done and all(j.finished or j.idle_s > STALE_S for j in jobs)):
                return 0
            time.sleep(a.every)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
