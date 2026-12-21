"""Polite, resumable downloader for Karaoke Mugen media from kara.moe + audio extraction.

We are a guest on a volunteer-run server, so:
  * few concurrent downloads (default 2), optional global bandwidth cap (``--max-mbps``)
  * generic descriptive User-Agent, no personal info
  * HTTP 429/503 or ``Retry-After`` honoured by ALL workers at once (shared cool-down: every worker
    pauses before its next request) and the number of concurrent downloads is halved; repeated
    connection resets/timeouts lower it too. It creeps back up after 5 quiet minutes (``Throttle``)
  * a finished file is never fetched again; partial files resume via HTTP Range into ``.part``
  * MP4s (88% of the catalogue's bytes) fetch only their audio track with multi-range requests,
    typically 3-15% of the file (see ``mp4audio``; the first range read also gives the file size,
    so there is no HEAD); other containers are downloaded whole
  * the final size is checked against ``medias[0].filesize`` from kara.json

State lives in one SQLite file (``MANIFEST_DIR/fetch_state.sqlite``), one row per kid, so a crash
or Ctrl-C is harmless: re-running continues where it stopped.

    uv run python -m kugiri.data.fetch --list data/ja.txt --sample 200 --seed 0 --dry-run
    uv run python -m kugiri.data.fetch --list data/ja.txt --sample 200 --seed 0
    uv run python -m kugiri.data.fetch --status
"""

from __future__ import annotations

import argparse
import contextlib
import email.utils
import json
import logging
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import requests
from tqdm import tqdm

from kugiri.config import (
    AUDIO_DIR,
    DATA_DIR,
    KARA_MOE_DOWNLOADS,
    KMBASE_DIR,
    MANIFEST_DIR,
    MEDIA_DIR,
)

from kugiri.data.mp4audio import (NotApplicable, RangeError, SizeMismatch, fetch_audio_only,
                                  is_mp4)
from kugiri.keepawake import keep_awake

log = logging.getLogger("kugiri.fetch")

USER_AGENT = "kugiri-dataset-fetcher/0.1 (research; non-commercial)"
CHUNK = 128 * 1024
TIMEOUT = (15, 60)  # connect, read
MAX_RETRY_AFTER = 3600.0

PENDING, DOWNLOADING, DOWNLOADED, EXTRACTED, FAILED = (
    "pending",
    "downloading",
    "downloaded",
    "extracted",
    "failed",
)
STATUSES = (PENDING, DOWNLOADING, DOWNLOADED, EXTRACTED, FAILED)

# Allowed status transitions (same-state "transitions" are always allowed: progress updates).
ALLOWED: dict[str, set[str]] = {
    PENDING: {DOWNLOADING, DOWNLOADED, FAILED},
    DOWNLOADING: {PENDING, DOWNLOADED, FAILED},
    DOWNLOADED: {DOWNLOADING, EXTRACTED, FAILED},
    EXTRACTED: {PENDING},  # only to repair: audio file vanished
    FAILED: {PENDING, DOWNLOADING, DOWNLOADED},
}


# --------------------------------------------------------------------------------------------
# kara.json entries
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    kid: str
    filename: str
    filesize: int
    duration_s: float = 0.0


def load_entry(kara_json: Path) -> Entry | None:
    """Read medias[0] of a *.kara.json. Returns None (with a warning) if it has no media."""
    try:
        d = json.loads(kara_json.read_text(encoding="utf-8"))
        m = d["medias"][0]
        kid = d.get("data", {}).get("kid") or kara_json.name.removesuffix(".kara.json")
        return Entry(kid, m["filename"], int(m["filesize"]), float(m.get("duration") or 0))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        log.warning("skipping %s: %s", kara_json, e)
        return None


def kid_from_rel(rel: str) -> str:
    return Path(rel.strip()).name.removesuffix(".kara.json")


def read_list(list_path: Path) -> list[str]:
    """Relative paths (to KMBASE_DIR) of kara.json files, blank lines ignored, order kept."""
    return [ln.strip() for ln in list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def select_kids(
    rels: list[str],
    *,
    kids: list[str] | None = None,
    sample: int | None = None,
    seed: int = 0,
    limit: int | None = None,
) -> list[str]:
    """Pick relative paths. ``--kids`` filters, ``--sample`` is reproducible, ``--limit`` truncates."""
    if kids:
        wanted = set(kids)
        rels = [r for r in rels if kid_from_rel(r) in wanted]
    if sample is not None and sample < len(rels):
        rels = random.Random(seed).sample(sorted(rels), sample)
        rels.sort()
    if limit is not None:
        rels = rels[:limit]
    return rels


# --------------------------------------------------------------------------------------------
# SQLite state
# --------------------------------------------------------------------------------------------

_COLUMNS = {
    "kid": "TEXT PRIMARY KEY",
    "filename": "TEXT NOT NULL",
    "status": "TEXT NOT NULL",
    "bytes": "INTEGER NOT NULL DEFAULT 0",  # bytes actually on disk / downloaded
    "expected_bytes": "INTEGER",  # medias[0].filesize from kara.json
    "error": "TEXT",
    "attempts": "INTEGER NOT NULL DEFAULT 0",
    "range_supported": "INTEGER",  # 1/0/NULL (unknown)
    "mode": "TEXT",  # 'audio' (audio track only, MP4) or 'full' (whole media file)
    "download_s": "REAL",
    "audio_path": "TEXT",
    "sample_rate": "INTEGER",
    "channels": "INTEGER",
    "codec": "TEXT",
    "duration_s": "REAL",
    "created_at": "TEXT",
    "updated_at": "TEXT",
    "downloaded_at": "TEXT",
    "extracted_at": "TEXT",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class InvalidTransition(Exception):
    pass


class State:
    """Thread-safe wrapper around the SQLite state file."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            cols = ", ".join(f"{k} {v}" for k, v in _COLUMNS.items())
            self._db.execute(f"CREATE TABLE IF NOT EXISTS files ({cols})")
            have = {r[1] for r in self._db.execute("PRAGMA table_info(files)")}
            for k, v in _COLUMNS.items():  # migrate state files made by older versions
                if k not in have:
                    self._db.execute(f"ALTER TABLE files ADD COLUMN {k} {v}")
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_status ON files(status)")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def ensure(self, entries: list[Entry]) -> None:
        """Insert unseen kids as pending; refresh expected size/filename of existing rows."""
        ts = now_iso()
        with self._lock:
            for e in entries:
                self._db.execute(
                    "INSERT OR IGNORE INTO files(kid, filename, status, expected_bytes, created_at,"
                    " updated_at) VALUES (?,?,?,?,?,?)",
                    (e.kid, e.filename, PENDING, e.filesize, ts, ts),
                )
                self._db.execute(
                    "UPDATE files SET filename=?, expected_bytes=? WHERE kid=?",
                    (e.filename, e.filesize, e.kid),
                )
            self._db.commit()

    def get(self, kid: str) -> dict | None:
        with self._lock:
            r = self._db.execute("SELECT * FROM files WHERE kid=?", (kid,)).fetchone()
        return dict(r) if r else None

    def all(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT * FROM files ORDER BY kid")]

    def update(self, kid: str, status: str | None = None, **fields) -> None:
        """Update a row; if ``status`` is given the transition must be allowed."""
        bad = set(fields) - set(_COLUMNS)
        if bad:
            raise KeyError(f"unknown column(s): {sorted(bad)}")
        with self._lock:
            row = self.get(kid)
            if row is None:
                raise KeyError(kid)
            if status is not None:
                if status not in STATUSES:
                    raise ValueError(f"unknown status {status!r}")
                if status != row["status"] and status not in ALLOWED[row["status"]]:
                    raise InvalidTransition(f"{kid}: {row['status']} -> {status}")
                fields["status"] = status
            fields["updated_at"] = now_iso()
            sets = ", ".join(f"{k}=?" for k in fields)
            self._db.execute(f"UPDATE files SET {sets} WHERE kid=?", (*fields.values(), kid))
            self._db.commit()

    def bump_attempts(self, kid: str) -> None:
        with self._lock:
            self._db.execute("UPDATE files SET attempts=attempts+1 WHERE kid=?", (kid,))
            self._db.commit()

    def summary(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT status, COUNT(*) n, COALESCE(SUM(bytes),0) b,"
                " COALESCE(SUM(expected_bytes),0) e, COALESCE(SUM(duration_s),0) d"
                " FROM files GROUP BY status"
            ).fetchall()
        return [dict(r) for r in rows]


# --------------------------------------------------------------------------------------------
# Politeness helpers
# --------------------------------------------------------------------------------------------


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Retry-After is either delta-seconds or an HTTP-date. Returns seconds (>=0) or None."""
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if re.fullmatch(r"\d+(\.\d+)?", value):
        return float(value)
    try:
        dt = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (dt - now).total_seconds())


def backoff_delay(attempt: int, retry_after: float | None, base: float = 5.0, cap: float = 600.0,
                  jitter: Callable[[], float] = lambda: random.random() * 0.25) -> float:
    """Exponential backoff (base * 2**attempt, capped); never shorter than the server's Retry-After."""
    delay = min(cap, base * (2**attempt))
    if retry_after is not None:
        delay = max(delay, min(retry_after, MAX_RETRY_AFTER))
    return delay * (1.0 + jitter())


class RateLimiter:
    """Global byte-rate cap shared by all workers (None/0 = unlimited)."""

    def __init__(self, mbps: float | None, clock=time.monotonic, sleep=time.sleep):
        self.rate = (mbps * 1e6 / 8.0) if mbps else 0.0  # bytes per second
        self._lock = threading.Lock()
        self._next = 0.0
        self._clock, self._sleep = clock, sleep

    def consume(self, n: int) -> None:
        if not self.rate:
            return
        with self._lock:
            now = self._clock()
            start = max(self._next, now)
            self._next = start + n / self.rate
            wait = start - now
        if wait > 0:
            self._sleep(wait)


class Cooldown:
    """Shared 'server asked us to back off' deadline: every worker waits for it."""

    def __init__(self, clock=time.monotonic):
        self._until = 0.0
        self._lock = threading.Lock()
        self._clock = clock

    def set(self, seconds: float) -> None:
        with self._lock:
            self._until = max(self._until, self._clock() + seconds)

    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self._until - self._clock())

    # Hooks used by download_with_retries; ``Throttle`` also lowers the concurrency.
    def pause(self, seconds: float, reason: str) -> None:
        log.warning("server asked us to slow down (%s): ALL workers pause %.0fs", reason, seconds)
        self.set(seconds)

    def note_reset(self, reason: str) -> None:
        """A connection reset / timeout / 5xx happened."""

    def note_ok(self) -> None:
        """A file finished fine."""


# --------------------------------------------------------------------------------------------
# HTTP download with Range resume
# --------------------------------------------------------------------------------------------


class Interrupted(Exception):
    pass


class RetryableHTTP(Exception):
    def __init__(self, msg: str, retry_after: float | None = None, status: int | None = None):
        super().__init__(msg)
        self.retry_after = retry_after
        self.status = status  # None for a truncated body


class PermanentHTTP(Exception):
    pass


class Throttle(Cooldown):
    """Shared back-off + adaptive concurrency for all workers.

    * ``pause``: a 429/503/Retry-After sets the shared cool-down (every worker waits before its next
      request) and HALVES the allowed concurrency (once per cool-down, not once per worker).
    * ``note_reset``: ``reset_threshold`` connection errors within ``reset_window`` seconds pause
      everyone ``reset_pause`` seconds and lower the concurrency by one.
    * ``note_ok``: after ``recover_after`` seconds without an incident, concurrency creeps back up by
      one per quiet period, up to ``max_limit``.
    ``slot()`` is the gate: at most ``limit`` downloads hold a slot (extraction does not).
    """

    def __init__(self, max_limit: int, *, min_limit: int = 1, reset_threshold: int = 3,
                 reset_window: float = 120.0, reset_pause: float = 30.0,
                 recover_after: float = 300.0, clock=time.monotonic):
        super().__init__(clock)
        self.max_limit = max(1, max_limit)
        self.min_limit = max(1, min(min_limit, self.max_limit))
        self.limit = self.max_limit
        self.reset_threshold, self.reset_window = reset_threshold, reset_window
        self.reset_pause, self.recover_after = reset_pause, recover_after
        self._cv = threading.Condition()
        self._active = 0
        self._resets: list[float] = []
        self._last_incident = -1e18

    # -- gate ----------------------------------------------------------------------------
    @contextlib.contextmanager
    def slot(self, stop: threading.Event | None = None):
        with self._cv:
            while self._active >= self.limit:
                if stop is not None and stop.is_set():
                    raise Interrupted()
                self._cv.wait(1.0)
            self._active += 1
        try:
            yield
        finally:
            with self._cv:
                self._active -= 1
                self._cv.notify_all()

    def _set_limit(self, new: int, why: str) -> None:
        with self._cv:
            old, self.limit = self.limit, max(self.min_limit, min(self.max_limit, new))
            if self.limit != old:
                log.warning("concurrency %d -> %d (%s)", old, self.limit, why)
            self._cv.notify_all()

    # -- incidents -----------------------------------------------------------------------
    def pause(self, seconds: float, reason: str) -> None:
        fresh = self.remaining() <= 0  # many workers see the same 429: lower only once
        super().pause(seconds, reason)
        with self._cv:
            self._last_incident = self._clock()
        if fresh:
            self._set_limit(self.limit // 2, reason)

    def note_reset(self, reason: str) -> None:
        now = self._clock()
        with self._cv:
            self._resets = [t for t in self._resets if now - t < self.reset_window] + [now]
            storm = len(self._resets) >= self.reset_threshold and self.remaining() <= 0
            if storm:
                n, self._resets = len(self._resets), []
        if storm:
            why = f"{n} connection errors within {self.reset_window:.0f}s, last: {reason[:80]}"
            log.warning("repeated connection errors: ALL workers pause %.0fs", self.reset_pause)
            self.set(self.reset_pause)
            with self._cv:
                self._last_incident = now
            self._set_limit(self.limit - 1, why)

    def note_ok(self) -> None:
        now = self._clock()
        with self._cv:
            due = self.limit < self.max_limit and now - self._last_incident >= self.recover_after
            if due:
                self._last_incident = now  # one step per quiet period
        if due:
            self._set_limit(self.limit + 1, f"no incident for {self.recover_after:.0f}s")


@dataclass
class HeadInfo:
    length: int | None
    accept_ranges: bool


@dataclass
class DownloadResult:
    size: int  # bytes in the finished file
    resumed_from: int = 0
    range_supported: bool | None = None
    restarted: bool = False


def raise_for_code(code: int, headers) -> None:
    if code in (429, 503) or code >= 500:
        raise RetryableHTTP(f"HTTP {code}", parse_retry_after(headers.get("Retry-After")), code)
    if code >= 400:
        raise PermanentHTTP(f"HTTP {code}")


def _check_status(resp) -> None:
    raise_for_code(resp.status_code, resp.headers)


def head_info(session, url: str, timeout=TIMEOUT) -> HeadInfo:
    """HEAD the URL; a server that rejects HEAD is treated as 'no Range, unknown length'."""
    resp = session.head(url, headers={"Accept-Encoding": "identity"}, allow_redirects=True,
                        timeout=timeout)
    with contextlib.closing(resp):
        if resp.status_code in (405, 501):
            return HeadInfo(None, False)
        _check_status(resp)
        cl = resp.headers.get("Content-Length")
        ranges = (resp.headers.get("Accept-Ranges") or "").lower()
        return HeadInfo(int(cl) if cl and cl.isdigit() else None, "bytes" in ranges)


_CR = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


def download_attempt(
    session,
    url: str,
    part: Path,
    *,
    limiter: RateLimiter | None = None,
    stop: threading.Event | None = None,
    on_bytes: Callable[[int], None] | None = None,
    timeout=TIMEOUT,
) -> DownloadResult:
    """One attempt: HEAD, then GET (with Range if a usable ``.part`` exists) into ``part``.

    Raises RetryableHTTP / requests exceptions (retry later; the partial file is kept so the next
    attempt resumes), PermanentHTTP, or Interrupted.
    """
    part.parent.mkdir(parents=True, exist_ok=True)
    head = head_info(session, url, timeout)
    existing = part.stat().st_size if part.exists() else 0
    restarted = False

    if existing:
        if head.length is not None and existing == head.length:
            return DownloadResult(existing, existing, head.accept_ranges)  # already complete
        if not head.accept_ranges or (head.length is not None and existing > head.length):
            log.info("cannot resume %s (range=%s); restarting", part.name, head.accept_ranges)
            part.unlink()
            existing, restarted = 0, True

    for _ in range(2):  # second pass only after a 416 / bad 206
        headers = {"Accept-Encoding": "identity"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        resp = session.get(url, headers=headers, stream=True, timeout=timeout)
        with contextlib.closing(resp):
            if resp.status_code == 416 and existing:
                part.unlink(missing_ok=True)
                existing, restarted = 0, True
                continue
            _check_status(resp)
            expect_total: int | None = head.length
            if resp.status_code == 206:
                m = _CR.match(resp.headers.get("Content-Range", ""))
                if not m or int(m.group(1)) != existing:
                    part.unlink(missing_ok=True)
                    existing, restarted = 0, True
                    continue
                if m.group(3) != "*":
                    expect_total = int(m.group(3))
                mode = "ab"
            else:  # 200: full body (server ignored Range, or no Range requested)
                if existing:
                    restarted = True
                existing = 0
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    expect_total = int(cl)
                mode = "wb"
            with open(part, mode) as f:
                for chunk in resp.iter_content(CHUNK):
                    if stop is not None and stop.is_set():
                        raise Interrupted()
                    if not chunk:
                        continue
                    f.write(chunk)
                    if on_bytes:
                        on_bytes(len(chunk))
                    if limiter:
                        limiter.consume(len(chunk))
            size = part.stat().st_size
            if expect_total is not None and size < expect_total:
                raise RetryableHTTP(f"truncated body: {size}/{expect_total} bytes")
            return DownloadResult(size, existing if mode == "ab" else 0, head.accept_ranges,
                                  restarted)
    raise PermanentHTTP("server keeps rejecting Range requests")  # pragma: no cover


RETRYABLE_EXC = (
    RetryableHTTP,
    RangeError,
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def download_with_retries(
    session,
    url: str,
    part: Path,
    *,
    limiter: RateLimiter | None = None,
    cooldown: Cooldown | None = None,
    stop: threading.Event | None = None,
    on_bytes: Callable[[int], None] | None = None,
    max_retries: int = 6,
    backoff_base: float = 5.0,
    backoff_cap: float = 600.0,
    sleep: Callable[[float], None] | None = None,
    attempt_fn: Callable[[], object] | None = None,
) -> DownloadResult:
    """``download_attempt`` (or ``attempt_fn``) + shared cool-down and exponential backoff."""
    stop = stop or threading.Event()
    sleep = sleep or (lambda s: stop.wait(s))
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        if cooldown:
            wait = cooldown.remaining()
            if wait > 0:
                log.info("cool-down: waiting %.0fs", wait)
                sleep(wait)
        if stop.is_set():
            raise Interrupted()
        try:
            if attempt_fn is not None:
                return attempt_fn()
            return download_attempt(session, url, part, limiter=limiter, stop=stop,
                                    on_bytes=on_bytes)
        except RETRYABLE_EXC as e:
            last = e
            if attempt == max_retries:
                break
            ra = e.retry_after if isinstance(e, RetryableHTTP) else None
            delay = backoff_delay(attempt, ra, backoff_base, backoff_cap)
            log.warning("%s: %s; retry %d/%d in %.0fs", part.name, e, attempt + 1, max_retries,
                        delay)
            if cooldown:
                status = e.status if isinstance(e, RetryableHTTP) else None
                if status in (429, 503) or ra is not None:
                    # the server asked for a pause: ALL workers wait and concurrency drops
                    cooldown.pause(delay, f"HTTP {status}" + (f", Retry-After {ra:.0f}s" if ra else ""))
                elif not isinstance(e, (RetryableHTTP, RangeError)) or (status or 0) >= 500:
                    cooldown.note_reset(f"{type(e).__name__}: {e}")  # reset/timeout/5xx
            sleep(delay)
    raise RetryableHTTP(f"gave up after {max_retries} retries: {last}")


# --------------------------------------------------------------------------------------------
# ffprobe / ffmpeg
# --------------------------------------------------------------------------------------------


@dataclass
class Probe:
    sample_rate: int
    channels: int
    codec: str
    duration_s: float


def probe_audio(path: Path) -> Probe:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels,duration:format=duration",
        "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    streams = d.get("streams") or []
    if not streams:
        raise RuntimeError("no audio stream")
    s = streams[0]
    dur = s.get("duration") or d.get("format", {}).get("duration")
    return Probe(int(s["sample_rate"]), int(s["channels"]), s.get("codec_name", "?"),
                 float(dur) if dur else 0.0)


def extract_flac(video: Path, out: Path, probe: Probe | None = None) -> Probe:
    """Mono FLAC at the source sample rate (no resampling). Written atomically."""
    probe = probe or probe_audio(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video),
        "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(probe.sample_rate),
        "-sample_fmt", "s16", "-c:a", "flac", "-f", "flac", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {r.stderr.strip()[-500:]}")
    os.replace(tmp, out)
    return probe


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


@dataclass
class FetchConfig:
    media_dir: Path = MEDIA_DIR
    audio_dir: Path = AUDIO_DIR
    base_url: str = KARA_MOE_DOWNLOADS
    workers: int = 2
    max_mbps: float | None = None
    keep_video: bool = False
    audio_only: bool = True  # MP4: fetch only the audio track via Range requests
    retry_failed: bool = False
    accept_mismatch: bool = False
    max_retries: int = 6
    backoff_base: float = 5.0
    user_agent: str = USER_AGENT


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        return str(p)


class Fetcher:
    def __init__(
        self,
        state: State,
        cfg: FetchConfig | None = None,
        *,
        session_factory: Callable[[], requests.Session] | None = None,
        extract: Callable[[Path, Path], Probe] = extract_flac,
        sleep: Callable[[float], None] | None = None,
        on_bytes: Callable[[int], None] | None = None,
    ):
        self.state = state
        self.cfg = cfg or FetchConfig()
        self.stop = threading.Event()
        self.limiter = RateLimiter(self.cfg.max_mbps)
        self.cooldown = Throttle(max(1, self.cfg.workers))
        self._tls = threading.local()
        self._session_factory = session_factory or self._default_session
        self._extract = extract
        self._sleep = sleep
        self._on_bytes = on_bytes

    def _default_session(self) -> requests.Session:
        s = requests.Session()
        s.headers["User-Agent"] = self.cfg.user_agent
        return s

    def session(self):
        if not hasattr(self._tls, "s"):
            self._tls.s = self._session_factory()
        return self._tls.s

    def _pace(self) -> None:
        """Called before every range request: wait out a shared cool-down (any worker's 429)."""
        w = self.cooldown.remaining()
        if w > 0:
            log.debug("cool-down: request waits %.0fs", w)
            (self._sleep or self.stop.wait)(w)
        if self.stop.is_set():
            raise Interrupted()

    # -- paths ---------------------------------------------------------------------------
    def url(self, e: Entry) -> str:
        return f"{self.cfg.base_url}/medias/{quote(e.filename)}"

    def media_path(self, e: Entry) -> Path:
        return self.cfg.media_dir / e.filename

    def audio_src_path(self, e: Entry) -> Path:
        """Audio-only MP4 made by ``fetch_audio_only``."""
        return self.cfg.media_dir / f"{Path(e.filename).stem}.audio.mp4"

    def audio_path(self, e: Entry) -> Path:
        return self.cfg.audio_dir / f"{e.kid}.flac"

    # -- one file ------------------------------------------------------------------------
    def process(self, e: Entry) -> str:
        """Bring one kid as far as possible. Returns a short outcome string."""
        st, kid = self.state, e.kid
        row = st.get(kid)
        media, audio = self.media_path(e), self.audio_path(e)

        if row["status"] == EXTRACTED:
            if audio.exists():
                return "skipped"
            st.update(kid, PENDING, audio_path=None)  # audio vanished: redo
            row = st.get(kid)

        if row["status"] == FAILED:
            mismatch_ok = (
                self.cfg.accept_mismatch and (row["error"] or "").startswith("size_mismatch")
                and media.exists()
            )
            if not (self.cfg.retry_failed or mismatch_ok):
                return "skipped-failed"

        try:
            if self.cfg.audio_only and is_mp4(e.filename) and row.get("mode") != "full":
                src = self.audio_src_path(e)
                if src.exists():  # finished earlier (maybe a crash before the DB update)
                    st.update(kid, DOWNLOADED, error=None)
                    return self._extract_audio(e, src, audio)
                ok = self._download_audio(e, src)
                if ok is True:
                    return self._extract_audio(e, src, audio)
                if ok is False:
                    return "failed"
                # None: not possible for this file, fall through to the whole file
            have = media.stat().st_size if media.exists() else None
            if have is not None and (have == e.filesize or self.cfg.accept_mismatch):
                # Finished earlier (maybe a crash before the DB update): never re-download.
                st.update(kid, DOWNLOADED, bytes=have, error=None)
            else:
                if have is not None:
                    media.unlink()  # stale/mismatched leftover
                if not self._download(e, media):
                    return "failed"
            return self._extract_audio(e, media, audio)
        except Interrupted:
            return "interrupted"
        except Exception as ex:  # noqa: BLE001 - record, keep going with other files
            log.exception("%s: unexpected error", kid)
            self._fail(kid, f"unexpected: {ex!r}")
            return "failed"

    def _fail(self, kid: str, msg: str, **fields) -> None:
        log.error("%s: %s", kid, msg)
        self.state.update(kid, FAILED, error=msg[:500], **fields)

    def _download(self, e: Entry, media: Path) -> bool:
        with self.cooldown.slot(self.stop):
            return self._download_slot(e, media)

    def _download_slot(self, e: Entry, media: Path) -> bool:
        st, kid = self.state, e.kid
        part = media.with_name(media.name + ".part")
        st.update(kid, DOWNLOADING, error=None)
        st.bump_attempts(kid)
        t0 = time.monotonic()
        try:
            res = download_with_retries(
                self.session(), self.url(e), part,
                limiter=self.limiter, cooldown=self.cooldown, stop=self.stop,
                on_bytes=self._on_bytes, max_retries=self.cfg.max_retries,
                backoff_base=self.cfg.backoff_base, sleep=self._sleep,
            )
        except Interrupted:
            raise
        except PermanentHTTP as ex:
            self._fail(kid, f"http: {ex}")
            return False
        except (*RETRYABLE_EXC,) as ex:
            self._fail(kid, f"network: {ex}", bytes=part.stat().st_size if part.exists() else 0)
            return False
        dt = time.monotonic() - t0
        if res.range_supported is not None:
            st.update(kid, range_supported=int(res.range_supported))
        os.replace(part, media)
        fetched = res.size - res.resumed_from
        log.info("%s: %.1f MB in %.1fs (%.2f MB/s)%s", kid, fetched / 1e6, dt,
                 fetched / 1e6 / max(dt, 1e-6),
                 f", resumed from {res.resumed_from}" if res.resumed_from else "")
        if res.size != e.filesize:
            # Keep the file but do not trust it: KM may have updated the media; record both.
            self._fail(kid, f"size_mismatch: expected {e.filesize} got {res.size}",
                       bytes=res.size, download_s=dt)
            return False
        st.update(kid, DOWNLOADED, bytes=res.size, download_s=dt, downloaded_at=now_iso())
        self.cooldown.note_ok()
        return True

    def _download_audio(self, e: Entry, out: Path) -> bool | None:
        """Audio track only. True = done, False = failed (recorded), None = use the full file."""
        with self.cooldown.slot(self.stop):
            return self._download_audio_slot(e, out)

    def _download_audio_slot(self, e: Entry, out: Path) -> bool | None:
        st, kid = self.state, e.kid
        url = self.url(e)
        st.update(kid, DOWNLOADING, error=None)
        st.bump_attempts(kid)
        t0 = time.monotonic()
        expect = None if self.cfg.accept_mismatch else e.filesize
        try:
            def attempt():
                # no HEAD: the first range read returns the real size (Content-Range) and a server
                # that ignores Range answers 200, which fetch_audio_only turns into NotApplicable
                return fetch_audio_only(
                    self.session(), url, expect, out, timeout=TIMEOUT, stop=self.stop,
                    on_bytes=self._on_bytes, limiter=self.limiter, check_status=raise_for_code,
                    pace=self._pace,
                )

            res = download_with_retries(
                self.session(), url, out, cooldown=self.cooldown, stop=self.stop,
                max_retries=self.cfg.max_retries, backoff_base=self.cfg.backoff_base,
                sleep=self._sleep, attempt_fn=attempt,
            )
        except Interrupted:
            raise
        except NotApplicable as ex:
            log.info("%s: audio-only not possible (%s); fetching the whole file", kid, ex)
            st.update(kid, PENDING, mode="full")
            return None
        except SizeMismatch as ex:
            self._fail(kid, str(ex))
            return False
        except PermanentHTTP as ex:
            self._fail(kid, f"http: {ex}")
            return False
        except (*RETRYABLE_EXC,) as ex:
            self._fail(kid, f"network: {ex}")
            return False
        dt = time.monotonic() - t0
        log.info("%s: audio-only %.1f of %.1f MB (%d requests, %.1f MB on the wire) in %.1fs", kid,
                 res.fetched / 1e6, res.total / 1e6, res.requests, res.wire_bytes / 1e6, dt)
        st.update(kid, DOWNLOADED, mode="audio", bytes=res.fetched, range_supported=1,
                  download_s=dt, downloaded_at=now_iso())
        self.cooldown.note_ok()
        return True

    def _extract_audio(self, e: Entry, media: Path, audio: Path) -> str:
        st, kid = self.state, e.kid
        try:
            probe = self._extract(media, audio)
        except Exception as ex:  # noqa: BLE001
            self._fail(kid, f"extract: {ex}")
            return "failed"
        st.update(
            kid, EXTRACTED, audio_path=_rel(audio), sample_rate=probe.sample_rate,
            channels=probe.channels, codec=probe.codec, duration_s=probe.duration_s,
            extracted_at=now_iso(), error=None,
        )
        if not self.cfg.keep_video:
            media.unlink(missing_ok=True)
        return "extracted"

    # -- many files ----------------------------------------------------------------------
    def run(self, entries: list[Entry]) -> dict[str, int]:
        self.state.ensure(entries)
        counts: dict[str, int] = {}
        pool = ThreadPoolExecutor(max_workers=max(1, self.cfg.workers), thread_name_prefix="dl")
        futs = [pool.submit(self._guarded, e) for e in entries]
        try:
            for f in as_completed(futs):
                r = f.result()
                counts[r] = counts.get(r, 0) + 1
        except KeyboardInterrupt:
            log.warning("Ctrl-C: stopping after current chunks; partial files are kept (resumable)")
            self.stop.set()
            for f in futs:
                f.cancel()
            pool.shutdown(wait=True)
            raise
        pool.shutdown(wait=True)
        return counts

    def _guarded(self, e: Entry) -> str:
        if self.stop.is_set():
            return "interrupted"
        return self.process(e)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def state_path() -> Path:
    return MANIFEST_DIR / "fetch_state.sqlite"


def load_entries(rels: list[str], base: Path = KMBASE_DIR) -> list[Entry]:
    out = []
    for r in rels:
        e = load_entry(base / r)
        if e:
            out.append(e)
    return out


AUDIO_BYTES_PER_S = 24_000  # rough estimate of an MP4 audio track (192 kbit/s)


def expected_bytes(e: Entry, audio_only: bool = True) -> int:
    """What we expect to download for ``e`` (an estimate when fetching the audio track only)."""
    if audio_only and is_mp4(e.filename):
        guess = int(e.duration_s * AUDIO_BYTES_PER_S) if e.duration_s else e.filesize // 10
        return min(e.filesize, guess)
    return e.filesize


def remaining_bytes(entries: list[Entry], state: State | None,
                    audio_only: bool = False) -> tuple[int, int]:
    """(count, expected bytes) of entries whose audio is not yet extracted."""
    done = set()
    if state is not None:
        done = {r["kid"] for r in state.all() if r["status"] == EXTRACTED}
    todo = [e for e in entries if e.kid not in done]
    return len(todo), sum(expected_bytes(e, audio_only) for e in todo)


def print_status(state: State) -> None:
    rows = {r["status"]: r for r in state.summary()}
    print(f"{'status':<12}{'files':>8}{'on-disk GB':>12}{'expected GB':>13}{'audio hours':>13}")
    tot_n = 0
    for s in STATUSES:
        r = rows.get(s)
        if not r:
            continue
        tot_n += r["n"]
        print(f"{s:<12}{r['n']:>8}{r['b'] / 1e9:>12.2f}{r['e'] / 1e9:>13.2f}{r['d'] / 3600:>13.2f}")
    print(f"{'total':<12}{tot_n:>8}")
    failed = [r for r in state.all() if r["status"] == FAILED]
    for r in failed[:10]:
        print(f"  FAILED {r['kid']}: {r['error']} (attempts={r['attempts']})")
    if len(failed) > 10:
        print(f"  ... and {len(failed) - 10} more failed")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--list", type=Path, default=DATA_DIR / "ja.txt",
                   help="file of kara.json paths relative to the karaokebase clone")
    p.add_argument("--limit", type=int, help="first N of the (filtered/sampled) list")
    p.add_argument("--sample", type=int, help="reproducible random subset of N songs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kids", help="comma-separated kids (restrict/choose songs)")
    p.add_argument("--workers", type=int, default=2, help="concurrent downloads (default 2)")
    p.add_argument("--max-mbps", type=float, default=None,
                   help="total bandwidth cap in megabits/s across workers (default unlimited)")
    p.add_argument("--keep-video", action="store_true", help="keep the video after extraction")
    p.add_argument("--full-media", action="store_true",
                   help="always download whole files (default: MP4s fetch only their audio track)")
    p.add_argument("--retry-failed", action="store_true", help="retry rows marked failed")
    p.add_argument("--accept-mismatch", action="store_true",
                   help="accept files whose size differs from kara.json (media updated by KM)")
    p.add_argument("--dry-run", action="store_true", help="count + expected GB, no network")
    p.add_argument("--status", action="store_true", help="print summary from SQLite and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sp = state_path()

    if args.status:
        if not sp.exists():
            print(f"no state file at {sp}")
            return 0
        st = State(sp)
        print_status(st)
        st.close()
        return 0

    kids = [k.strip() for k in args.kids.split(",") if k.strip()] if args.kids else None
    if kids and not args.list.exists():
        rels = [f"karaokes/{k}.kara.json" for k in kids]
    else:
        rels = read_list(args.list)
    rels = select_kids(rels, kids=kids, sample=args.sample, seed=args.seed, limit=args.limit)
    keep_awake()
    entries = load_entries(rels)
    if not entries:
        print("nothing selected")
        return 1

    total = sum(e.filesize for e in entries)
    st = State(sp) if sp.exists() or not args.dry_run else None
    n_todo, b_todo = remaining_bytes(entries, st, audio_only=not args.full_media)
    print(f"selected {len(entries)} songs, {total / 1e9:.2f} GB of media; "
          f"{n_todo} still to fetch (~{b_todo / 1e9:.2f} GB to download)")
    if args.dry_run:
        if st:
            st.close()
        return 0
    if st is None:
        st = State(sp)

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            print(f"{tool} not found on PATH")
            return 2

    cfg = FetchConfig(
        workers=args.workers, max_mbps=args.max_mbps, keep_video=args.keep_video,
        audio_only=not args.full_media,
        retry_failed=args.retry_failed, accept_mismatch=args.accept_mismatch,
    )
    bar = tqdm(total=b_todo, unit="B", unit_scale=True, unit_divisor=1000, desc="fetch")
    lock = threading.Lock()

    def on_bytes(n: int) -> None:
        with lock:
            bar.update(n)

    fetcher = Fetcher(st, cfg, on_bytes=on_bytes)
    try:
        counts = fetcher.run(entries)
    except KeyboardInterrupt:
        bar.close()
        print("interrupted; re-run the same command to continue")
        return 130
    bar.close()
    print("done:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print_status(st)
    st.close()
    return 0 if not counts.get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
