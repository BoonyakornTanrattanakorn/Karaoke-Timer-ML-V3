"""Unit tests for kugiri.data.fetch. No network unless KUGIRI_NET_TESTS=1."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from requests.structures import CaseInsensitiveDict

from kugiri.data import fetch as F

PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes
URL = "https://example.invalid/downloads/medias/x.mp4"


# ---------------------------------------------------------------------------------- fakes
class FakeResp:
    def __init__(self, status=200, headers=None, body=b"", fail_after: int | None = None):
        self.status_code = status
        self.headers = CaseInsensitiveDict(headers or {})
        self._body = body
        self._fail_after = fail_after

    def iter_content(self, n):
        for i in range(0, len(self._body), 1000):
            if self._fail_after is not None and i >= self._fail_after:
                import requests

                raise requests.exceptions.ChunkedEncodingError("boom")
            yield self._body[i : i + 1000]

    def close(self):
        pass


class FakeServer:
    """Serves PAYLOAD; configurable Range support and scripted failures."""

    def __init__(self, payload=PAYLOAD, ranges=True, head_ok=True, script=None):
        self.payload, self.ranges, self.head_ok = payload, ranges, head_ok
        self.script = list(script or [])  # responses to return before behaving normally
        self.calls: list[tuple[str, dict]] = []

    def head(self, url, headers=None, **kw):
        self.calls.append(("HEAD", dict(headers or {})))
        if not self.head_ok:
            return FakeResp(405)
        h = {"Content-Length": str(len(self.payload))}
        if self.ranges:
            h["Accept-Ranges"] = "bytes"
        return FakeResp(200, h)

    def get(self, url, headers=None, stream=True, **kw):
        headers = dict(headers or {})
        self.calls.append(("GET", headers))
        if self.script:
            r = self.script.pop(0)
            if r is not None:
                return r
        rng = headers.get("Range")
        if rng and self.ranges:
            start = int(rng.split("=")[1].split("-")[0])
            if start >= len(self.payload):
                return FakeResp(416)
            body = self.payload[start:]
            return FakeResp(206, {"Content-Range": f"bytes {start}-{len(self.payload)-1}/"
                                  f"{len(self.payload)}", "Content-Length": str(len(body))}, body)
        return FakeResp(200, {"Content-Length": str(len(self.payload))}, self.payload)


# ---------------------------------------------------------------------- Retry-After parsing
def test_retry_after_seconds():
    assert F.parse_retry_after("120") == 120.0
    assert F.parse_retry_after(" 7 ") == 7.0
    assert F.parse_retry_after("0") == 0.0


def test_retry_after_http_date():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    future = (now + timedelta(seconds=90)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    past = (now - timedelta(seconds=90)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    assert F.parse_retry_after(future, now) == pytest.approx(90)
    assert F.parse_retry_after(past, now) == 0.0


@pytest.mark.parametrize("bad", [None, "", "soon", "-5", "12abc"])
def test_retry_after_garbage(bad):
    assert F.parse_retry_after(bad) is None


def test_backoff_is_exponential_and_respects_retry_after():
    nj = lambda: 0.0  # noqa: E731
    assert F.backoff_delay(0, None, base=5, cap=600, jitter=nj) == 5
    assert F.backoff_delay(3, None, base=5, cap=600, jitter=nj) == 40
    assert F.backoff_delay(10, None, base=5, cap=600, jitter=nj) == 600
    assert F.backoff_delay(0, 120, base=5, cap=600, jitter=nj) == 120  # server asked for more
    assert F.backoff_delay(4, 1, base=5, cap=600, jitter=nj) == 80  # backoff already longer


# --------------------------------------------------------------------------- rate limiter
def test_rate_limiter_paces_bytes():
    t = [0.0]
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    lim = F.RateLimiter(8.0, clock=lambda: t[0], sleep=sleep)  # 8 Mbit/s = 1,000,000 B/s
    for _ in range(4):
        lim.consume(500_000)
    # first chunk is free; every later one waits out the previous chunk's 0.5 s of budget
    assert slept == pytest.approx([0.5, 0.5, 0.5])
    assert F.RateLimiter(None).rate == 0


# ----------------------------------------------------------------------------- state machine
def _entry(kid="k1", size=len(PAYLOAD)):
    return F.Entry(kid, f"{kid}.mp4", size, 10.0)


def test_state_transitions(tmp_path):
    st = F.State(tmp_path / "s.sqlite")
    st.ensure([_entry()])
    assert st.get("k1")["status"] == F.PENDING
    st.update("k1", F.DOWNLOADING)
    st.update("k1", F.DOWNLOADING, bytes=10)  # same-state progress update is fine
    st.update("k1", F.DOWNLOADED, bytes=100)
    st.update("k1", F.EXTRACTED, sample_rate=44100)
    with pytest.raises(F.InvalidTransition):
        st.update("k1", F.DOWNLOADING)
    with pytest.raises(F.InvalidTransition):
        st.update("k1", F.FAILED)
    with pytest.raises(KeyError):
        st.update("k1", nonsense=1)
    st.update("k1", F.PENDING)  # repair path
    st.update("k1", F.FAILED, error="x")
    st.update("k1", F.PENDING)
    with pytest.raises(F.InvalidTransition):
        st.update("k1", F.EXTRACTED)  # pending cannot jump to extracted
    st.close()


def test_state_persists_and_ensure_keeps_progress(tmp_path):
    p = tmp_path / "s.sqlite"
    st = F.State(p)
    st.ensure([_entry()])
    st.update("k1", F.DOWNLOADING)
    st.bump_attempts("k1")
    st.close()
    st = F.State(p)
    st.ensure([_entry(size=999)])  # refreshes expected size but does not reset status
    r = st.get("k1")
    assert (r["status"], r["attempts"], r["expected_bytes"]) == (F.DOWNLOADING, 1, 999)
    st.close()


# --------------------------------------------------------------------------- resume logic
def test_fresh_download(tmp_path):
    srv = FakeServer()
    part = tmp_path / "x.part"
    res = F.download_attempt(srv, URL, part)
    assert part.read_bytes() == PAYLOAD
    assert res.resumed_from == 0 and res.range_supported is True


def test_resume_with_range(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD[:30_000])
    srv = FakeServer()
    res = F.download_attempt(srv, URL, part)
    assert part.read_bytes() == PAYLOAD
    assert res.resumed_from == 30_000
    assert srv.calls[1][1]["Range"] == "bytes=30000-"


def test_resume_falls_back_when_server_has_no_range(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(b"garbage-prefix" * 100)
    srv = FakeServer(ranges=False)
    res = F.download_attempt(srv, URL, part)
    assert part.read_bytes() == PAYLOAD
    assert res.restarted and res.range_supported is False
    assert all("Range" not in h for m, h in srv.calls if m == "GET")


def test_resume_when_head_unsupported_restarts(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD[:500])
    srv = FakeServer(head_ok=False)
    res = F.download_attempt(srv, URL, part)
    assert part.read_bytes() == PAYLOAD and res.restarted


def test_server_ignores_range_returns_200(tmp_path):
    """HEAD claims Range support but GET answers 200 with the whole body: must not append."""
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD[:1000])

    class Liar(FakeServer):
        def get(self, url, headers=None, **kw):
            self.calls.append(("GET", dict(headers or {})))
            return FakeResp(200, {"Content-Length": str(len(PAYLOAD))}, PAYLOAD)

    res = F.download_attempt(Liar(), URL, part)
    assert part.read_bytes() == PAYLOAD and res.restarted


def test_complete_part_not_refetched(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD)
    srv = FakeServer()
    F.download_attempt(srv, URL, part)
    assert [m for m, _ in srv.calls] == ["HEAD"]  # no GET at all


def test_416_restarts_from_zero(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD[:500])
    srv = FakeServer(script=[FakeResp(416)])
    F.download_attempt(srv, URL, part)
    assert part.read_bytes() == PAYLOAD


def test_oversized_part_restarts(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(PAYLOAD + b"extra")
    F.download_attempt(FakeServer(), URL, part)
    assert part.read_bytes() == PAYLOAD


def test_mid_stream_failure_keeps_part_then_resumes(tmp_path):
    part = tmp_path / "x.part"
    srv = FakeServer(script=[FakeResp(200, {"Content-Length": str(len(PAYLOAD))}, PAYLOAD,
                                      fail_after=40_000)])
    sleeps: list[float] = []
    res = F.download_with_retries(srv, URL, part, sleep=sleeps.append, backoff_base=1)
    assert part.read_bytes() == PAYLOAD
    assert res.resumed_from >= 40_000 and len(sleeps) == 1


def test_truncated_body_is_retried(tmp_path):
    part = tmp_path / "x.part"
    short = FakeResp(200, {"Content-Length": str(len(PAYLOAD))}, PAYLOAD[:5000])
    srv = FakeServer(script=[short])
    F.download_with_retries(srv, URL, part, sleep=lambda s: None)
    assert part.read_bytes() == PAYLOAD


def test_429_honours_retry_after_and_sets_cooldown(tmp_path):
    part = tmp_path / "x.part"
    srv = FakeServer(script=[FakeResp(429, {"Retry-After": "30"})])
    sleeps: list[float] = []
    cd = F.Cooldown()
    F.download_with_retries(srv, URL, part, cooldown=cd, sleep=sleeps.append, backoff_base=1)
    assert part.read_bytes() == PAYLOAD
    assert sleeps and sleeps[0] >= 30
    assert cd.remaining() > 0


def test_503_then_gives_up(tmp_path):
    srv = FakeServer(script=[FakeResp(503)] * 10)
    with pytest.raises(F.RetryableHTTP):
        F.download_with_retries(srv, URL, tmp_path / "x.part", sleep=lambda s: None,
                                max_retries=2, backoff_base=1)


def test_404_is_permanent_no_retry(tmp_path):
    srv = FakeServer(script=[FakeResp(404)])
    sleeps: list[float] = []
    with pytest.raises(F.PermanentHTTP):
        F.download_with_retries(srv, URL, tmp_path / "x.part", sleep=sleeps.append)
    assert not sleeps


def test_stop_event_interrupts_and_keeps_part(tmp_path):
    part = tmp_path / "x.part"
    stop = threading.Event()
    seen = []

    def on_bytes(n):
        seen.append(n)
        stop.set()

    with pytest.raises(F.Interrupted):
        F.download_attempt(FakeServer(), URL, part, stop=stop, on_bytes=on_bytes)
    assert part.exists() and 0 < part.stat().st_size < len(PAYLOAD)


# ------------------------------------------------------------- Fetcher: size + end to end
def _fetcher(tmp_path, srv, **cfg):
    cfg.setdefault("audio_only", False)  # these tests cover the whole-file path
    st = F.State(tmp_path / "s.sqlite")
    c = F.FetchConfig(media_dir=tmp_path / "media", audio_dir=tmp_path / "audio",
                      base_url="https://example.invalid/downloads", **cfg)

    def fake_extract(video: Path, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"flac")
        return F.Probe(44100, 2, "aac", 12.5)

    return F.Fetcher(st, c, session_factory=lambda: srv, extract=fake_extract,
                     sleep=lambda s: None), st


def test_happy_path_extracts_and_deletes_video(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer())
    e = _entry()
    st.ensure([e])
    assert fe.process(e) == "extracted"
    r = st.get("k1")
    assert r["status"] == F.EXTRACTED and r["bytes"] == len(PAYLOAD)
    assert (r["sample_rate"], r["channels"], r["codec"], r["duration_s"]) == (44100, 2, "aac", 12.5)
    assert r["range_supported"] == 1 and r["attempts"] == 1
    assert not (tmp_path / "media" / "k1.mp4").exists()
    assert not (tmp_path / "media" / "k1.mp4.part").exists()
    assert (tmp_path / "audio" / "k1.flac").exists()


def test_keep_video(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer(), keep_video=True)
    e = _entry()
    st.ensure([e])
    fe.process(e)
    assert (tmp_path / "media" / "k1.mp4").read_bytes() == PAYLOAD


def test_extracted_is_never_redownloaded(tmp_path):
    srv = FakeServer()
    fe, st = _fetcher(tmp_path, srv)
    e = _entry()
    st.ensure([e])
    fe.process(e)
    n = len(srv.calls)
    assert fe.process(e) == "skipped"
    assert len(srv.calls) == n


def test_extracted_but_audio_missing_is_redone(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer())
    e = _entry()
    st.ensure([e])
    fe.process(e)
    (tmp_path / "audio" / "k1.flac").unlink()
    assert fe.process(e) == "extracted"


def test_size_mismatch_kept_as_failed_recording_both(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer())
    e = _entry(size=len(PAYLOAD) + 7)  # kara.json says something else
    st.ensure([e])
    assert fe.process(e) == "failed"
    r = st.get("k1")
    assert r["status"] == F.FAILED
    assert r["bytes"] == len(PAYLOAD) and r["expected_bytes"] == len(PAYLOAD) + 7
    assert r["error"].startswith("size_mismatch")
    assert (tmp_path / "media" / "k1.mp4").exists()  # kept for inspection
    assert not (tmp_path / "audio" / "k1.flac").exists()
    # re-run does not hammer the server again
    assert fe.process(e) == "skipped-failed"


def test_accept_mismatch_proceeds_without_redownload(tmp_path):
    srv = FakeServer()
    fe, st = _fetcher(tmp_path, srv)
    e = _entry(size=len(PAYLOAD) + 7)
    st.ensure([e])
    fe.process(e)
    n = len(srv.calls)
    fe.cfg.accept_mismatch = True
    assert fe.process(e) == "extracted"
    assert len(srv.calls) == n
    assert st.get("k1")["bytes"] == len(PAYLOAD)


def test_resume_after_crash_uses_part_file(tmp_path):
    srv = FakeServer()
    fe, st = _fetcher(tmp_path, srv)
    e = _entry()
    st.ensure([e])
    st.update("k1", F.DOWNLOADING)  # as left by a crashed run
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "k1.mp4.part").write_bytes(PAYLOAD[:20_000])
    assert fe.process(e) == "extracted"
    assert [h.get("Range") for m, h in srv.calls if m == "GET"] == ["bytes=20000-"]


def test_finished_media_without_db_update_is_not_redownloaded(tmp_path):
    srv = FakeServer()
    fe, st = _fetcher(tmp_path, srv)
    e = _entry()
    st.ensure([e])
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "k1.mp4").write_bytes(PAYLOAD)
    assert fe.process(e) == "extracted"
    assert srv.calls == []


def test_http_404_marks_failed(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer(script=[FakeResp(404)]))
    e = _entry()
    st.ensure([e])
    assert fe.process(e) == "failed"
    assert st.get("k1")["error"] == "http: HTTP 404"


def test_extract_failure_keeps_video_and_is_retried_without_download(tmp_path):
    srv = FakeServer()
    fe, st = _fetcher(tmp_path, srv)
    good = fe._extract

    def bad(v, o):
        raise RuntimeError("ffmpeg failed: nope")

    fe._extract = bad
    e = _entry()
    st.ensure([e])
    assert fe.process(e) == "failed"
    assert (tmp_path / "media" / "k1.mp4").exists()
    fe._extract, fe.cfg.retry_failed = good, True
    n = len(srv.calls)
    assert fe.process(e) == "extracted"
    assert len(srv.calls) == n


def test_run_multiple_workers(tmp_path):
    fe, st = _fetcher(tmp_path, FakeServer(), workers=3)
    es = [_entry(f"k{i}") for i in range(6)]
    counts = fe.run(es)
    assert counts == {"extracted": 6}
    assert fe.run(es) == {"skipped": 6}


# ---------------------------------------------------------------- global back-off / Throttle
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_throttle_429_pauses_everyone_and_halves_concurrency_once():
    clk = Clock()
    th = F.Throttle(8, clock=clk)
    th.pause(30, "HTTP 429")
    assert th.remaining() == 30 and th.limit == 4
    th.pause(30, "HTTP 429")  # three more workers see the same 429: no further halving
    th.pause(40, "HTTP 503")
    assert th.limit == 4 and th.remaining() == 40
    clk.t += 41
    th.pause(30, "HTTP 429")  # a new incident after the cool-down halves again
    assert th.limit == 2
    for _ in range(5):
        clk.t += 31
        th.pause(30, "HTTP 429")
    assert th.limit == 1  # never below 1


def test_throttle_connection_resets_lower_concurrency_by_one():
    clk = Clock()
    th = F.Throttle(6, clock=clk, reset_threshold=3, reset_window=60, reset_pause=20)
    th.note_reset("a")
    clk.t += 70  # too far apart: window expires
    th.note_reset("b")
    th.note_reset("c")
    assert th.limit == 6 and th.remaining() == 0
    th.note_reset("d")  # 3 within 60 s
    assert th.limit == 5 and th.remaining() == 20


def test_throttle_recovers_slowly_after_quiet_period():
    clk = Clock()
    th = F.Throttle(4, clock=clk, recover_after=300)
    th.pause(10, "HTTP 429")
    assert th.limit == 2
    th.note_ok()
    assert th.limit == 2  # too soon
    clk.t += 301
    th.note_ok()
    assert th.limit == 3
    th.note_ok()  # one step per quiet period
    assert th.limit == 3
    clk.t += 301
    th.note_ok()
    th.note_ok()
    assert th.limit == 4


def test_throttle_slot_blocks_above_limit_and_interrupts():
    th = F.Throttle(2)
    th.pause(0.0, "HTTP 429")  # limit 1
    assert th.limit == 1
    stop = threading.Event()
    got = []
    with th.slot(stop):
        t = threading.Thread(target=lambda: got.append(_try_slot(th, stop)))
        t.start()
        t.join(0.3)
        assert t.is_alive() and not got  # second worker waits for a free slot
        stop.set()
        t.join(5)
    assert got == ["interrupted"]
    with th.slot():  # slot is free again after the first holder left
        pass


def _try_slot(th, stop):
    try:
        with th.slot(stop):
            return "got"
    except F.Interrupted:
        return "interrupted"


def test_429_without_retry_after_still_pauses_all_workers(tmp_path):
    srv = FakeServer(script=[FakeResp(429)])  # no Retry-After header
    th = F.Throttle(4)
    sleeps: list[float] = []
    F.download_with_retries(srv, URL, tmp_path / "x.part", cooldown=th, sleep=sleeps.append,
                            backoff_base=2)
    assert (tmp_path / "x.part").read_bytes() == PAYLOAD
    assert th.limit == 2 and th.remaining() > 0


def test_connection_resets_count_towards_a_shared_pause(tmp_path):
    import requests

    class Flaky(FakeServer):
        def get(self, url, headers=None, **kw):
            if self.script:
                self.script.pop(0)
                raise requests.ConnectionError("reset by peer")
            return super().get(url, headers, **kw)

    th = F.Throttle(5, reset_threshold=3, reset_pause=15)
    srv = Flaky(script=[None, None, None])
    F.download_with_retries(srv, URL, tmp_path / "x.part", cooldown=th, sleep=lambda s: None,
                            backoff_base=1)
    assert th.limit == 4 and th.remaining() > 0  # 3 resets -> one step down + shared pause
    assert (tmp_path / "x.part").read_bytes() == PAYLOAD


def test_fetcher_workers_share_pause_and_concurrency(tmp_path):
    sleeps: list[float] = []
    fe, st = _fetcher(tmp_path, FakeServer(script=[FakeResp(429)]), workers=4)
    fe._sleep = sleeps.append
    assert fe.cooldown.limit == 4
    e1, e2 = _entry("k1"), _entry("k2")
    st.ensure([e1, e2])
    assert fe.process(e1) == "extracted"
    assert fe.cooldown.limit == 2
    n = len(sleeps)
    fe._pace()  # another worker about to issue a range request waits out the same pause
    assert len(sleeps) == n + 1 and sleeps[-1] > 0
    assert fe.process(e2) == "extracted"


# ------------------------------------------------------------------------ list / selection
def test_select_sample_is_reproducible():
    rels = [f"karaokes/{i:04d}.kara.json" for i in range(500)]
    a = F.select_kids(rels, sample=20, seed=7)
    b = F.select_kids(list(reversed(rels)), sample=20, seed=7)
    c = F.select_kids(rels, sample=20, seed=8)
    assert a == b and a != c and len(set(a)) == 20
    assert F.select_kids(rels, limit=3) == rels[:3]
    assert F.select_kids(rels, kids=["0001", "0002"]) == rels[1:3]


def test_load_entry(tmp_path):
    p = tmp_path / "abc.kara.json"
    p.write_text(json.dumps({"medias": [{"filename": "abc.mp4", "filesize": 12, "duration": 3}],
                             "data": {"kid": "abc"}}), encoding="utf-8")
    assert F.load_entry(p) == F.Entry("abc", "abc.mp4", 12, 3.0)
    p.write_text(json.dumps({"medias": [], "data": {"kid": "abc"}}), encoding="utf-8")
    assert F.load_entry(p) is None


# ---------------------------------------------------------- real ffmpeg (local, no network)
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="no ffmpeg")
def test_extract_flac_keeps_rate_and_downmixes(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:"
         "sample_rate=44100", "-ac", "2", "-c:a", "aac", str(src)], check=True)
    out = tmp_path / "out" / "x.flac"
    pr = F.extract_flac(src, out)
    assert (pr.sample_rate, pr.channels) == (44100, 2)
    assert F.probe_audio(out).sample_rate == 44100 and F.probe_audio(out).channels == 1
    assert not list(out.parent.glob("*.tmp"))


# ------------------------------------------------------------------------------ real network
@pytest.mark.skipif(os.environ.get("KUGIRI_NET_TESTS") != "1", reason="set KUGIRI_NET_TESTS=1")
def test_real_head_kara_moe():
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = F.USER_AGENT
    h = F.head_info(s, f"{F.KARA_MOE_DOWNLOADS}/medias/1618cd5b-d787-4eed-a37d-942942b9cdd1.mp3")
    assert h.length == 816163
