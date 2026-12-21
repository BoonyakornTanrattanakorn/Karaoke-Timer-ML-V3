"""Tests for kugiri.data.mp4audio (audio-track-only MP4 fetch). Needs ffmpeg for the MP4 fixtures."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest
from requests.structures import CaseInsensitiveDict

from kugiri.data import fetch as F
from kugiri.data import mp4audio as M

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not on PATH")


# ---------------------------------------------------------------------------------- fakes
class Resp:
    def __init__(self, status, headers=None, body=b""):
        self.status_code = status
        self.headers = CaseInsensitiveDict(headers or {})
        self._body = body

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]

    def close(self):
        pass


class RangeServer:
    """Serves one file with single- and multi-range support and an 8 KB header limit."""

    def __init__(self, data: bytes, max_header=8000, multipart=True):
        self.data, self.max_header, self.multipart = data, max_header, multipart
        self.requests = 0
        self.bytes_sent = 0
        self.heads = 0
        self.log: list[str] = []  # Range header of every GET, in order

    def head(self, url, headers=None, **kw):
        self.heads += 1
        return Resp(200, {"Content-Length": str(len(self.data)), "Accept-Ranges": "bytes"})

    def get(self, url, headers=None, stream=True, **kw):
        self.requests += 1
        spec = (headers or {}).get("Range")
        self.log.append(spec or "")
        if not spec:
            self.bytes_sent += len(self.data)
            return Resp(200, {"Content-Length": str(len(self.data))}, self.data)
        if len(spec) > self.max_header:
            return Resp(400, {}, b"too long")
        ranges = []
        for r in spec.split("=", 1)[1].split(","):
            a, b = r.split("-")
            ranges.append((int(a), min(int(b), len(self.data) - 1)))
        n = len(self.data)
        if len(ranges) == 1 or not self.multipart:
            a, b = ranges[0]
            body = self.data[a:b + 1]
            self.bytes_sent += len(body)
            return Resp(206, {"Content-Range": f"bytes {a}-{b}/{n}"}, body)
        bnd = "00000000000000000042"
        out = bytearray()
        for a, b in ranges:
            out += (f"\r\n--{bnd}\r\nContent-Type: video/mp4\r\n"
                    f"Content-Range: bytes {a}-{b}/{n}\r\n\r\n").encode()
            out += self.data[a:b + 1]
            self.bytes_sent += b - a + 1
        out += f"\r\n--{bnd}--\r\n".encode()
        return Resp(206, {"Content-Type": f"multipart/byteranges; boundary={bnd}"}, bytes(out))


# ---------------------------------------------------------------------------------- fixtures
def _make(path: Path, *args: str) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error",
           "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=4",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=44100",
           "-c:v", "libx264", "-preset", "ultrafast", "-b:v", "2M",
           "-c:a", "aac", "-b:a", "96k", *args, str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="module")
def mp4s(tmp_path_factory):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    d = tmp_path_factory.mktemp("mp4")
    return {
        "front": _make(d / "front.mp4", "-movflags", "+faststart"),
        "end": _make(d / "end.mp4"),
        "frag": _make(d / "frag.mp4", "-movflags", "frag_keyframe+empty_moov"),
    }


def _pcm(path: Path) -> str:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le",
                          "-"], capture_output=True, check=True).stdout
    assert out
    return hashlib.md5(out).hexdigest()


def _streams(path: Path) -> list[str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of",
                          "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return out.split()


# ---------------------------------------------------------------------------------- planning
def test_merge_ranges_fills_small_gaps_only():
    chunks = [(100, 10), (0, 50), (60, 20), (1000, 5)]
    assert M.merge_ranges(chunks, gap=10) == [(0, 80), (100, 10), (1000, 5)]
    assert M.merge_ranges(chunks, gap=20) == [(0, 110), (1000, 5)]
    assert M.merge_ranges(chunks, gap=0) == [(0, 50), (60, 20), (100, 10), (1000, 5)]
    assert M.merge_ranges([(5, 0)]) == []


def test_batches_respect_header_limit():
    segs = [(i * 1_000_000_000, 500) for i in range(1, 2000)]
    batches = M.batch_ranges(segs, max_header=7000, max_ranges=400)
    assert sum(len(b) for b in batches) == len(segs)
    assert all(len(M.range_header(b)) <= 7000 and len(b) <= 400 for b in batches)
    assert [s for b in batches for s in b] == segs


def test_default_gap_reads_through_small_gaps():
    assert M.MERGE_GAP == 2048
    assert M.merge_ranges([(0, 10), (10 + 2048, 10)]) == [(0, 2068)]
    assert M.merge_ranges([(0, 10), (10 + 2049, 10)]) == [(0, 10), (2059, 10)]


def test_parse_multipart():
    srv = RangeServer(bytes(range(256)) * 10)
    r = srv.get("u", headers={"Range": "bytes=0-3,100-101,2559-2559"})
    parts = M.parse_multipart(r._body, r.headers["Content-Type"])
    assert parts == [(0, bytes([0, 1, 2, 3])), (100, bytes([100, 101])), (2559, bytes([255]))]


# ---------------------------------------------------------------------------------- end to end
@needs_ffmpeg
@pytest.mark.parametrize("kind", ["front", "end"])
def test_audio_only_is_bit_exact(mp4s, tmp_path, kind):
    src = mp4s[kind]
    data = src.read_bytes()
    srv = RangeServer(data, max_header=600)  # small limit: forces several batches
    out = tmp_path / "a.mp4"
    res = M.fetch_audio_only(srv, "u", len(data), out, max_header=500)
    assert out.exists() and not out.with_name("a.mp4.part").exists()
    assert _streams(out) == ["audio"]
    assert _pcm(out) == _pcm(src)
    assert res.out_size == out.stat().st_size
    assert srv.bytes_sent < len(data) * 0.5  # video is 2 Mbit/s, audio 96 kbit/s
    assert res.requests == srv.requests and res.requests > 3


def _n_batches(data: bytes, first_read: int, max_header: int = M.MAX_RANGE_HEADER) -> int:
    """Batches the new code will need for ``data`` (planned from the real moov)."""
    ftyp, moov = M.fetch_head(RangeServer(data), "u", len(data), timeout=1, first=data[:first_read])
    return len(M.batch_ranges(M.build_plan(len(data), ftyp, moov).segments, max_header=max_header))


@needs_ffmpeg
def test_one_first_read_replaces_head_and_header_walk(mp4s, tmp_path):
    src = mp4s["front"]
    data = src.read_bytes()
    srv = RangeServer(data)
    out = tmp_path / "a.mp4"
    res = M.fetch_audio_only(srv, "u", len(data), out)
    assert srv.heads == 0 and srv.log[0] == f"bytes=0-{M.FIRST_READ - 1}"
    assert res.requests == srv.requests == 1 + _n_batches(data, M.FIRST_READ)
    assert _pcm(out) == _pcm(src)
    assert res.total == len(data) and res.wire_bytes >= res.fetched


@needs_ffmpeg
@pytest.mark.parametrize("first_read", [16, 40, 1500])
def test_moov_longer_than_first_read_costs_one_tail_request(mp4s, tmp_path, first_read):
    src = mp4s["front"]
    data = src.read_bytes()
    srv = RangeServer(data)
    out = tmp_path / "a.mp4"
    res = M.fetch_audio_only(srv, "u", len(data), out, first_read=first_read)
    assert _pcm(out) == _pcm(src)
    # first read + (moov header and/or moov tail, clamped to what is missing) + batches
    assert res.requests <= 1 + 3 + _n_batches(data, first_read)
    tails = [r for r in srv.log[1:] if "," not in r]  # single-range requests after the first
    assert 1 <= len(tails) <= 3


@needs_ffmpeg
def test_moov_at_end_still_works(mp4s, tmp_path):
    src = mp4s["end"]
    data = src.read_bytes()
    srv = RangeServer(data)
    out = tmp_path / "a.mp4"
    M.fetch_audio_only(srv, "u", len(data), out, first_read=4096)
    assert _pcm(out) == _pcm(src) and _streams(out) == ["audio"]


@needs_ffmpeg
def test_size_mismatch_is_detected_by_the_first_read(mp4s, tmp_path):
    data = mp4s["front"].read_bytes()
    srv = RangeServer(data)
    with pytest.raises(M.SizeMismatch) as ei:
        M.fetch_audio_only(srv, "u", len(data) + 5, tmp_path / "a.mp4")
    assert (ei.value.expected, ei.value.actual) == (len(data) + 5, len(data))
    assert srv.requests == 1 and not (tmp_path / "a.mp4").exists()
    # total=None accepts whatever the server says
    M.fetch_audio_only(RangeServer(data), "u", None, tmp_path / "b.mp4")
    assert (tmp_path / "b.mp4").exists()


@needs_ffmpeg
def test_pace_is_called_before_every_request(mp4s, tmp_path):
    data = mp4s["front"].read_bytes()
    srv = RangeServer(data)
    calls = []
    res = M.fetch_audio_only(srv, "u", len(data), tmp_path / "a.mp4",
                             pace=lambda: calls.append(srv.requests))
    assert calls == list(range(res.requests))  # called just before request #i was issued


def test_first_read_rejects_bad_answers():
    class Bad(RangeServer):
        def get(self, url, headers=None, stream=True, **kw):
            return self.resp

    for resp, exc in [
        (Resp(206, {}, b"x" * 10), M.RangeError),  # no Content-Range
        (Resp(206, {"Content-Range": "bytes 0-9/*"}, b"x" * 10), M.NotApplicable),  # unknown size
        (Resp(206, {"Content-Range": "bytes 5-14/100"}, b"x" * 10), M.RangeError),  # wrong start
        (Resp(206, {"Content-Range": "bytes 0-9/100"}, b"x" * 4), M.RangeError),  # short body
        (Resp(200, {}, b"x" * 100), M.NotApplicable),  # Range ignored
    ]:
        srv = Bad(b"")
        srv.resp = resp
        with pytest.raises(exc):
            M.fetch_first(srv, "u", 10, timeout=1)


@needs_ffmpeg
def test_single_range_only_server_still_works(mp4s, tmp_path):
    data = mp4s["front"].read_bytes()
    srv = RangeServer(data, multipart=False)
    with pytest.raises(M.RangeError):  # we detect the missing ranges instead of writing garbage
        M.fetch_audio_only(srv, "u", len(data), tmp_path / "a.mp4")
    assert not (tmp_path / "a.mp4").exists()


@needs_ffmpeg
def test_fragmented_mp4_not_applicable(mp4s, tmp_path):
    data = mp4s["frag"].read_bytes()
    with pytest.raises(M.NotApplicable):
        M.fetch_audio_only(RangeServer(data), "u", len(data), tmp_path / "a.mp4")


def test_server_ignoring_range_is_not_streamed(tmp_path):
    class NoRange(RangeServer):
        def get(self, url, headers=None, stream=True, **kw):
            return Resp(200, {}, self.data)  # would be the whole file

    srv = NoRange(b"\0" * 1000)
    with pytest.raises(M.NotApplicable):
        M.fetch_audio_only(srv, "u", 1000, tmp_path / "a.mp4")


def test_not_an_mp4(tmp_path):
    data = b"\x1a\x45\xdf\xa3" + b"\0" * 2000  # EBML (webm) magic
    with pytest.raises(M.NotApplicable):
        M.fetch_audio_only(RangeServer(data), "u", len(data), tmp_path / "a.mp4")


# ---------------------------------------------------------------------------------- Fetcher
def _fetcher(tmp_path, srv):
    st = F.State(tmp_path / "s.sqlite")
    cfg = F.FetchConfig(media_dir=tmp_path / "media", audio_dir=tmp_path / "audio",
                        base_url="https://example.invalid/downloads", audio_only=True)
    seen = []

    def fake_extract(src: Path, out: Path):
        seen.append(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"flac")
        return F.Probe(44100, 1, "aac", 4.0)

    return F.Fetcher(st, cfg, session_factory=lambda: srv, extract=fake_extract,
                     sleep=lambda s: None), st, seen


@needs_ffmpeg
def test_fetcher_audio_only_mode(mp4s, tmp_path):
    data = mp4s["front"].read_bytes()
    srv = RangeServer(data)
    fe, st, seen = _fetcher(tmp_path, srv)
    e = F.Entry("k1", "k1.mp4", len(data), 4.0)
    st.ensure([e])
    assert fe.process(e) == "extracted"
    r = st.get("k1")
    assert r["mode"] == "audio" and r["status"] == F.EXTRACTED and 0 < r["bytes"] < len(data) / 2
    assert seen == [tmp_path / "media" / "k1.audio.mp4"]
    assert not seen[0].exists()  # source deleted after extraction (no --keep-video)
    assert fe.process(e) == "skipped"


@needs_ffmpeg
def test_fetcher_falls_back_to_full_file(mp4s, tmp_path):
    data = mp4s["frag"].read_bytes()
    srv = RangeServer(data)
    fe, st, seen = _fetcher(tmp_path, srv)
    e = F.Entry("k1", "k1.mp4", len(data), 4.0)
    st.ensure([e])
    assert fe.process(e) == "extracted"
    r = st.get("k1")
    assert r["mode"] == "full" and r["bytes"] == len(data)
    assert seen == [tmp_path / "media" / "k1.mp4"]


@needs_ffmpeg
def test_fetcher_size_mismatch_fails_before_download(mp4s, tmp_path):
    data = mp4s["front"].read_bytes()
    srv = RangeServer(data)
    fe, st, _ = _fetcher(tmp_path, srv)
    e = F.Entry("k1", "k1.mp4", len(data) + 1, 4.0)
    st.ensure([e])
    assert fe.process(e) == "failed"
    # no HEAD any more: the first range read reports the size, so the mismatch costs 1 request
    assert st.get("k1")["error"].startswith("size_mismatch") and srv.requests == 1
    assert srv.heads == 0


def test_old_state_file_is_migrated(tmp_path):
    import sqlite3

    p = tmp_path / "s.sqlite"
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE files (kid TEXT PRIMARY KEY, filename TEXT NOT NULL,"
               " status TEXT NOT NULL, bytes INTEGER NOT NULL DEFAULT 0)")
    db.commit()
    db.close()
    st = F.State(p)
    st.ensure([F.Entry("k1", "k1.mp4", 10, 1.0)])
    st.update("k1", mode="audio")
    assert st.get("k1")["mode"] == "audio"
