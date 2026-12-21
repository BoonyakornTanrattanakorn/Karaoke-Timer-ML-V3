"""Fetch only the audio track of a remote MP4, using HTTP Range requests.

kara.moe serves MP4s with the ``moov`` index at the front and supports multi-range requests
(``multipart/byteranges``). Audio is typically 3-13% of an MP4's bytes, interleaved with video
frame by frame (thousands of small chunks), so we:

  1. read the first ``FIRST_READ`` bytes with ONE range request (the answer's ``Content-Range``
     gives the file size, so no HEAD is needed). ``ftyp`` and ``moov`` normally sit in there; a
     moov that is longer, or sits behind other boxes, costs one more request for the missing part;
  2. read every sound track's chunk table (``stsc``/``stsz``/``stco``/``co64``);
  3. merge chunks separated by small gaps and fetch them in batches of multi-range requests
     (the server rejects Range headers longer than about 8 KB);
  4. write a small, valid audio-only MP4: ``ftyp`` + ``moov`` without the non-audio tracks, with chunk
     offsets rewritten + one ``mdat`` holding the fetched bytes.

The result is a bit-exact copy of the original audio stream (no re-encoding). Fragmented MP4s
(``moof``/``mvex``), files without a sound track, or anything unexpected raise
``NotApplicable`` and the caller falls back to downloading the whole file.
"""

from __future__ import annotations

import bisect
import contextlib
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MAX_RANGE_HEADER = 7000  # chars; kara.moe answers 400 above roughly 8 KB
MAX_RANGES_PER_REQUEST = 400
# Measured on kara.moe (2026-12-21): each range costs the server ~2 ms (seek) and each MB ~0.5 s on
# our link, so gaps up to ~2 KB are cheaper to read through than to skip. Alternating runs on real
# files, same audio region: gap 256 -> 2048 took 0-50% less time, 8192 was slower again.
MERGE_GAP = 2048
# ftyp+moov of 14 real kara.moe MP4s: 14-257 KB, median ~95 KB, 12 of 14 under 192 KiB.
FIRST_READ = 192 * 1024
WALK_LIMIT = 64  # top-level boxes we are willing to walk before giving up
MAX_MOOV = 64 * 1024 * 1024
MP4_EXTS = (".mp4", ".m4v", ".mov")


class NotApplicable(Exception):
    """This file cannot be fetched audio-only; download it whole instead."""


class RangeError(Exception):
    """The server's range response did not match what we asked for (treat as retryable)."""


class SizeMismatch(Exception):
    """The server reports a file size different from the expected one (permanent for this file)."""

    def __init__(self, expected: int, actual: int):
        super().__init__(f"size_mismatch: expected {expected} got {actual}")
        self.expected, self.actual = expected, actual


# --------------------------------------------------------------------------------------------
# Box parsing
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    type: str
    offset: int  # of the box header, relative to the buffer/file it came from
    header: int  # header length (8 or 16)
    size: int  # whole box, header included

    @property
    def body(self) -> int:
        return self.offset + self.header

    @property
    def end(self) -> int:
        return self.offset + self.size


def _box_header(buf: bytes, i: int, end: int) -> Box:
    if i + 8 > end:
        raise NotApplicable("truncated box header")
    size, typ = struct.unpack_from(">I4s", buf, i)
    header = 8
    if size == 1:
        if i + 16 > end:
            raise NotApplicable("truncated large box header")
        size = struct.unpack_from(">Q", buf, i + 8)[0]
        header = 16
    elif size == 0:
        size = end - i
    if size < header or i + size > end:
        raise NotApplicable(f"bad box size {size} for {typ!r} at {i}")
    return Box(typ.decode("latin1"), i, header, size)


def iter_boxes(buf: bytes, start: int, end: int):
    i = start
    while i < end:
        b = _box_header(buf, i, end)
        yield b
        i = b.end


def find_child(buf: bytes, parent: Box, typ: str) -> Box | None:
    for b in iter_boxes(buf, parent.body, parent.end):
        if b.type == typ:
            return b
    return None


def need_child(buf: bytes, parent: Box, typ: str) -> Box:
    b = find_child(buf, parent, typ)
    if b is None:
        raise NotApplicable(f"{parent.type} has no {typ}")
    return b


# --------------------------------------------------------------------------------------------
# Sound-track chunk tables
# --------------------------------------------------------------------------------------------


@dataclass
class Track:
    trak: Box  # within moov bytes
    offsets_box: Box  # stco or co64 (within moov bytes)
    wide: bool  # co64
    chunks: list[tuple[int, int]]  # (file offset, byte length), one per chunk


def handler_type(moov: bytes, trak: Box) -> str:
    mdia = need_child(moov, trak, "mdia")
    hdlr = need_child(moov, mdia, "hdlr")
    # FullBox: version/flags (4) + pre_defined (4) + handler_type (4)
    p = hdlr.body + 8
    return moov[p:p + 4].decode("latin1")


def parse_track(moov: bytes, trak: Box) -> Track:
    mdia = need_child(moov, trak, "mdia")
    minf = need_child(moov, mdia, "minf")
    stbl = need_child(moov, minf, "stbl")
    stsc = need_child(moov, stbl, "stsc")
    stsz = need_child(moov, stbl, "stsz")
    stco = find_child(moov, stbl, "stco")
    co64 = find_child(moov, stbl, "co64")
    if (stco is None) == (co64 is None):
        raise NotApplicable("track needs exactly one of stco/co64")
    obox, wide = (stco, False) if stco is not None else (co64, True)

    p = obox.body + 4
    n_chunks = struct.unpack_from(">I", moov, p)[0]
    fmt = "Q" if wide else "I"
    if p + 4 + n_chunks * (8 if wide else 4) > obox.end:
        raise NotApplicable("chunk offset table overruns its box")
    offsets = struct.unpack_from(f">{n_chunks}{fmt}", moov, p + 4)

    p = stsz.body + 4
    fixed, n_samples = struct.unpack_from(">II", moov, p)
    if fixed:
        sizes = None
    else:
        if p + 8 + 4 * n_samples > stsz.end:
            raise NotApplicable("sample size table overruns its box")
        sizes = struct.unpack_from(f">{n_samples}I", moov, p + 8)

    p = stsc.body + 4
    n_entries = struct.unpack_from(">I", moov, p)[0]
    if p + 4 + 12 * n_entries > stsc.end:
        raise NotApplicable("sample-to-chunk table overruns its box")
    stsc_rows = [struct.unpack_from(">III", moov, p + 4 + 12 * k) for k in range(n_entries)]
    if n_chunks and (not stsc_rows or stsc_rows[0][0] != 1):
        raise NotApplicable("bad stsc")

    chunks: list[tuple[int, int]] = []
    sample = 0
    row = 0
    for c in range(n_chunks):  # chunk numbers are 1-based in stsc
        while row + 1 < len(stsc_rows) and stsc_rows[row + 1][0] <= c + 1:
            row += 1
        per = stsc_rows[row][1]
        if sizes is None:
            length = fixed * per
        else:
            if sample + per > len(sizes):
                raise NotApplicable("stsc describes more samples than stsz has")
            length = sum(sizes[sample:sample + per])
        sample += per
        chunks.append((offsets[c], length))
    if sample != n_samples:
        raise NotApplicable(f"stsc covers {sample} samples, stsz has {n_samples}")
    return Track(trak, obox, wide, chunks)


# --------------------------------------------------------------------------------------------
# Planning: which bytes to fetch, and where they go
# --------------------------------------------------------------------------------------------


def merge_ranges(chunks: list[tuple[int, int]], gap: int = MERGE_GAP) -> list[tuple[int, int]]:
    """Sorted, merged (offset, length) segments covering every chunk; gaps <= ``gap`` are filled."""
    segs: list[list[int]] = []
    for off, ln in sorted(c for c in chunks if c[1] > 0):
        if segs and off - (segs[-1][0] + segs[-1][1]) <= gap:
            segs[-1][1] = max(segs[-1][1], off + ln - segs[-1][0])
        else:
            segs.append([off, ln])
    return [(a, b) for a, b in segs]


def batch_ranges(segs: list[tuple[int, int]], max_header: int = MAX_RANGE_HEADER,
                 max_ranges: int = MAX_RANGES_PER_REQUEST) -> list[list[tuple[int, int]]]:
    """Split segments into groups whose ``Range: bytes=...`` header stays under ``max_header``."""
    batches: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    length = len("bytes=")
    for off, ln in segs:
        spec = len(f"{off}-{off + ln - 1}") + 1
        if cur and (length + spec > max_header or len(cur) >= max_ranges):
            batches.append(cur)
            cur, length = [], len("bytes=")
        cur.append((off, ln))
        length += spec
    if cur:
        batches.append(cur)
    return batches


def range_header(batch: list[tuple[int, int]]) -> str:
    return "bytes=" + ",".join(f"{o}-{o + n - 1}" for o, n in batch)


@dataclass
class Plan:
    total: int  # remote file size
    head: bytes  # new ftyp + moov + mdat header
    segments: list[tuple[int, int]]  # remote (offset, length), sorted
    seg_new: list[int]  # where each segment starts in the new file
    out_size: int
    tracks: int

    @property
    def audio_bytes(self) -> int:
        return sum(n for _, n in self.segments)


def build_plan(total: int, ftyp: bytes | None, moov: bytes) -> Plan:
    """Rewrite ``moov`` keeping only sound tracks, and lay out the new file."""
    root = _box_header(moov, 0, len(moov))
    if root.type != "moov":
        raise NotApplicable("not a moov box")
    kept: list[bytes] = []
    tracks: list[Track] = []
    kept_track_pos: list[int] = []  # index into ``kept`` per track
    for b in iter_boxes(moov, root.body, root.end):
        if b.type == "mvex":
            raise NotApplicable("fragmented MP4")
        if b.type == "trak":
            if handler_type(moov, b) != "soun":
                continue
            tracks.append(parse_track(moov, b))
            kept_track_pos.append(len(kept))
        kept.append(moov[b.offset:b.end])
    if not tracks:
        raise NotApplicable("no sound track")

    segs = merge_ranges([c for t in tracks for c in t.chunks])
    if not segs:
        raise NotApplicable("sound track has no data")
    if segs[-1][0] + segs[-1][1] > total:
        raise NotApplicable("chunk table points past the end of the file")

    body_len = sum(len(k) for k in kept)
    moov_hdr = 8 if body_len + 8 <= 0xFFFFFFFF else 16
    ftyp = ftyp or b""
    payload = sum(n for _, n in segs)
    mdat_hdr = 8 if payload + 8 <= 0xFFFFFFFF else 16
    data_start = len(ftyp) + moov_hdr + body_len + mdat_hdr

    seg_new, pos = [], data_start
    for _, n in segs:
        seg_new.append(pos)
        pos += n
    seg_starts = [o for o, _ in segs]

    def remap(off: int) -> int:
        k = bisect.bisect_right(seg_starts, off) - 1
        return seg_new[k] + (off - seg_starts[k])

    for t, ki in zip(tracks, kept_track_pos):
        trak = bytearray(kept[ki])
        p = t.offsets_box.body + 4 - t.trak.offset + 4  # entry table, relative to the trak copy
        fmt = ">Q" if t.wide else ">I"
        width = 8 if t.wide else 4
        for j, (off, _) in enumerate(t.chunks):
            new = remap(off)
            if not t.wide and new > 0xFFFFFFFF:
                raise NotApplicable("rewritten offset does not fit stco")
            struct.pack_into(fmt, trak, p + j * width, new)
        kept[ki] = bytes(trak)

    def hdr(typ: bytes, body: int, size: int) -> bytes:
        if size == 8:
            return struct.pack(">I4s", body + 8, typ)
        return struct.pack(">I4sQ", 1, typ, body + 16)

    head = ftyp + hdr(b"moov", body_len, moov_hdr) + b"".join(kept) + hdr(b"mdat", payload, mdat_hdr)
    assert len(head) == data_start
    return Plan(total, head, segs, seg_new, data_start + payload, len(tracks))


# --------------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------------

_CR = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.I)
_BOUNDARY = re.compile(r'boundary="?([^";,]+)"?', re.I)


def _get_range(session, url: str, spec: str, timeout, stop, on_bytes, limiter,
               pace=None) -> tuple[int, dict, bytes]:
    if pace is not None:
        pace()  # shared back-off: every request of every worker waits out a server-requested pause
    resp = session.get(url, headers={"Range": spec, "Accept-Encoding": "identity"}, stream=True,
                       timeout=timeout)
    with contextlib.closing(resp):
        if resp.status_code != 206:  # never stream a 200: it would be the whole file
            return resp.status_code, resp.headers, b""
        buf = bytearray()
        for chunk in resp.iter_content(64 * 1024):
            if stop is not None and stop.is_set():
                from kugiri.data.fetch import Interrupted
                raise Interrupted()
            if not chunk:
                continue
            buf += chunk
            if on_bytes:
                on_bytes(len(chunk))
            if limiter:
                limiter.consume(len(chunk))
        return resp.status_code, resp.headers, bytes(buf)


def parse_multipart(body: bytes, content_type: str) -> list[tuple[int, bytes]]:
    """(start offset, data) for every part of a ``multipart/byteranges`` body."""
    m = _BOUNDARY.search(content_type)
    if not m:
        raise RangeError(f"no boundary in {content_type!r}")
    delim = b"--" + m.group(1).encode("latin1")
    parts = []
    pos = body.find(delim)
    while pos >= 0:
        pos += len(delim)
        if body[pos:pos + 2] == b"--":
            break
        hend = body.find(b"\r\n\r\n", pos)
        if hend < 0:
            raise RangeError("unterminated part headers")
        headers = body[pos:hend].decode("latin1")
        cr = _CR.search(headers)
        if not cr:
            raise RangeError("part without Content-Range")
        a, b = int(cr.group(1)), int(cr.group(2))
        data = body[hend + 4: hend + 4 + (b - a + 1)]
        if len(data) != b - a + 1:
            raise RangeError("truncated part")
        parts.append((a, data))
        pos = body.find(delim, hend + 4 + len(data))
    return parts


def fetch_ranges(session, url: str, batch: list[tuple[int, int]], *, timeout, stop=None,
                 on_bytes=None, limiter=None, check_status: Callable | None = None,
                 pace=None) -> dict[int, bytes]:
    """One request for ``batch``; returns {offset: data} and checks every range came back whole."""
    resp_code, headers, body = _get_range(session, url, range_header(batch), timeout, stop,
                                          on_bytes, limiter, pace)
    if check_status:
        check_status(resp_code, headers)
    if resp_code != 206:
        raise NotApplicable(f"server answered {resp_code} to a range request")
    ctype = headers.get("Content-Type") or headers.get("content-type") or ""
    if ctype.lower().startswith("multipart/byteranges"):
        parts = parse_multipart(body, ctype)
    else:
        cr = _CR.search(headers.get("Content-Range") or headers.get("content-range") or "")
        if not cr:
            raise RangeError("206 without Content-Range")
        parts = [(int(cr.group(1)), body)]
    got = {a: d for a, d in parts}
    out: dict[int, bytes] = {}
    for off, n in batch:
        d = got.get(off)
        if d is None or len(d) < n:
            # A server may merge adjacent ranges into one part: look for a part that covers this one.
            for a, data in parts:
                if a <= off and off + n <= a + len(data):
                    d = data[off - a: off - a + n]
                    break
            else:
                raise RangeError(f"range {off}+{n} missing from response")
        out[off] = d[:n]
    return out


def fetch_first(session, url: str, n: int = FIRST_READ, *, timeout, stop=None, on_bytes=None,
                limiter=None, check_status: Callable | None = None, pace=None) -> tuple[int, bytes]:
    """One range request for bytes ``0..n-1``. Returns (total file size, bytes).

    The size comes from ``Content-Range``; a 200 (server ignored Range) is never streamed.
    """
    code, headers, body = _get_range(session, url, f"bytes=0-{n - 1}", timeout, stop, on_bytes,
                                     limiter, pace)
    if check_status:
        check_status(code, headers)
    if code != 206:
        raise NotApplicable(f"server answered {code} to a range request")
    cr = _CR.search(headers.get("Content-Range") or "")
    if not cr:
        raise RangeError("206 without Content-Range")
    a, b, t = cr.groups()
    if int(a) != 0 or len(body) != int(b) - int(a) + 1:
        raise RangeError(f"first read: Content-Range {cr.group(0)!r} but {len(body)} bytes")
    if t == "*":
        raise NotApplicable("server does not report the file size")
    return int(t), body


def fetch_head(session, url: str, total: int, *, timeout, check_status=None, stop=None,
               on_bytes=None, limiter=None, first: bytes = b"", pace=None) -> tuple[bytes | None, bytes]:
    """Walk top-level boxes; return (ftyp bytes or None, moov bytes).

    ``first`` holds the already-fetched start of the file: boxes inside it cost no request, a moov
    that starts inside it costs one request for the missing tail only. Anything beyond it is read
    with tiny range requests as before (moov behind a big mdat, boxes after a long ``free``).
    """
    kw = dict(timeout=timeout, check_status=check_status, stop=stop, on_bytes=on_bytes,
              limiter=limiter, pace=pace)
    have = len(first)

    def remote(a: int, n: int) -> bytes:
        return fetch_ranges(session, url, [(a, n)], **kw)[a]

    def read(a: int, n: int) -> bytes:
        if a + n <= have:
            return first[a:a + n]
        if a < have:
            return first[a:] + remote(have, a + n - have)
        return remote(a, n)

    pos, ftyp, moov_at = 0, None, None
    for _ in range(WALK_LIMIT):
        if pos + 8 > total:
            break
        h = read(pos, min(16, total - pos))
        size, typ = struct.unpack_from(">I4s", h, 0)
        if size == 1:
            size = struct.unpack_from(">Q", h, 8)[0]
        elif size == 0:
            size = total - pos
        if size < 8:
            raise NotApplicable(f"bad top-level box size at {pos}")
        t = typ.decode("latin1")
        if t == "ftyp" and ftyp is None and size <= 4096:
            ftyp = read(pos, size)
        elif t == "moov":
            moov_at = (pos, size)
        elif t == "moof":
            raise NotApplicable("fragmented MP4")
        if moov_at and ftyp is not None:
            break
        pos += size
    if moov_at is None:
        raise NotApplicable("no moov box found")
    if moov_at[1] > MAX_MOOV:
        raise NotApplicable("moov too large")
    if moov_at[0] + moov_at[1] > total:
        raise NotApplicable("moov box runs past the end of the file")
    return ftyp, read(*moov_at)


# --------------------------------------------------------------------------------------------
# Top level
# --------------------------------------------------------------------------------------------


class _Counting:
    """Session wrapper that counts GET requests."""

    def __init__(self, session):
        self.session, self.n = session, 0

    def get(self, *a, **kw):
        self.n += 1
        return self.session.get(*a, **kw)


@dataclass
class AudioResult:
    total: int  # size of the remote file
    fetched: int  # payload bytes needed (moov + audio chunks, excluding gaps and HTTP overhead)
    out_size: int
    requests: int
    tracks: int
    wire_bytes: int = 0  # response body bytes actually received (speculative read + gap bytes too)


def fetch_audio_only(
    session,
    url: str,
    total: int | None,
    out: Path,
    *,
    timeout=(15, 60),
    stop: threading.Event | None = None,
    on_bytes: Callable[[int], None] | None = None,
    limiter=None,
    check_status: Callable | None = None,
    max_header: int = MAX_RANGE_HEADER,
    pace: Callable[[], None] | None = None,
    first_read: int = FIRST_READ,
) -> AudioResult:
    """Download the sound tracks of the MP4 at ``url`` into a new audio-only MP4 at ``out``.

    ``total`` is the size we expect (None: accept whatever the server reports); the real size is
    taken from the first response's ``Content-Range`` and a difference raises ``SizeMismatch``.
    ``pace`` is called before every request (shared back-off). Written to ``out`` + ``.part`` and
    renamed at the end. Raises NotApplicable (fall back to a full download), RangeError
    (retryable), or whatever ``check_status`` / the session raise.
    """
    session = _Counting(session)
    wire = [0]

    def count(n: int) -> None:
        wire[0] += n
        if on_bytes:
            on_bytes(n)

    kw = dict(timeout=timeout, stop=stop, on_bytes=count, limiter=limiter,
              check_status=check_status, pace=pace)
    real_total, first = fetch_first(session, url, first_read, **kw)
    if total is not None and real_total != total:
        raise SizeMismatch(total, real_total)
    ftyp, moov = fetch_head(session, url, real_total, first=first, **kw)
    plan = build_plan(real_total, ftyp, moov)
    batches = batch_ranges(plan.segments, max_header=max_header)
    new_at = dict(zip((o for o, _ in plan.segments), plan.seg_new))

    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    try:
        with open(part, "wb") as f:
            f.write(plan.head)
            f.truncate(plan.out_size)
            for batch in batches:
                got = fetch_ranges(session, url, batch, **kw)
                for off, data in got.items():
                    f.seek(new_at[off])
                    f.write(data)
        if part.stat().st_size != plan.out_size:
            raise RangeError("audio-only file has the wrong size")
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return AudioResult(real_total, plan.audio_bytes + len(moov) + len(ftyp or b""), plan.out_size,
                       session.n, plan.tracks, wire[0])


def is_mp4(filename: str) -> bool:
    return filename.lower().endswith(MP4_EXTS)
