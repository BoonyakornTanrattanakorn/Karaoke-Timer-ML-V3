"""Helpers for the app tests: a local HTTP server that can misbehave on purpose, and a tiny manifest builder."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Behaviour:
    """What the server does wrong. ``cut_after``: close the connection after this many bytes, the first
    ``cut_times`` requests. ``ignore_range``: always answer 200 with the whole body. ``status``: path -> forced
    status code (a list is consumed one per request). ``slow``: seconds to wait between chunks."""

    def __init__(self, **kw):
        self.cut_after: int | None = kw.get("cut_after")
        self.cut_times: int = kw.get("cut_times", 1)
        self.ignore_range: bool = kw.get("ignore_range", False)
        self.status: dict[str, list[int]] = kw.get("status", {})
        self.extra_bytes: int = kw.get("extra_bytes", 0)
        self.chunk_delay: float = kw.get("chunk_delay", 0.0)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        srv = self.server
        srv.requests.append((self.path, self.headers.get("Range"), self.headers.get("User-Agent")))
        beh: Behaviour = srv.behaviour
        forced = beh.status.get(self.path)
        if forced:
            code = forced.pop(0) if len(forced) > 1 else forced[0]
            if code != 200:
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        body = srv.files.get(self.path)
        if body is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = body + b"\0" * beh.extra_bytes
        start = 0
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d+)-", rng or "")
        if m and not beh.ignore_range:
            start = int(m.group(1))
            if start >= len(body):
                self.send_response(416)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        part = body[start:]
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        cut = beh.cut_after if (beh.cut_after is not None and srv.cuts < beh.cut_times) else None
        if cut is not None:
            srv.cuts += 1
        sent = 0
        step = 64 * 1024
        try:
            while sent < len(part):
                n = min(step, len(part) - sent)
                if cut is not None and sent + n > cut:
                    n = max(0, cut - sent)
                if n:
                    self.wfile.write(part[sent:sent + n])
                    self.wfile.flush()
                    sent += n
                if cut is not None and sent >= cut:
                    self.connection.close()  # connection lost half way
                    return
                if beh.chunk_delay:
                    threading.Event().wait(beh.chunk_delay)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


@contextmanager
def serve(files: dict[str, bytes], **behaviour):
    """``files``: URL path ("/a.bin") -> bytes. Yields the server (``.base`` URL, ``.requests``, ``.behaviour``)."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.files = files
    srv.behaviour = Behaviour(**behaviour)
    srv.requests = []
    srv.cuts = 0
    srv.base = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def make_manifest(base: str, aligner_files: dict[str, bytes], ffmpeg_zip: bytes | None = None,
                  refiner_files: dict[str, bytes] | None = None, *, local_dir: str = "refine/t", vocals: bytes | None = None):
    """A Manifest whose urls point at the local test server (callers pass allow_http=True). The refiner has
    urls only if ``refiner_files`` is given, and there is a voice separator only if ``vocals`` is."""
    from kugiri.app.manifest import AlignerSpec, FfmpegSpec, FileSpec, Manifest, RefinerSpec, VocalsSpec

    af = tuple(FileSpec(n, f"{base}/aligner/{n}", sha(b), len(b)) for n, b in aligner_files.items())
    z = ffmpeg_zip if ffmpeg_zip is not None else b"zip"
    ff = FfmpegSpec("1.0", f"{base}/ff.zip", sha(z), len(z), sys.platform)
    if refiner_files:
        rf = tuple(FileSpec(n, f"{base}/refiner/{n}", sha(b), len(b), n == "model.pt") for n, b in refiner_files.items())
    else:
        rf = (FileSpec("model.pt"),)
    v = None if vocals is None else VocalsSpec("v", FileSpec("v.ckpt", f"{base}/v.ckpt", sha(vocals), len(vocals)), "models/v.ckpt")
    return Manifest(AlignerSpec("x/y", "0123456789abcdef0123456789abcdef01234567", af), ff, RefinerSpec("t", rf, local_dir), vocals=v)


def write_manifest(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
