"""Downloader: resume, bad checksum, cancel, dropped connections, half-written files. Local server, no internet."""

import os
import threading
from pathlib import Path

import pytest
from apphelp import serve, sha

from kugiri.app import download as D
from kugiri.app.errors import Cancelled

DATA = bytes(range(256)) * 4096  # 1 MiB, every byte value
ARGS = dict(allow_http=True, pause=0.0)


def dl(srv, dest: Path, data: bytes = DATA, path="/a.bin", **kw):
    args = {**ARGS, **kw}
    args.setdefault("sha256", sha(data))
    args.setdefault("size", len(data))
    return D.download_file(srv.base + path, dest, **args)


def test_plain_download_and_atomic_name(tmp_path):
    with serve({"/a.bin": DATA}) as srv:
        seen = []
        out = dl(srv, tmp_path / "sub" / "a.bin", progress=lambda d, t: seen.append((d, t)))
    assert out.read_bytes() == DATA
    assert not (tmp_path / "sub" / "a.bin.part").exists()
    assert seen and seen[-1] == (len(DATA), len(DATA))
    assert all(d <= t for d, t in seen)
    assert srv.requests[0][2].startswith("kugiri")  # generic user agent, nothing personal


def test_resume_continues_from_the_partial_file(tmp_path):
    dest = tmp_path / "a.bin"
    part = D.part_path(dest)
    part.write_bytes(DATA[:300_000])
    with serve({"/a.bin": DATA}) as srv:
        dl(srv, dest)
    assert dest.read_bytes() == DATA
    assert srv.requests[0][1] == "bytes=300000-"


def test_server_without_range_support_restarts_cleanly(tmp_path):
    dest = tmp_path / "a.bin"
    D.part_path(dest).write_bytes(DATA[:123_456])
    with serve({"/a.bin": DATA}, ignore_range=True) as srv:
        dl(srv, dest)
    assert dest.read_bytes() == DATA


def test_dropped_connection_is_resumed_automatically(tmp_path):
    with serve({"/a.bin": DATA}, cut_after=200_000, cut_times=2) as srv:
        dl(srv, tmp_path / "a.bin")
    assert (tmp_path / "a.bin").read_bytes() == DATA
    ranges = [r[1] for r in srv.requests]
    assert ranges[0] is None and ranges[1].startswith("bytes=") and len(ranges) >= 3


def test_too_many_drops_give_a_network_error_and_keep_the_partial(tmp_path):
    with serve({"/a.bin": DATA}, cut_after=100_000, cut_times=99) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin", retries=2)
    assert e.value.kind == "network"
    assert "internet" in str(e.value)
    assert not (tmp_path / "a.bin").exists()
    assert D.part_path(tmp_path / "a.bin").exists()  # next try continues from here


def test_bad_hash_deletes_everything_and_says_so(tmp_path):
    wrong = bytes(reversed(DATA))
    with serve({"/a.bin": wrong}) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin", sha256=sha(DATA), size=len(DATA))
    assert e.value.kind == "hash"
    assert not (tmp_path / "a.bin").exists() and not D.part_path(tmp_path / "a.bin").exists()


def test_corrupt_partial_file_triggers_one_clean_retry(tmp_path):
    dest = tmp_path / "a.bin"
    D.part_path(dest).write_bytes(b"\xff" * 100_000)  # garbage left by an earlier run
    with serve({"/a.bin": DATA}) as srv:
        dl(srv, dest)
    assert dest.read_bytes() == DATA
    ranges = [r[1] for r in srv.requests]
    assert ranges == ["bytes=100000-", None]  # resumed, failed the check, started again from byte 0


def test_oversized_partial_file_is_discarded(tmp_path):
    dest = tmp_path / "a.bin"
    D.part_path(dest).write_bytes(DATA + b"extra")
    with serve({"/a.bin": DATA}) as srv:
        dl(srv, dest)
    assert dest.read_bytes() == DATA


def test_complete_partial_file_needs_no_request(tmp_path):
    dest = tmp_path / "a.bin"
    D.part_path(dest).write_bytes(DATA)
    with serve({"/a.bin": DATA}) as srv:
        dl(srv, dest)
    assert dest.read_bytes() == DATA and srv.requests == []


def test_cancel_keeps_the_partial_file_and_a_second_call_finishes(tmp_path):
    dest = tmp_path / "a.bin"
    cancel = threading.Event()

    def stop_midway(done, total):
        if done > 100_000:
            cancel.set()

    with serve({"/a.bin": DATA}, chunk_delay=0.03) as srv:  # slow enough for the 0.1 s progress throttle
        with pytest.raises(Cancelled):
            dl(srv, dest, cancel=cancel, progress=stop_midway)
        part = D.part_path(dest)
        assert part.exists() and 0 < part.stat().st_size < len(DATA) and not dest.exists()
        cancel.clear()
        dl(srv, dest, cancel=cancel)
    assert dest.read_bytes() == DATA


def test_cancel_before_start_does_not_touch_the_network(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with serve({"/a.bin": DATA}) as srv:
        with pytest.raises(Cancelled):
            dl(srv, tmp_path / "a.bin", cancel=cancel)
    assert srv.requests == []


def test_http_errors(tmp_path):
    with serve({}, ) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin", path="/missing")
    assert e.value.kind == "http" and "404" in str(e.value)
    with serve({"/a.bin": DATA}, status={"/a.bin": [503, 503, 200]}) as srv:  # transient: retried
        dl(srv, tmp_path / "b.bin")
    assert (tmp_path / "b.bin").read_bytes() == DATA


def test_refuses_unencrypted_urls_by_default(tmp_path):
    with pytest.raises(D.DownloadError) as e:
        D.download_file("http://example.invalid/a", tmp_path / "a", sha256=sha(b""), pause=0)
    assert e.value.kind == "insecure"


def test_sha256_is_mandatory(tmp_path):
    with pytest.raises(ValueError):
        D.download_file("https://example.invalid/a", tmp_path / "a", sha256="")


def test_longer_than_expected_is_refused(tmp_path):
    with serve({"/a.bin": DATA}, extra_bytes=5000) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin")
    assert e.value.kind == "size" and not D.part_path(tmp_path / "a.bin").exists()


def test_existing_good_file_is_kept_and_a_bad_one_replaced(tmp_path):
    dest = tmp_path / "a.bin"
    dest.write_bytes(DATA)
    with serve({"/a.bin": DATA}) as srv:
        dl(srv, dest)
        assert srv.requests == []
        dest.write_bytes(b"old and wrong")
        dl(srv, dest)
    assert dest.read_bytes() == DATA


def test_not_enough_disk_space_is_reported_before_downloading(tmp_path, monkeypatch):
    class Usage:
        free = 1000

    monkeypatch.setattr(D.shutil, "disk_usage", lambda p: Usage)
    with serve({"/a.bin": DATA}) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin")
    assert e.value.kind == "space" and "free disk space" in str(e.value) and srv.requests == []


def test_disk_write_failure_is_reported(tmp_path, monkeypatch):
    real_open = open

    class Boom:
        def __init__(self, f):
            self.f = f

        def write(self, b):
            raise OSError(28, "No space left on device")

        def __getattr__(self, n):
            return getattr(self.f, n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

    def fake_open(p, mode="r", *a, **k):
        f = real_open(p, mode, *a, **k)
        return Boom(f) if str(p).endswith(".part") and "w" in mode else f

    monkeypatch.setattr("builtins.open", fake_open)
    with serve({"/a.bin": DATA}) as srv:
        with pytest.raises(D.DownloadError) as e:
            dl(srv, tmp_path / "a.bin")
    assert e.value.kind == "disk"


def test_human_bytes():
    assert D.human_bytes(999) == "999 bytes"
    assert D.human_bytes(1_261_938_632) == "1.3 GB"
    assert D.human_bytes(109_282_242) == "109 MB"
    assert D.human_bytes(12_345) == "12.3 KB"


def test_file_sha256_can_be_cancelled(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(DATA)
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        D.file_sha256(p, cancel=ev)
    assert D.file_sha256(p) == sha(DATA)
