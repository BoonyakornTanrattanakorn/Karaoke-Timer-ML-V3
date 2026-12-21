import os

import pytest

from kugiri.durable import write_durable, write_text_durable


def test_replaces_after_flushing_to_disk(tmp_path, monkeypatch):
    p = tmp_path / "sub" / "x.json"
    order = []
    real_sync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_sync(fd)))
    monkeypatch.setattr(os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b)))
    write_text_durable(p, "あ")
    assert p.read_text(encoding="utf-8") == "あ" and order == ["fsync", "replace"]


def test_failed_write_keeps_the_old_file_and_leaves_no_temp(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"old")

    def boom(f):
        f.write(b"half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        write_durable(p, boom)
    assert p.read_bytes() == b"old" and [q.name for q in tmp_path.iterdir()] == ["x"]
