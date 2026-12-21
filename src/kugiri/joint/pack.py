"""Packed training data for the joint model: speech-model features are computed and written together with the
mel features, Stage A probabilities, lyrics and reference times, 64 songs per file, in random order.

    uv run python -m kugiri.joint.pack --kids-file train.txt --out E:/x F:/y [--threads 6]

Files alternate between the output folders so training can read several disks at once. Run it again after a
stop: finished files are kept (the song order depends only on the kids file and ``--seed``).
"""

from __future__ import annotations

import argparse
import pickle
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from kugiri.joint import data as D

PER_SHARD = 64


def shard_path(outs: list[Path], i: int) -> Path:
    return Path(outs[i % len(outs)]) / f"shard_{i:05d}.pkl"


def save_shard(path: Path, songs: list[D.Song]) -> None:
    from kugiri.durable import write_durable

    write_durable(path, lambda f: pickle.dump([s.__dict__ for s in songs], f, protocol=5))


def load_shard(path: Path) -> list[D.Song]:
    """Our own files only: unpickling runs code."""
    with open(path, "rb", buffering=8 << 20) as f:
        return [D.Song(**d) for d in pickle.load(f)]


class ShardBatches:
    """Endless random chunks from packed files. A pool of songs from many files stays in memory; every song
    gives ``use`` times its length in chunks, then leaves. One reader per folder."""

    def __init__(self, folders: list[Path], batch: int, *, use_ssl: bool, pert, seed: int = 0, threads: int = 4,
                 pool_songs: int = 1200, use: float = 2.0, exclude: set[str] = frozenset()):
        self.batch, self.use_ssl, self.pert, self.use, self.exclude = batch, use_ssl, pert, use, exclude
        self.files = [sorted(Path(f).glob("shard_*.pkl")) for f in folders]
        self.n_songs = PER_SHARD * sum(len(f) for f in self.files)
        if not self.n_songs:
            raise FileNotFoundError(f"no shards in {folders}")
        self.pool: list[list] = []  # [song, chunks left]
        self.lock = threading.Lock()
        self.need = threading.Condition(self.lock)
        self.pool_songs = min(pool_songs, self.n_songs)
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.err: BaseException | None = None
        self.read_shards = 0
        for i, fs in enumerate(self.files):
            if fs:
                threading.Thread(target=self._guard, args=(self._read, fs, np.random.default_rng([seed, 100 + i])), daemon=True).start()
        for i in range(threads):
            threading.Thread(target=self._guard, args=(self._build, np.random.default_rng([seed, i])), daemon=True).start()

    def _guard(self, fn, *a) -> None:
        try:
            fn(*a)
        except BaseException as e:
            self.err = e
            self.q.put(None)

    def _read(self, files, rng) -> None:
        while True:
            for j in rng.permutation(len(files)):
                with self.need:
                    while len(self.pool) >= self.pool_songs:
                        self.need.wait()
                new = [[s, max(1, int(round(self.use * s.frames / D.CHUNK)))] for s in load_shard(files[j])
                       if s.kid not in self.exclude and len(s) > 3]
                with self.need:
                    self.pool += new
                    self.read_shards += 1

    def _pick(self, rng) -> D.Song:
        while True:
            with self.need:
                if len(self.pool) > min(300, self.pool_songs // 3):
                    i = int(rng.integers(len(self.pool)))
                    it = self.pool[i]
                    it[1] -= 1
                    if it[1] <= 0:
                        self.pool[i] = self.pool[-1]
                        self.pool.pop()
                        self.need.notify_all()
                    return it[0]
            time.sleep(0.05)

    def _build(self, rng) -> None:
        from kugiri.joint.train import augment

        while True:
            b = D.collate([D.train_item(self._pick(rng), rng, self.pert) for _ in range(self.batch)], self.use_ssl)
            augment(b, rng)
            self.q.put(b)

    def __iter__(self):
        while True:
            b = self.q.get()
            if b is None:
                raise RuntimeError("reading the training files failed") from self.err
            yield b


def main(argv: list[str] | None = None) -> int:
    import torch

    from kugiri.align.nextfire import load_audio_16k
    from kugiri.config import AUDIO_DIR, DATA_DIR
    from kugiri.eval.run import read_kids
    from kugiri.joint.ssl import SSL_DIR, Extractor
    from kugiri.keepawake import keep_awake
    from kugiri.refine.infer import _lower_priority

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, nargs="+", required=True)
    ap.add_argument("--run-name", default="full_global_v2")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    keep_awake()
    _lower_priority()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.8)
    kids = read_kids(a.kids_file)
    kids = [kids[i] for i in np.random.default_rng(a.seed).permutation(len(kids))]
    groups = [kids[i:i + PER_SHARD] for i in range(0, len(kids), PER_SHARD)]
    todo = [i for i in range(len(groups)) if not shard_path(a.out, i).exists()]
    done = sum(len(groups[i]) for i in range(len(groups)) if i not in set(todo))
    ex = Extractor("cuda")
    ex.load_pca(SSL_DIR / "pca.npz")
    run_dir, table = DATA_DIR / "runs" / a.run_name, D.token_table()
    src: queue.SimpleQueue = queue.SimpleQueue()
    for i in todo:
        for k in groups[i]:
            src.put((i, k))
    q: queue.Queue = queue.Queue(maxsize=3 * a.threads)

    def read() -> None:
        while True:
            try:
                i, k = src.get_nowait()
            except queue.Empty:
                return
            try:
                s = D.load_song(k, run_dir, table=table)
                p = SSL_DIR / f"{k}.npy"
                q.put((i, k, s, np.load(p) if p.exists() else load_audio_16k(AUDIO_DIR / f"{k}.flac")))
            except Exception as e:
                q.put((i, k, None, e))

    for _ in range(a.threads):
        threading.Thread(target=read, daemon=True).start()
    wq: queue.Queue = queue.Queue(maxsize=3)
    werr: list[BaseException] = []

    def write() -> None:
        while (x := wq.get()) is not None:
            try:
                save_shard(*x)
            except BaseException as e:
                werr.append(e)

    wt = threading.Thread(target=write)
    wt.start()
    open_: dict[int, list] = {i: [] for i in todo}
    left = {i: len(groups[i]) for i in todo}
    bad, sec, t0, t1 = 0, 0.0, time.perf_counter(), time.perf_counter()
    for _ in range(sum(left.values())):
        i, k, s, w = q.get()
        done += 1
        try:
            if s is None:
                raise w
            f = w if w.dtype == np.uint8 else ex(w)
            s.ssl = D.fit_frames(f, len(s.em), 128)
            open_[i].append(s)
            sec += s.dur_ms / 1000
        except Exception as e:  # one broken song must not stop the rest
            bad += 1
            print(f"[{done}/{len(kids)}] {k} SKIPPED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
        left[i] -= 1
        if left[i] == 0:
            wq.put((shard_path(a.out, i), open_.pop(i)))
        if werr:
            raise RuntimeError("writing failed") from werr[0]
        if time.perf_counter() - t1 > 10 or done == len(kids):
            t1 = time.perf_counter()
            print(f"[{done}/{len(kids)}] {sec / (t1 - t0):.0f}x real time", flush=True)
    wq.put(None)
    wt.join()
    if werr:
        raise RuntimeError("writing failed") from werr[0]
    print(f"{len(kids) - bad}/{len(kids)} songs packed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
