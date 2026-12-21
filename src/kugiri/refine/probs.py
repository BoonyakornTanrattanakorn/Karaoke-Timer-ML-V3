"""Copy the Stage A emissions of a run to another disk in the form training uses (float16 probabilities).

    uv run python -m kugiri.refine.probs --run-name full_global_v2 --out data/refine/probs2/full_global_v2

Training on hard disks is limited by reading; with features on one disk and these on another both are used.
Pass the folder to ``kugiri.refine.train --probs-dir``. Run it again after re-running Stage A.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from kugiri.config import DATA_DIR

SUFFIX = ".probs.npy"
DONE = "complete.txt"  # written last: a folder without it is never used


def load_probs(path: Path) -> np.ndarray:
    """[Te, V] float16 probabilities from a Stage A emission (log-probabilities) or a converted copy."""
    a = np.load(path)
    return a if Path(path).name.endswith(SUFFIX) else np.exp(a).astype(np.float16)


def convert(src_paths: Iterable[Path], out_dir: Path, log=print, every: float = 10.0, readers: int = 8) -> int:
    """Several readers (small files: the disk can then pick the shortest way between them), one writer."""
    paths = list(src_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / DONE).unlink(missing_ok=True)
    todo: queue.SimpleQueue = queue.SimpleQueue()
    for p in paths:
        todo.put(p)
    q: queue.Queue = queue.Queue(maxsize=64)

    def read() -> None:
        try:
            while True:
                p = todo.get_nowait()
                q.put((p, load_probs(p)))
        except queue.Empty:
            pass
        except BaseException as e:
            q.put((None, e))

    for _ in range(readers):
        threading.Thread(target=read, daemon=True).start()
    t = time.perf_counter()
    for i in range(1, len(paths) + 1):
        p, a = q.get()
        if p is None:
            raise a
        out = out_dir / (p.name.removesuffix(".emission.npy") + SUFFIX)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, a)
        os.replace(tmp, out)
        if time.perf_counter() - t > every or i == len(paths):
            log(f"[{i}/{len(paths)}] probs copied")
            t = time.perf_counter()
    (out_dir / DONE).write_text(f"{len(paths)}\n", encoding="utf-8")
    return len(paths)


def use_probs_dir(songs: list, probs_dir: Path, log=print) -> int:
    """Point ``songs`` at their converted copies. ValueError if the folder is incomplete."""
    if not (Path(probs_dir) / DONE).exists():
        raise ValueError(f"{probs_dir} is not complete, run kugiri.refine.probs first")
    have = {e.name for e in os.scandir(probs_dir)}
    n = 0
    for s in songs:
        if s.kid + SUFFIX in have:
            s.emis_path = Path(probs_dir) / (s.kid + SUFFIX)
            n += 1
    log(f"probabilities of {n}/{len(songs)} songs from {probs_dir}")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    es = [e for e in os.scandir(a.runs_dir / a.run_name) if e.name.endswith(".emission.npy")]
    es.sort(key=lambda e: e.stat().st_mtime)  # about the order on the disk: fewer seeks
    convert([Path(e.path) for e in es], a.out, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
