"""Streaming dataset loader and multi-process pool batcher for large Stage B training runs.

Designed for ~21,500 songs stored on a SATA hard disk:
- Metadata-only ``SongData`` in the main process (no emission or mel arrays in RAM).
- Startup metadata loading uses a small spawn-safe process pool with progress lines.
- Each epoch walks a seeded song permutation cursor across epochs (every song used before any repeats).
- Songs are grouped into pools (default 64). Workers read each song of a pool as whole files,
  from all disks at the same time (``read_songs``), shuffle all selected boundaries in the pool, and build
  batches via ``dataset.make_batch`` into zero-copy shared-memory slots.
- Pools are grouped into fixed waves of size ``interleave`` (independent of ``workers``), and batches are
  emitted in round-robin order across the wave. Each worker receives a fixed subset of the wave's pools
  and emits the exact projection of the canonical wave order onto its pools, so batch order is identical
  for any number of workers and regardless of worker timing.
- The main process hands out one wave ahead: a loader thread in each worker reads the next wave from disk
  while the current one is being turned into batches (so a worker holds at most two waves of its pools).
"""

from __future__ import annotations

import functools
import hashlib
import math
import multiprocessing as mp
import os
import pickle
import queue
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from kugiri.durable import write_durable
from kugiri.refine.dataset import (
    Batch,
    SongData,
    coverage,
    load_song_meta,
    make_batch,
)
from kugiri.refine.probs import load_probs


def read_exclude_kids(path: Path | None) -> set[str]:
    """Read a kid exclusion list (one kid per line, ``#`` comments ignored)."""
    if path is None:
        return set()
    out: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item = line.split("#", 1)[0].strip()
        if item:
            out.add(item)
    return out


def song_kids_hash(songs: Sequence[SongData]) -> str:
    """Stable digest of the ordered train song IDs (guards ``--resume`` against changed datasets)."""
    h = hashlib.sha256()
    for s in songs:
        h.update(s.kid.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def song_valid_indices(song: SongData, kinds: Sequence[int] | None = None, only_ok: bool = True) -> np.ndarray:
    """Indices of boundaries in ``song`` matching ``kinds`` and ``only_ok``."""
    m = np.ones(len(song), dtype=bool)
    if kinds is not None:
        m &= np.isin(song.b_kind, list(kinds))
    if only_ok:
        m &= song.b_ok
    return np.flatnonzero(m)


def select_song_boundaries(
    song: SongData,
    song_idx: int,
    kinds: Sequence[int] | None,
    *,
    only_ok: bool = True,
    max_per_song: int = 0,
    seed: int = 0,
    epoch: int = 1,
) -> np.ndarray:
    """Matching boundary indices for one song, optionally capped deterministically per (seed, epoch, song)."""
    idx = song_valid_indices(song, kinds, only_ok=only_ok)
    if max_per_song > 0 and len(idx) > max_per_song:
        rng = np.random.default_rng([int(seed), int(epoch), int(song_idx), 1])
        sel = rng.choice(len(idx), max_per_song, replace=False)
        idx = idx[sel]
    return idx


def _load_one_meta(args: tuple) -> tuple[str, SongData | None, str | None]:
    kid, run_dir, kmbase, sources, feats_dir, audio_dir, vocals_dir, half_ms, min_coverage, gap_hint = args
    try:
        song = load_song_meta(
            kid,
            run_dir,
            kmbase=kmbase,
            sources=sources,
            feats_dir=feats_dir,
            audio_dir=audio_dir,
            vocals_dir=vocals_dir,
            gap_hint=gap_hint,
        )
    except Exception as e:
        return kid, None, f"skip {kid}: {type(e).__name__}: {e}"
    cov = coverage([song], half_ms)["onset"]
    if cov < min_coverage:
        return kid, None, f"drop {kid}: only {cov:.0%} of Stage A onsets within +-{half_ms} ms of the reference"
    return kid, song, None


def cached_split_songs_meta(cache: Path | None, run_dir: Path, splits: list[str], splits_file: Path, kmbase: Path,
                            sources: Sequence[str], *, log=print, exclude_kids: set[str] | None = None,
                            half_ms: int = 320, gap_hint: bool = False, limit: int = 0, **kw) -> list[SongData]:
    """``load_split_songs_meta`` stored in a pickle: reading 21,500 songs from a hard disk takes long, and every
    seed / resume needs the same list. A cache made with other settings is rebuilt. It does not notice changed
    Stage A results: delete the file after re-running Stage A. Without ``limit`` the excluded songs are stored too
    and dropped afterwards, so a new exclusion list does not mean reading everything again."""
    drop: set[str] = set()
    if cache is not None and not limit:
        drop, exclude_kids = set(exclude_kids or ()), None

    def keep(songs: list[SongData]) -> list[SongData]:
        out = [s for s in songs if s.kid not in drop]
        if len(out) != len(songs):
            log(f"{'+'.join(splits)}: excluded {len(songs) - len(out)} songs via --exclude-kids")
        return out

    key = {
        "run_dir": str(Path(run_dir).resolve()), "splits": list(splits), "kmbase": str(Path(kmbase).resolve()),
        "splits_sha": hashlib.sha256(Path(splits_file).read_bytes()).hexdigest(), "sources": list(sources),
        "exclude": sorted(exclude_kids or ()), "half_ms": half_ms, "gap_hint": gap_hint, "limit": limit,
        "opts": repr(sorted((k, v) for k, v in kw.items() if k not in ("workers", "progress_every"))),
    }
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            if pickle.load(f) == key:
                songs = pickle.load(f)
                log(f"{'+'.join(splits)}: {len(songs)} songs from {cache}")
                return keep(songs)
        log(f"{cache} was made with other settings, rebuilding")
    songs = load_split_songs_meta(run_dir, splits, splits_file, kmbase, sources, log=log, exclude_kids=exclude_kids,
                                  half_ms=half_ms, gap_hint=gap_hint, limit=limit, **kw)
    if cache is not None:
        def write(f) -> None:
            pickle.dump(key, f)
            pickle.dump(songs, f, protocol=pickle.HIGHEST_PROTOCOL)

        write_durable(cache, write)
    return keep(songs)


def load_split_songs_meta(
    run_dir: Path,
    splits: list[str],
    splits_file: Path,
    kmbase: Path,
    sources: Sequence[str],
    *,
    limit: int = 0,
    half_ms: int = 320,
    min_coverage: float = 0.3,
    log=print,
    gap_hint: bool = False,
    workers: int = 4,
    exclude_kids: set[str] | None = None,
    feats_dir: Path | None = None,
    audio_dir: Path | None = None,
    vocals_dir: Path | None = None,
    progress_every: float = 30.0,
) -> list[SongData]:
    """Load metadata-only ``SongData`` for ``splits`` using a small spawn-safe process pool."""
    import pyarrow.parquet as pq

    rows = pq.read_table(splits_file).to_pylist()
    kids = [r["kid"] for r in rows if r["split"] in splits and r.get("usable", True)]
    n_excluded = 0
    if exclude_kids:
        before = len(kids)
        kids = [k for k in kids if k not in exclude_kids]
        n_excluded = before - len(kids)
        if n_excluded:
            log(f"{'+'.join(splits)}: excluded {n_excluded} songs via --exclude-kids")
    if limit:
        kids = kids[:limit]
    if not kids:
        log(f"{'+'.join(splits)}: 0/0 songs, 0 boundaries")
        return []

    tasks = [
        (kid, Path(run_dir), Path(kmbase), tuple(sources), feats_dir, audio_dir, vocals_dir,
         half_ms, min_coverage, gap_hint)
        for kid in kids
    ]
    out_map: dict[str, SongData] = {}
    skipped = 0
    done = 0
    t_last = time.perf_counter()
    n_total = len(tasks)
    # Preserve exact split file order regardless of worker completion order.
    if workers <= 1 or n_total <= 4:
        for task in tasks:
            kid, song, msg = _load_one_meta(task)
            done += 1
            if song is None:
                skipped += 1
                if skipped <= 20:
                    log(f"  {msg}")
            else:
                out_map[kid] = song
            now = time.perf_counter()
            if now - t_last >= progress_every:
                log(f"[{done}/{n_total}] meta {len(out_map)} ok, {skipped} skipped")
                t_last = now
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_load_one_meta, t) for t in tasks]
            for fut in as_completed(futs):
                kid, song, msg = fut.result()
                done += 1
                if song is None:
                    skipped += 1
                    if skipped <= 20:
                        log(f"  {msg}")
                else:
                    out_map[kid] = song
                now = time.perf_counter()
                if now - t_last >= progress_every:
                    log(f"[{done}/{n_total}] meta {len(out_map)} ok, {skipped} skipped")
                    t_last = now

    if skipped > 20:
        log(f"  ... ({skipped - 20} more skipped/dropped songs suppressed)")
    out = [out_map[k] for k in kids if k in out_map]
    log(f"[{n_total}/{n_total}] meta {'+'.join(splits)}: {len(out)}/{n_total} songs, {sum(len(s) for s in out)} boundaries")
    return out


# --------------------------------------------------------------------------------------
# Permutation cursor & epoch planning
# --------------------------------------------------------------------------------------


def _cycle_perm(n_songs: int, seed: int, cycle: int) -> np.ndarray:
    return np.random.default_rng(int(seed) + int(cycle)).permutation(n_songs)


def select_epoch_songs(
    song_counts: Sequence[int],
    *,
    seed: int,
    perm_cycle: int,
    perm_pos: int,
    max_items_per_epoch: int = 0,
) -> tuple[list[int], int, int]:
    """Select song indices for one epoch from the permutation cursor.

    When ``max_items_per_epoch == 0``, takes every song exactly once (freshly shuffled per cycle).
    When ``max_items_per_epoch > 0``, advances through the current permutation until the accumulated
    boundary count reaches ``max_items_per_epoch`` (or all songs are taken once if the whole dataset
    has fewer boundaries). Rolls over to ``perm_cycle + 1`` when a cycle finishes so every song is
    seen before any song repeats.

    Returns ``(song_indices, new_perm_cycle, new_perm_pos)``.
    """
    n_songs = len(song_counts)
    if n_songs == 0:
        return [], perm_cycle, perm_pos

    if max_items_per_epoch <= 0:
        perm = _cycle_perm(n_songs, seed, perm_cycle)
        return [int(i) for i in perm], perm_cycle + 1, 0

    total_avail = sum(int(c) for c in song_counts)
    if total_avail <= 0:
        return [], perm_cycle, perm_pos
    target = min(int(max_items_per_epoch), total_avail)
    selected: list[int] = []
    acc = 0
    perm = _cycle_perm(n_songs, seed, perm_cycle)
    while True:
        if perm_pos >= n_songs:
            perm_cycle += 1
            perm_pos = 0
            perm = _cycle_perm(n_songs, seed, perm_cycle)
        idx = int(perm[perm_pos])
        perm_pos += 1
        c = int(song_counts[idx])
        if c <= 0:
            continue
        selected.append(idx)
        acc += c
        if acc >= target or len(selected) >= n_songs:
            break
    if perm_pos >= n_songs:
        perm_cycle += 1
        perm_pos = 0
    return selected, perm_cycle, perm_pos


def pool_seed(seed: int, epoch: int, pool_id: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(epoch), int(pool_id), 7]).generate_state(1, dtype=np.uint64)[0])


def count_epoch_batches(
    song_counts: Sequence[int],
    epoch_songs: Sequence[int],
    *,
    pool_songs: int,
    batch_size: int,
) -> int:
    """Exact number of batches yielded for ``epoch_songs`` grouped into pools of ``pool_songs``."""
    ps = max(1, int(pool_songs))
    bs = max(1, int(batch_size))
    total = 0
    for i in range(0, len(epoch_songs), ps):
        pool_n = sum(int(song_counts[idx]) for idx in epoch_songs[i:i + ps])
        if pool_n > 0:
            total += math.ceil(pool_n / bs)
    return total


def estimate_total_steps(
    songs: Sequence[SongData],
    kinds: Sequence[int],
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    pool_songs: int,
    max_items_per_epoch: int = 0,
    max_per_song: int = 0,
    only_ok: bool = True,
) -> int:
    """Exact total number of batches across ``epochs`` (simulates the permutation cursor)."""
    raw_counts = [len(song_valid_indices(s, kinds, only_ok=only_ok)) for s in songs]
    counts = [min(c, max_per_song) if max_per_song > 0 else c for c in raw_counts]
    cycle, pos = 0, 0
    total = 0
    for _ in range(epochs):
        ep_songs, cycle, pos = select_epoch_songs(
            counts, seed=seed, perm_cycle=cycle, perm_pos=pos, max_items_per_epoch=max_items_per_epoch
        )
        total += count_epoch_batches(counts, ep_songs, pool_songs=pool_songs, batch_size=batch_size)
    return total


# --------------------------------------------------------------------------------------
# Pool batch builder (pure helper; used by both workers and tests)
# --------------------------------------------------------------------------------------


@dataclass
class PoolSpec:
    pool_id: int
    seed: int
    song_indices: list[int]
    songs: list[SongData]  # metadata-only (or already hydrated) SongData matching song_indices


@dataclass
class BatchCfg:
    batch_size: int
    half_bins: tuple[int, int]
    jitter_ms: float
    sigma_ms: float
    augment: bool
    vocab: int | None
    perturb_p: float
    perturb_ms: float
    kinds: tuple[int, ...]
    only_ok: bool = True
    max_per_song: int = 0
    base_seed: int = 0
    epoch: int = 1


@functools.lru_cache(maxsize=None)
def _dir_disk(folder: str) -> int:
    return os.stat(folder).st_dev  # follows junctions, so it is the disk that really holds the files


def disk_of(path: Path) -> int:
    return _dir_disk(str(Path(path).parent))


def _song_paths(song: SongData) -> list[Path]:
    paths = [] if song.feats else list(song.feat_paths)
    if song.emis is None and song.emis_path is not None:
        paths.append(song.emis_path)
    return paths


def read_songs(songs: Sequence[SongData]) -> list[SongData]:
    """``hydrate_song`` for many songs with one thread per disk, so that all disks are busy at the same time."""
    jobs: dict[int, list[Path]] = {}
    mel = {p for s in songs for p in s.feat_paths}
    for s in songs:
        for p in _song_paths(s):
            jobs.setdefault(disk_of(p), []).append(p)

    def read(disk: int) -> dict[Path, np.ndarray]:
        return {p: np.load(p) if p in mel else load_probs(p) for p in jobs[disk]}

    data: dict[Path, np.ndarray] = {}
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as ex:
            for part in ex.map(read, jobs):
                data.update(part)
    out = []
    for s in songs:
        feats = s.feats or [data.pop(p) for p in s.feat_paths]
        emis = s.emis
        if emis is None and s.emis_path is not None:
            emis = data.pop(s.emis_path)
        out.append(s if feats is s.feats and emis is s.emis else replace(s, feats=feats, emis=emis))
    return out


def prepare_pool_state(spec: PoolSpec, cfg: BatchCfg) -> tuple[int, list[SongData], list[tuple[int, int]], np.random.Generator]:
    """Read every song in the pool, mix all selected boundaries with the pool RNG."""
    rng = np.random.default_rng(spec.seed)
    hydrated = read_songs(spec.songs)
    items: list[tuple[int, int]] = []  # (local_song_idx, boundary_idx)
    for local_i, (g_idx, hs) in enumerate(zip(spec.song_indices, hydrated)):
        b_idx = select_song_boundaries(
            hs, g_idx, cfg.kinds, only_ok=cfg.only_ok, max_per_song=cfg.max_per_song,
            seed=cfg.base_seed, epoch=cfg.epoch,
        )
        for b in b_idx:
            items.append((local_i, int(b)))
    order = np.arange(len(items), dtype=np.int64)
    rng.shuffle(order)
    shuffled = [items[int(i)] for i in order]
    return spec.pool_id, hydrated, shuffled, rng


def build_pool_batch(
    spec: PoolSpec,
    hydrated: list[SongData],
    shuffled_items: list[tuple[int, int]],
    rng: np.random.Generator,
    batch_idx: int,
    cfg: BatchCfg,
) -> Batch:
    """Build batch ``batch_idx`` from a prepared pool using ``dataset.make_batch``."""
    a = batch_idx * cfg.batch_size
    ch = shuffled_items[a:a + cfg.batch_size]
    sel = [(hydrated[li], b) for li, b in ch]
    batch = make_batch(
        sel,
        cfg.half_bins,
        jitter_ms=cfg.jitter_ms,
        sigma_ms=cfg.sigma_ms,
        rng=rng,
        augment=cfg.augment,
        vocab=cfg.vocab,
        perturb_p=cfg.perturb_p,
        perturb_ms=cfg.perturb_ms,
    )
    batch.ref = [(spec.song_indices[li], b) for li, b in ch]
    return batch


# --------------------------------------------------------------------------------------
# Zero-copy shared-memory IPC & persistent spawn-safe worker pool
# --------------------------------------------------------------------------------------


def _pack_into_shm(batch: Batch, shm_arr: np.ndarray) -> tuple[int, dict]:
    b_size = int(batch.sig.shape[0])
    shm_arr[:b_size] = batch.sig
    meta = {
        "cls": batch.cls,
        "kind": batch.kind,
        "scal": batch.scal,
        "center": batch.center,
        "own": batch.own,
        "target": batch.target,
        "label": batch.label,
        "valid": batch.valid,
        "ref": batch.ref,
    }
    return b_size, meta


def _unpack_from_shm(shm_arr: np.ndarray, b_size: int, meta: dict, *, copy_out: bool) -> Batch:
    view = shm_arr[:b_size]
    sig = view.copy() if copy_out else view
    return Batch(
        sig=sig,
        cls=meta["cls"],
        kind=meta["kind"],
        scal=meta["scal"],
        center=meta["center"],
        own=meta["own"],
        target=meta["target"],
        label=meta["label"],
        valid=meta["valid"],
        ref=meta["ref"],
    )


def _stopped(stop_event: mp.Event) -> bool:
    """Asked to stop, or the main process is gone (killed: it could not ask, and workers would live on)."""
    parent = mp.parent_process()
    return stop_event.is_set() or (parent is not None and not parent.is_alive())


def _get_free_slot(free_q: mp.Queue, stop_event: mp.Event) -> int | None:
    while not _stopped(stop_event):
        try:
            return int(free_q.get(timeout=0.1))
        except queue.Empty:
            continue
    return None


def _put_ready(ready_q: mp.Queue, msg: tuple, stop_event: mp.Event) -> bool:
    while not _stopped(stop_event):
        try:
            ready_q.put(msg, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def _load_waves(task_q: mp.Queue, out_q: queue.Queue, stop_event: mp.Event) -> None:
    """Loader thread: tasks in, hydrated waves out (``None`` = no more tasks, an exception = failed read).

    Not bounded here: the main process never hands out more than one wave ahead.
    """
    try:
        while not _stopped(stop_event):
            try:
                cmd = task_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if cmd is None:
                break
            _epoch, wave_idx, specs, cfg = cmd
            states = []
            for spec in specs:
                if _stopped(stop_event):
                    break
                _pid, hydrated, shuffled, rng = prepare_pool_state(spec, cfg)
                states.append((spec, hydrated, shuffled, rng, math.ceil(len(shuffled) / cfg.batch_size)))
            out_q.put((wave_idx, cfg, states))
            del states, hydrated, shuffled  # the consumer decides how long the arrays live
        out_q.put(None)
    except BaseException as e:
        out_q.put(e)


def _stream_worker(
    worker_id: int,
    task_q: mp.Queue,
    ready_q: mp.Queue,
    free_q: mp.Queue,
    stop_event: mp.Event,
    shm_names: list[str],
    shm_shape: tuple[int, int, int],
    shm_dtype_str: str,
) -> None:
    shms: list[SharedMemory] = []
    arrs: list[np.ndarray] = []
    shm_dtype = np.dtype(shm_dtype_str)
    try:
        for name in shm_names:
            shm = SharedMemory(name=name, create=False)
            shms.append(shm)
            arrs.append(np.ndarray(shm_shape, dtype=shm_dtype, buffer=shm.buf))

        loaded: queue.Queue = queue.Queue()
        threading.Thread(target=_load_waves, args=(task_q, loaded, stop_event), daemon=True).start()
        while not _stopped(stop_event):
            try:
                item = loaded.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            wave_idx, cfg, states = item
            del item
            try:
                counts = [(st[0].pool_id, st[4]) for st in states]
                if not _put_ready(ready_q, ("wave_plan", wave_idx, counts), stop_event):
                    break
                max_b = max((st[4] for st in states), default=0)
                for r in range(max_b):
                    for spec, hydrated, shuffled, rng, n_batches in states:
                        if _stopped(stop_event):
                            break
                        if r >= n_batches:
                            continue
                        slot = _get_free_slot(free_q, stop_event)
                        if slot is None:
                            break
                        batch = build_pool_batch(spec, hydrated, shuffled, rng, r, cfg)
                        b_size, meta = _pack_into_shm(batch, arrs[slot])
                        if not _put_ready(ready_q, ("batch", wave_idx, spec.pool_id, r, slot, b_size, meta), stop_event):
                            break
                    if _stopped(stop_event):
                        break
            finally:
                states.clear()
                hydrated = shuffled = None
    except KeyboardInterrupt:
        pass
    except BaseException as e:
        tb = traceback.format_exc()
        try:
            ready_q.put(("error", f"worker {worker_id}: {type(e).__name__}: {e}\n{tb}"), timeout=1.0)
        except Exception:
            pass
    finally:
        if _stopped(stop_event):  # nobody reads the queue any more: do not wait at exit to deliver the last batch
            ready_q.cancel_join_thread()
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass


class StreamPool:
    """Persistent spawn-safe worker pool with bounded per-worker shared-memory slots."""

    def __init__(
        self,
        *,
        workers: int,
        batch_size: int,
        c_sig: int,
        win_bins: int,
        prefetch: int = 2,
        interleave: int = 4,
        pool_songs: int = 64,
        ipc_dtype: str = "float32",
    ) -> None:
        self.workers = max(1, int(workers))
        self.batch_size = int(batch_size)
        self.c_sig = int(c_sig)
        self.win_bins = int(win_bins)
        self.prefetch = max(1, int(prefetch))
        self.interleave = max(1, int(interleave))
        self.pool_songs = max(1, int(pool_songs))
        self.ipc_dtype = np.dtype(ipc_dtype)
        self.shm_shape = (self.batch_size, self.c_sig, self.win_bins)
        self._slot_bytes = int(np.prod(self.shm_shape)) * self.ipc_dtype.itemsize

        self._ctx = mp.get_context("spawn")
        self._stop = self._ctx.Event()
        self._shms: list[list[SharedMemory]] = []
        self._arrs: list[list[np.ndarray]] = []
        self._task_qs: list[mp.Queue] = []
        self._ready_qs: list[mp.Queue] = []
        self._free_qs: list[mp.Queue] = []
        self._procs: list[mp.Process] = []
        self._closed = False
        self._pending_plan: dict[int, tuple[int, list[tuple[int, int]]]] = {}
        self._start()

    def _start(self) -> None:
        try:
            for w in range(self.workers):
                w_shms: list[SharedMemory] = []
                w_arrs: list[np.ndarray] = []
                w_names: list[str] = []
                for _ in range(self.prefetch):
                    shm = SharedMemory(create=True, size=self._slot_bytes)
                    w_shms.append(shm)
                    w_names.append(shm.name)
                    w_arrs.append(np.ndarray(self.shm_shape, dtype=self.ipc_dtype, buffer=shm.buf))
                self._shms.append(w_shms)
                self._arrs.append(w_arrs)

                tq = self._ctx.Queue()
                rq = self._ctx.Queue(maxsize=self.prefetch + 2)
                fq = self._ctx.Queue(maxsize=self.prefetch)
                for s in range(self.prefetch):
                    fq.put(s)
                self._task_qs.append(tq)
                self._ready_qs.append(rq)
                self._free_qs.append(fq)

                p = self._ctx.Process(
                    target=_stream_worker,
                    args=(w, tq, rq, fq, self._stop, w_names, self.shm_shape, str(self.ipc_dtype)),
                    daemon=True,
                )
                p.start()
                self._procs.append(p)
        except BaseException:
            self.close()
            raise

    @property
    def shm_total_bytes(self) -> int:
        return self.workers * self.prefetch * self._slot_bytes

    def _recv_worker(self, w: int) -> tuple:
        rq = self._ready_qs[w]
        proc = self._procs[w]
        while True:
            try:
                msg = rq.get(timeout=0.2)
                if msg[0] == "error":
                    raise RuntimeError(msg[1])
                return msg
            except queue.Empty:
                if not proc.is_alive():
                    # Check once more in case the worker posted an error right before exiting.
                    try:
                        msg = rq.get_nowait()
                        if msg[0] == "error":
                            raise RuntimeError(msg[1])
                        return msg
                    except queue.Empty:
                        pass
                    raise RuntimeError(f"stream worker {w} exited unexpectedly with code {proc.exitcode}")

    def iter_epoch(
        self,
        songs: Sequence[SongData],
        epoch_songs: Sequence[int],
        *,
        epoch: int,
        base_seed: int,
        half_bins: tuple[int, int],
        jitter_ms: float = 0.0,
        sigma_ms: float = 10.0,
        augment: bool = True,
        vocab: int | None = None,
        perturb_p: float = 0.0,
        perturb_ms: float = 60.0,
        kinds: Sequence[int] = (0, 1, 2),
        only_ok: bool = True,
        max_per_song: int = 0,
        copy_out: bool = True,
    ) -> Iterator[Batch]:
        """Yield batches for ``epoch_songs`` in deterministic wave round-robin order.

        When ``copy_out=False``, the yielded ``Batch.sig`` is a zero-copy view into shared memory that
        stays valid until the next iteration (or until the generator is closed).
        """
        if self._closed:
            raise RuntimeError("StreamPool is already closed")
        cfg = BatchCfg(
            batch_size=self.batch_size,
            half_bins=tuple(half_bins),  # type: ignore[arg-type]
            jitter_ms=float(jitter_ms),
            sigma_ms=float(sigma_ms),
            augment=bool(augment),
            vocab=vocab,
            perturb_p=float(perturb_p),
            perturb_ms=float(perturb_ms),
            kinds=tuple(int(k) for k in kinds),
            only_ok=bool(only_ok),
            max_per_song=int(max_per_song),
            base_seed=int(base_seed),
            epoch=int(epoch),
        )
        # Partition epoch songs into pools (independent of worker count).
        pools: list[PoolSpec] = []
        for p_id, i in enumerate(range(0, len(epoch_songs), self.pool_songs)):
            s_idxs = [int(x) for x in epoch_songs[i:i + self.pool_songs]]
            s_objs = [songs[x] for x in s_idxs]
            pools.append(PoolSpec(p_id, pool_seed(base_seed, epoch, p_id), s_idxs, s_objs))

        held_slot: tuple[int, int] | None = None
        try:
            waves = [pools[i:i + self.interleave] for i in range(0, len(pools), self.interleave)]

            def hand_out(i: int) -> None:
                if i < len(waves):
                    for w in range(min(self.workers, len(waves[i]))):
                        self._task_qs[w].put((epoch, i, waves[i][w::self.workers], cfg))

            hand_out(0)
            for wave_idx, wave in enumerate(waves):
                hand_out(wave_idx + 1)
                owner = {spec.pool_id: j % self.workers for j, spec in enumerate(wave)}
                active_workers = range(min(self.workers, len(wave)))

                counts_by_pid: dict[int, int] = {}
                for w in active_workers:
                    msg = self._recv_worker(w)
                    if msg[0] != "wave_plan" or msg[1] != wave_idx:
                        raise RuntimeError(f"unexpected worker {w} message: {msg[0]}")
                    for p_id, n_b in msg[2]:
                        counts_by_pid[int(p_id)] = int(n_b)

                wave_pids = [spec.pool_id for spec in wave]
                max_b = max((counts_by_pid.get(p_id, 0) for p_id in wave_pids), default=0)
                for r in range(max_b):
                    for p_id in wave_pids:
                        if r >= counts_by_pid.get(p_id, 0):
                            continue
                        w = owner[p_id]
                        msg = self._recv_worker(w)
                        if msg[0] != "batch" or msg[1] != wave_idx or msg[2] != p_id or msg[3] != r:
                            raise RuntimeError(
                                f"out-of-order message from worker {w}: got {msg[:4]}, "
                                f"expected ('batch', {wave_idx}, {p_id}, {r})"
                            )
                        slot, b_size, meta = msg[4], msg[5], msg[6]
                        batch = _unpack_from_shm(self._arrs[w][slot], b_size, meta, copy_out=copy_out)
                        if copy_out:
                            self._free_qs[w].put(slot)
                        else:
                            held_slot = (w, slot)
                        yield batch
                        if not copy_out and held_slot is not None:
                            hw, hs = held_slot
                            held_slot = None
                            self._free_qs[hw].put(hs)
        finally:
            if held_slot is not None:
                hw, hs = held_slot
                try:
                    self._free_qs[hw].put_nowait(hs)
                except Exception:
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        for tq in self._task_qs:
            try:
                tq.put_nowait(None)
            except Exception:
                pass
        for q_list in (self._ready_qs, self._free_qs):
            for q in q_list:
                while True:
                    try:
                        q.get_nowait()
                    except Exception:
                        break
        for p in self._procs:
            p.join(timeout=2.0)
        for p in self._procs:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
                p.join(timeout=2.0)
        for q_list in (self._task_qs, self._ready_qs, self._free_qs):
            for q in q_list:
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass
        for w_shms in self._shms:
            for shm in w_shms:
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
        self._shms.clear()
        self._arrs.clear()
        self._procs.clear()

    def __enter__(self) -> "StreamPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def iter_stream_batches(
    songs: Sequence[SongData],
    epoch_songs: Sequence[int],
    batch_size: int,
    half_bins: tuple[int, int],
    *,
    c_sig: int,
    workers: int = 4,
    pool_songs: int = 64,
    interleave: int = 4,
    prefetch: int = 2,
    epoch: int = 1,
    base_seed: int = 0,
    jitter_ms: float = 0.0,
    sigma_ms: float = 10.0,
    augment: bool = True,
    vocab: int | None = None,
    perturb_p: float = 0.0,
    perturb_ms: float = 60.0,
    kinds: Sequence[int] = (0, 1, 2),
    only_ok: bool = True,
    max_per_song: int = 0,
    copy_out: bool = True,
    ipc_dtype: str = "float32",
) -> Iterator[Batch]:
    """Convenience single-epoch wrapper around ``StreamPool``."""
    L = int(half_bins[0]) + int(half_bins[1]) + 1
    with StreamPool(
        workers=workers,
        batch_size=batch_size,
        c_sig=c_sig,
        win_bins=L,
        prefetch=prefetch,
        interleave=interleave,
        pool_songs=pool_songs,
        ipc_dtype=ipc_dtype,
    ) as pool:
        yield from pool.iter_epoch(
            songs,
            epoch_songs,
            epoch=epoch,
            base_seed=base_seed,
            half_bins=half_bins,
            jitter_ms=jitter_ms,
            sigma_ms=sigma_ms,
            augment=augment,
            vocab=vocab,
            perturb_p=perturb_p,
            perturb_ms=perturb_ms,
            kinds=kinds,
            only_ok=only_ok,
            max_per_song=max_per_song,
            copy_out=copy_out,
        )
