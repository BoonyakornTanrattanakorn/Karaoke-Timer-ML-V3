"""Tests for streaming Stage B training, determinism, resume, exclude list, and worker error handling."""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")
psutil = pytest.importorskip("psutil")

from refine_synth import make_song  # noqa: E402

from kugiri.align.common import save_result  # noqa: E402
from kugiri.refine import dataset as D  # noqa: E402
from kugiri.refine import infer as I  # noqa: E402
from kugiri.refine import stream as S  # noqa: E402
from kugiri.refine.train import TrainConfig, load_split_songs, train_model  # noqa: E402

PROGRESS_RE = re.compile(r"^\[(\d+)/(\d+)\] \S+ (\S+)", re.M)


def _write_synth_dataset(tmp_path: Path, n_train: int = 8, n_val: int = 2, n_lines: int = 4, gap_hint: bool = False):
    """Write synthetic songs to disk matching Stage A + cached features layout."""
    run_dir = tmp_path / "runs" / "syn"
    feats_dir = tmp_path / "feats"
    feat_sub = feats_dir / "v1" / "mix"
    kmbase = tmp_path / "kmbase"
    run_dir.mkdir(parents=True)
    feat_sub.mkdir(parents=True)
    (kmbase / "karaokes").mkdir(parents=True)
    (kmbase / "lyrics").mkdir(parents=True)

    rows = []
    songs = {}
    for split, count, seed_off in (("train", n_train, 0), ("val", n_val, 100)):
        for i in range(count):
            kid = f"{split}_{i:02d}"
            song, lines, res = make_song(seed_off + i, kid=kid, n_lines=n_lines, gap_hint=gap_hint)
            songs[kid] = song
            # Stage A JSON
            save_result(res, run_dir / f"{kid}.json")
            # Stage A log-emission (float32, matching real Stage A)
            em_log = np.log(np.clip(song.emis.astype(np.float32), 1e-12, None))
            np.save(run_dir / f"{kid}.emission.npy", em_log)
            (run_dir / f"{kid}.emission.vocab.json").write_text(
                json.dumps({"vocab": {str(v): v for v in range(song.emis.shape[1])}, "blank": 0, "frame_ms": song.frame_ms}),
                encoding="utf-8",
            )
            # Cached mel features (float16, matching real features.py)
            np.save(feat_sub / f"{kid}.npy", song.feats[0].astype(np.float16))
            # Minimal KM base metadata + ASS reference matching lines
            doc = {
                "data": {"kid": kid, "songname": kid},
                "medias": [{"filename": "m.mp4", "filesize": 1, "duration": float(song.dur_ms / 1000.0),
                            "default": True, "lyrics": [{"filename": f"{kid}.ass", "default": True}]}],
            }
            (kmbase / "karaokes" / f"{kid}.kara.json").write_text(json.dumps(doc), encoding="utf-8")
            ass_lines = [
                "[Script Info]",
                "ScriptType: v4.00+",
                "",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            ]
            for ln in lines:
                def _fmt(ms: int) -> str:
                    cs = round(ms / 10)
                    h, cs = divmod(cs, 360000)
                    m, cs = divmod(cs, 6000)
                    s, cs = divmod(cs, 100)
                    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

                parts = []
                for syl in ln.syllables:
                    dur_cs = max(0, round((syl.end_ms - syl.start_ms) / 10))
                    parts.append(f"{{\\k{dur_cs}}}{syl.text}")
                ass_lines.append(f"Comment: 0,{_fmt(ln.start_ms)},{_fmt(ln.end_ms)},Default,,0,0,0,karaoke,{''.join(parts)}")
            (kmbase / "lyrics" / f"{kid}.ass").write_text("\n".join(ass_lines) + "\n", encoding="utf-8")
            rows.append({"kid": kid, "split": split, "usable": True})

    splits_file = tmp_path / "splits.parquet"
    pq.write_table(pa.Table.from_pylist(rows), splits_file)
    return run_dir, feats_dir, kmbase, splits_file, songs


def _load_meta_train(run_dir, feats_dir, kmbase, splits_file, *, exclude=None, workers=2, gap_hint=False):
    return S.load_split_songs_meta(
        run_dir, ["train"], splits_file, kmbase, ("mix",),
        half_ms=160, min_coverage=0.0, log=lambda *_: None,
        gap_hint=gap_hint, workers=workers, exclude_kids=exclude,
        feats_dir=feats_dir,
    )


def _assert_batches_equal(a: list[D.Batch], b: list[D.Batch]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.ref == y.ref
        np.testing.assert_array_equal(x.sig, y.sig)
        np.testing.assert_array_equal(x.cls, y.cls)
        np.testing.assert_array_equal(x.kind, y.kind)
        np.testing.assert_array_equal(x.scal, y.scal)
        np.testing.assert_array_equal(x.center, y.center)
        np.testing.assert_array_equal(x.own, y.own)
        np.testing.assert_array_equal(x.target, y.target)
        np.testing.assert_array_equal(x.label, y.label)
        np.testing.assert_array_equal(x.valid, y.valid)


def test_stream_meta_holds_no_arrays(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=6, n_val=2)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=2)
    assert len(meta) == 6
    for s in meta:
        assert s.feats == []
        assert s.emis is None
        assert len(s.feat_paths) == 1 and s.feat_paths[0].exists()
        assert s.emis_path is not None and s.emis_path.exists()
        assert s.n_vocab == 6 and s.n_mel == 128
        assert D.npy_shape(s.feat_paths[0])[1] == 128
        assert D.npy_shape(s.emis_path)[1] == 6


def test_every_selected_boundary_seen_once_per_epoch_and_perm_continuation(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=8, n_val=1, n_lines=4)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    kinds = (0, 1, 2)
    counts = [len(S.song_valid_indices(s, kinds, only_ok=True)) for s in meta]
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)
    half = (32, 32)

    # Full epoch (max_items_per_epoch=0): every usable boundary seen exactly once.
    ep_songs, cyc, pos = S.select_epoch_songs(counts, seed=42, perm_cycle=0, perm_pos=0, max_items_per_epoch=0)
    assert sorted(ep_songs) == list(range(len(meta))) and (cyc, pos) == (1, 0)
    batches = list(S.iter_stream_batches(
        meta, ep_songs, batch_size=37, half_bins=half, c_sig=c_sig,
        workers=2, pool_songs=3, interleave=3, prefetch=2, epoch=1, base_seed=42,
        kinds=kinds, only_ok=True, copy_out=True,
    ))
    seen = [r for b in batches for r in b.ref]
    expected = {(i, int(b)) for i in ep_songs for b in S.song_valid_indices(meta[i], kinds, only_ok=True)}
    assert len(seen) == len(expected)
    assert set(seen) == expected

    # Cursor continuation with max_items_per_epoch: every song used before any repeats.
    cap = sum(counts[:3])
    visited_all: list[int] = []
    cyc, pos = 0, 0
    for _ in range(4):
        sel, cyc, pos = S.select_epoch_songs(counts, seed=7, perm_cycle=cyc, perm_pos=pos, max_items_per_epoch=cap)
        visited_all.extend(sel)
    assert len(set(visited_all[:len(meta)])) == len(meta)

    # Per-song cap limits boundaries per song while still seeing each selected boundary exactly once.
    per_song = 5
    capped_batches = list(S.iter_stream_batches(
        meta, [0, 1, 2, 3], batch_size=7, half_bins=half, c_sig=c_sig,
        workers=2, pool_songs=2, interleave=2, epoch=2, base_seed=7,
        kinds=kinds, only_ok=True, max_per_song=per_song, copy_out=True,
    ))
    by_song: dict[int, list[int]] = {}
    for b in capped_batches:
        for si, bi in b.ref:
            by_song.setdefault(si, []).append(bi)
    for si in range(4):
        assert len(by_song[si]) == per_song
        assert len(set(by_song[si])) == per_song


def test_determinism_one_vs_three_workers(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=7, n_val=1, n_lines=3)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    ep_songs = list(range(len(meta)))
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)
    kwargs = dict(
        batch_size=31, half_bins=(16, 16), c_sig=c_sig,
        pool_songs=2, interleave=3, prefetch=2, epoch=3, base_seed=123,
        jitter_ms=50.0, sigma_ms=10.0, augment=True, perturb_p=0.3, perturb_ms=40.0,
        kinds=(0, 1, 2), only_ok=True, copy_out=True,
    )
    b1 = list(S.iter_stream_batches(meta, ep_songs, workers=1, **kwargs))
    b3 = list(S.iter_stream_batches(meta, ep_songs, workers=3, **kwargs))
    _assert_batches_equal(b1, b3)


def test_stream_batch_equals_make_batch_in_memory(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=2, n_val=1, n_lines=3)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    in_mem = [D.load_song(s.kid, run_dir, kmbase=kmbase, feats_dir=feats_dir, gap_hint=False) for s in meta]
    ep_songs = [0, 1]
    half = (16, 16)
    p_seed = S.pool_seed(99, 1, 0)
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)

    # Stream worker builds one pool of both songs.
    stream_batches = list(S.iter_stream_batches(
        meta, ep_songs, batch_size=25, half_bins=half, c_sig=c_sig,
        workers=1, pool_songs=2, interleave=1, epoch=1, base_seed=99,
        jitter_ms=50.0, sigma_ms=10.0, augment=True, perturb_p=0.3, perturb_ms=40.0,
        kinds=(0, 1, 2), only_ok=True, copy_out=True,
    ))

    # Reproduce the exact pool shuffle + make_batch on in-memory songs.
    rng = np.random.default_rng(p_seed)
    items = []
    for li, s in enumerate(in_mem):
        for b in S.song_valid_indices(s, (0, 1, 2), only_ok=True):
            items.append((li, int(b)))
    order = np.arange(len(items), dtype=np.int64)
    rng.shuffle(order)
    shuffled = [items[int(i)] for i in order]
    expected = []
    for a in range(0, len(shuffled), 25):
        ch = shuffled[a:a + 25]
        b = D.make_batch(
            [(in_mem[li], bi) for li, bi in ch], half,
            jitter_ms=50.0, sigma_ms=10.0, rng=rng, augment=True,
            perturb_p=0.3, perturb_ms=40.0,
        )
        b.ref = ch
        expected.append(b)
    _assert_batches_equal(stream_batches, expected)


def test_resume_equals_uninterrupted_and_refuses_config_mismatch(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=6, n_val=2, n_lines=3)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    val = [D.load_song(f"val_{i:02d}", run_dir, kmbase=kmbase, feats_dir=feats_dir, gap_hint=False) for i in range(2)]

    cfg = TrainConfig(half_ms=80, epochs=4, batch_size=32, d_model=16, jitter_ms=30.0, patience=10, seed=5)
    logs_full: list[str] = []
    full = train_model(
        meta, val, cfg, tmp_path / "full", "cpu", log=logs_full.append,
        stream=True, workers=2, pool_songs=2, interleave=2, progress_every=0.0,
    )
    assert any(PROGRESS_RE.match(line) for line in logs_full)

    cfg_half = TrainConfig(half_ms=80, epochs=2, batch_size=32, d_model=16, jitter_ms=30.0, patience=10, seed=5)
    # Simulate an interruption in epoch 3 (after last.pt of epoch 2 was written) with a raising log callback.
    class StopAfterTwo(RuntimeError):
        pass

    ep_seen = 0

    def stop_log(msg: str) -> None:
        nonlocal ep_seen
        if " | val onset MAE " in msg:
            ep_seen += 1
        if ep_seen >= 2 and "epoch-3 " in msg:
            raise StopAfterTwo()

    part_dir = tmp_path / "part"
    with pytest.raises(StopAfterTwo):
        train_model(
            meta, val, cfg, part_dir, "cpu", log=stop_log,
            stream=True, workers=2, pool_songs=2, interleave=2, progress_every=0.0,
        )
    assert (part_dir / "last.pt").exists()

    # Refuse resume with a different config (lr, epochs, or pool_songs).
    with pytest.raises(ValueError, match="different config"):
        train_model(
            meta, val, cfg_half, part_dir, "cpu", log=lambda *_: None,
            stream=True, workers=2, pool_songs=2, interleave=2, resume=True,
        )
    with pytest.raises(ValueError, match="different config"):
        train_model(
            meta, val, cfg, part_dir, "cpu", log=lambda *_: None,
            stream=True, workers=2, pool_songs=3, interleave=2, resume=True,
        )

    # Resume with the same config (and even a different worker count!) matches uninterrupted run exactly.
    resumed = train_model(
        meta, val, cfg, part_dir, "cpu", log=lambda *_: None,
        stream=True, workers=3, pool_songs=2, interleave=2, resume=True, progress_every=0.0,
    )
    assert len(resumed["history"]) == len(full["history"]) == 4
    for r_row, f_row in zip(resumed["history"], full["history"]):
        assert r_row["train_loss"] == pytest.approx(f_row["train_loss"], abs=1e-6)
        assert r_row["b_onset_mae"] == pytest.approx(f_row["b_onset_mae"], abs=1e-6)

    m_full, _ = I.load_model(tmp_path / "full" / "model.pt", "cpu")
    m_res, _ = I.load_model(part_dir / "model.pt", "cpu")
    for k in m_full.state_dict():
        torch.testing.assert_close(m_full.state_dict()[k], m_res.state_dict()[k], atol=0.0, rtol=0.0)


def test_worker_error_surfaces(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=4, n_val=1, n_lines=2)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    # Delete one feature file after metadata loading so the worker crashes while hydrating.
    meta[2].feat_paths[0].unlink()
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)
    with pytest.raises(RuntimeError, match="worker"):
        list(S.iter_stream_batches(
            meta, [0, 1, 2, 3], batch_size=16, half_bins=(16, 16), c_sig=c_sig,
            workers=2, pool_songs=2, interleave=2, epoch=1, base_seed=0,
        ))


def test_exclude_kids_drops_train_only(tmp_path, monkeypatch):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=4, n_val=2, n_lines=2)
    excl_file = tmp_path / "exclude.txt"
    excl_file.write_text("# comment line\ntrain_01  # inline comment\n\nval_00\n", encoding="utf-8")
    excl = S.read_exclude_kids(excl_file)
    assert excl == {"train_01", "val_00"}

    tr_meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, exclude=excl, workers=2)
    assert [s.kid for s in tr_meta] == ["train_00", "train_02", "train_03"]

    # Val loader is never given exclude_kids (matching train.main).
    real_load_song = D.load_song

    def _patched_load_song(kid, rd, **kw):
        kw.setdefault("feats_dir", feats_dir)
        return real_load_song(kid, rd, **kw)

    monkeypatch.setattr("kugiri.refine.train.load_song", _patched_load_song)
    val_songs = load_split_songs(run_dir, ["val"], splits_file, kmbase, ("mix",), half_ms=160,
                                 min_coverage=0.0, log=lambda *_: None, gap_hint=False)
    assert [s.kid for s in val_songs] == ["val_00", "val_01"]


def test_ipc_dtype_float16(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=2, n_val=1, n_lines=2)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)
    b32 = list(S.iter_stream_batches(
        meta, [0, 1], batch_size=16, half_bins=(8, 8), c_sig=c_sig,
        workers=2, pool_songs=1, interleave=2, epoch=1, base_seed=3, ipc_dtype="float32",
    ))
    b16 = list(S.iter_stream_batches(
        meta, [0, 1], batch_size=16, half_bins=(8, 8), c_sig=c_sig,
        workers=2, pool_songs=1, interleave=2, epoch=1, base_seed=3, ipc_dtype="float16",
    ))
    assert b16[0].sig.dtype == np.float16
    np.testing.assert_allclose(b16[0].sig.astype(np.float32), b32[0].sig, rtol=1e-3, atol=2e-3)


def test_meta_cache_is_reused_and_rebuilt_on_other_settings(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=4, n_val=1, n_lines=2)
    cache = tmp_path / "c" / "meta.pkl"
    kw = dict(half_ms=160, min_coverage=0.0, feats_dir=feats_dir, workers=1)

    def load(**more):
        logs: list[str] = []
        songs = S.cached_split_songs_meta(cache, run_dir, ["train"], splits_file, kmbase, ("mix",), log=logs.append,
                                          **{**kw, **more})
        return songs, "\n".join(logs)

    first, log1 = load()
    again, log2 = load(workers=2)  # the worker count does not matter
    assert "from" not in log1 and "4 songs from" in log2
    assert S.song_kids_hash(first) == S.song_kids_hash(again)
    np.testing.assert_array_equal(first[1].hyp_start, again[1].hyp_start)
    assert again[1].emis is None and again[1].feats == []
    fewer, log3 = load(exclude_kids={"train_01"})
    assert "4 songs from" in log3 and "excluded 1 songs" in log3  # only filtered, nothing is read again
    assert [s.kid for s in fewer] == ["train_00", "train_02", "train_03"]
    assert len(load()[0]) == 4  # the excluded song is still in the cache
    assert "rebuilding" in load(half_ms=200)[1]


def _hold_pool(meta, pids) -> None:
    c_sig = D.n_signal_channels(1, meta[0].n_vocab, mel=meta[0].n_mel)
    pool = S.StreamPool(workers=2, batch_size=64, c_sig=c_sig, win_bins=193, prefetch=4, pool_songs=2, interleave=2)
    batches = pool.iter_epoch(meta, list(range(len(meta))), epoch=1, base_seed=0, half_bins=(96, 96))
    next(batches)
    time.sleep(1.0)  # both workers now have undelivered batches in their queues
    for p in pool._procs:
        pids.put(p.pid)
    time.sleep(60)


def test_busy_workers_exit_when_the_main_process_is_killed(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=4, n_val=1, n_lines=40)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    ctx = mp.get_context("spawn")
    pids = ctx.Queue()
    main = ctx.Process(target=_hold_pool, args=(meta, pids))
    main.start()
    workers = [psutil.Process(pids.get(timeout=30)) for _ in range(2)]
    main.kill()
    main.join()
    _, alive = psutil.wait_procs(workers, timeout=10)
    for p in alive:
        p.kill()
    assert not alive


def test_read_songs_matches_hydrate_song(tmp_path):
    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=3, n_val=1, n_lines=2)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    got = S.read_songs(meta)
    for a, b in zip(got, [D.hydrate_song(s) for s in meta], strict=True):
        assert a.kid == b.kid
        np.testing.assert_array_equal(a.feats[0], b.feats[0])
        np.testing.assert_array_equal(a.emis, b.emis)
    assert S.read_songs(got) == got  # nothing left to read


def test_probs_copy_gives_the_same_songs(tmp_path):
    from kugiri.refine import probs as P

    run_dir, feats_dir, kmbase, splits_file, _ = _write_synth_dataset(tmp_path, n_train=3, n_val=1, n_lines=2)
    meta = _load_meta_train(run_dir, feats_dir, kmbase, splits_file, workers=1)
    want = [D.hydrate_song(s).emis for s in meta]
    out = tmp_path / "other_disk"
    out.mkdir()
    with pytest.raises(ValueError):
        P.use_probs_dir(meta, out)
    P.convert(sorted(run_dir.glob("*.emission.npy")), out)
    assert P.use_probs_dir(meta, out) == 3 and all(s.emis_path.parent == out for s in meta)
    for got in (S.read_songs(meta), [D.hydrate_song(s) for s in meta]):
        for a, b in zip(got, want, strict=True):
            assert a.emis.dtype == np.float16
            np.testing.assert_array_equal(a.emis, b)
