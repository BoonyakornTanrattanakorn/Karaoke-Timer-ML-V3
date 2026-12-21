"""Train the Stage B refiner on Stage A hypotheses -> Karaoke Mugen reference times.

    uv run python -m kugiri.refine.train --run-name pilot_global_mix --out data/refine/pilot_v0

Needs the Stage A run to have been made with ``--save-emissions`` (``<kid>.json`` + emissions) and
the pilot split file. Writes to ``--out``:

    model.pt         best-on-val checkpoint (+ model config, decode mode, feature sources)
    bias.json        constant per-kind bias (median reference - Stage A on the train songs): the cheap baseline
    train_log.json   per-epoch losses and validation errors, Stage A coverage numbers

Heads (v1). ``--kinds 0`` trains the onset model, ``--kinds 1,2`` the end model (kinds: 0 onset, 1 inner end,
2 line end; see ``dataset.py``). ``--left-ms/--right-ms`` give the end model its own asymmetric window.
Gap hint: the default hides the KM gap syllables from the model (``--no-gap-hint``, see ``classes.py``), the
honest setting for plain lyrics; ``--gap-hint`` reproduces pilot v0, which sees them. On the pilot the two
differ by less than the validation noise (``data/runs/pilot_refined_v1/summary.md``).

Loss: cross-entropy of the softmax over the 5 ms bins against a Gaussian soft label
(``--sigma-ms``); only boundaries whose reference is inside the window count. Early stopping on
validation ``mean(onset MAE, end MAE)`` of the decoded estimate, measured over ALL validation
boundaries (also those whose reference lies outside the window), so it is comparable to Stage A.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from kugiri.config import DATA_DIR, KMBASE_DIR, MANIFEST_DIR
from kugiri.durable import write_durable, write_text_durable
from kugiri.refine.dataset import (
    DEFAULT_HALF_MS, HOP_MS, KIND_NAMES, SongData, all_items, coverage, iter_batches, load_song, n_signal_channels,
)


def _atomic_write_text(text: str, path: Path) -> None:
    write_text_durable(path, text)


def _atomic_save_torch(obj, path: Path) -> None:
    import torch

    write_durable(path, lambda f: torch.save(obj, f))


def _song_dims(song: SongData) -> tuple[int, int, int]:
    """(n_sources, mel_dim, vocab) without requiring emission/mel arrays to be loaded."""
    if song.feats:
        n_sources, mel = len(song.feats), int(song.feats[0].shape[1])
    else:
        n_sources, mel = len(song.feat_paths), int(song.n_mel)
    vocab = int(song.emis.shape[1]) if song.emis is not None else int(song.n_vocab)
    return n_sources, mel, vocab


def window_bins(cfg: "TrainConfig") -> tuple[int, int]:
    return (cfg.left_ms or cfg.half_ms) // HOP_MS, (cfg.right_ms or cfg.half_ms) // HOP_MS


@dataclass
class TrainConfig:
    half_ms: int = DEFAULT_HALF_MS
    epochs: int = 30
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-2
    sigma_ms: float = 10.0
    jitter_ms: float = 120.0
    perturb_p: float = 0.3  # fraction of training windows whose Stage A time is replaced by reference + noise
    perturb_ms: float = 60.0
    patience: int = 6
    seed: int = 0
    d_model: int = 128
    dropout: float = 0.1
    decode: str = "median"
    max_items_per_epoch: int = 0  # 0 = all boundaries
    sources: tuple[str, ...] = ("mix",)
    gap_hint: bool = False  # True: expose the KM gap syllables (pilot v0). False: plain-lyrics setting (default)
    kinds: tuple[int, ...] = (0, 1, 2)  # boundary kinds this model predicts
    left_ms: int = 0  # window before the Stage A time (0 = half_ms)
    right_ms: int = 0  # window after it (0 = half_ms)
    val_q: float = 0.5  # quantile used for the early-stopping decode
    amp: bool = False  # bfloat16 autocast in the training forward pass (faster on a shared GPU)


class Uploader:
    """Copies batch arrays to the device without waiting for the GPU.

    On CUDA the arrays go through a few reused page-locked buffers, so the next batch is prepared while the
    GPU still works on the previous ones. The source arrays may be reused as soon as the call returns.
    """

    def __init__(self, device: str, slots: int = 3) -> None:
        self.device = device
        self.cuda = str(device).startswith("cuda")
        self._bufs: list[dict] = [{} for _ in range(slots)]
        self._done: list = [None] * slots
        self._i = 0

    def __call__(self, **arrays: np.ndarray) -> dict:
        import torch

        if not self.cuda:
            return {k: torch.from_numpy(v).to(self.device) for k, v in arrays.items()}
        i, self._i = self._i, (self._i + 1) % len(self._bufs)
        if self._done[i] is not None:
            self._done[i].synchronize()  # the GPU may still be reading this slot
        out = {}
        for k, v in arrays.items():
            src = torch.from_numpy(v)
            buf = self._bufs[i].get(k)
            if buf is None or buf.dtype != src.dtype or buf.shape[1:] != src.shape[1:] or len(buf) < len(src):
                buf = self._bufs[i][k] = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
            view = buf[:len(src)]
            view.copy_(src)
            out[k] = view.to(self.device, non_blocking=True)
        self._done[i] = torch.cuda.Event()
        self._done[i].record()
        return out


def lower_priority() -> None:
    from kugiri.refine.infer import _lower_priority

    _lower_priority()


def val_errors(model, songs: list[SongData], device: str, decode: str, q: float = 0.5) -> dict[str, float]:
    """Decoded-estimate vs Stage A errors (ms) over the boundaries of ``songs`` that ``model`` predicts and
    that have a usable reference. ``score`` = mean of the onset MAE and the end MAE for the groups the model
    covers (a model without onsets is scored on its ends only and vice versa)."""
    from kugiri.refine.infer import model_kinds, predict_boundaries

    kinds = model_kinds(model)
    errs = {k: [] for k in KIND_NAMES}
    base = {k: [] for k in KIND_NAMES}
    for s in songs:
        pred = predict_boundaries(model, s, device, decode=decode, q=q)
        tgt, cen, ok = s.targets(), s.centers(), s.b_ok
        for kd, name in enumerate(KIND_NAMES):
            if kd not in kinds:
                continue
            m = (s.b_kind == kd) & ok
            errs[name].append(pred[m] - tgt[m])
            base[name].append(cen[m] - tgt[m])
    nan = float("nan")
    out: dict[str, float] = {}
    for tag, d in (("b", errs), ("a", base)):
        cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in d.items()}
        on = np.abs(cat["onset"])
        ends = np.abs(np.concatenate([cat["end_gap"], cat["end_line"]]))
        out[f"{tag}_onset_mae"] = float(on.mean()) if on.size else nan
        out[f"{tag}_onset_med"] = float(np.median(on)) if on.size else nan
        out[f"{tag}_on100"] = float((on <= 100).mean()) if on.size else nan
        out[f"{tag}_end_mae"] = float(ends.mean()) if ends.size else nan
        out[f"{tag}_line_mae"] = float(np.abs(cat["end_line"]).mean()) if cat["end_line"].size else nan
        out[f"{tag}_line_bias"] = float(cat["end_line"].mean()) if cat["end_line"].size else nan
    parts = [v for v in (out["b_onset_mae"], out["b_end_mae"]) if not math.isnan(v)]
    out["score"] = float(np.mean(parts)) if parts else nan
    return out


def train_model(train: list[SongData], val: list[SongData], cfg: TrainConfig, out_dir: Path, device: str,
                log=print, prefix: str = "", *, stream: bool = False, workers: int = 4, pool_songs: int = 64,
                interleave: int = 4, max_per_song: int = 0, prefetch: int = 2, ipc_dtype: str = "float32",
                resume: bool = False, progress_every: float = 30.0) -> dict:
    import torch

    from kugiri.refine.infer import fit_bias
    from kugiri.refine.model import Refiner, n_params
    from kugiri.refine.stream import (
        StreamPool,
        count_epoch_batches,
        estimate_total_steps,
        select_epoch_songs,
        song_kids_hash,
        song_valid_indices,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / f"{prefix}last.pt"
    model_path = out_dir / f"{prefix}model.pt"
    log_path = out_dir / f"{prefix}train_log.json"
    bias_path = out_dir / f"{prefix}bias.json"

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    half = window_bins(cfg)
    L = sum(half) + 1
    first = train[0]
    n_sources, mel, vocab = _song_dims(first)
    c_sig = n_signal_channels(n_sources, vocab, mel=mel)
    model = Refiner(c_sig, L, d=cfg.d_model, dropout=cfg.dropout, n_left=half[0]).to(device)
    model.kinds = tuple(cfg.kinds)

    kids_hash = song_kids_hash(train)
    resume_meta = {
        "cfg": asdict(cfg),
        "stream": bool(stream),
        "pool_songs": int(pool_songs) if stream else 0,
        "interleave": int(interleave) if stream else 0,
        "max_per_song": int(max_per_song) if stream else 0,
        "n_train_songs": len(train),
        "train_kids_hash": kids_hash,
    }

    if stream:
        raw_counts = [len(song_valid_indices(s, cfg.kinds, only_ok=True)) for s in train]
        song_counts = [min(c, max_per_song) if max_per_song > 0 else c for c in raw_counts]
        total_items = sum(song_counts)
        total = estimate_total_steps(
            train, cfg.kinds, seed=cfg.seed, epochs=cfg.epochs, batch_size=cfg.batch_size,
            pool_songs=pool_songs, max_items_per_epoch=cfg.max_items_per_epoch, max_per_song=max_per_song,
            only_ok=True,
        )
        steps_per_epoch = max(1, math.ceil(total / max(cfg.epochs, 1)))
        items: list[tuple[int, int]] = []
    else:
        song_counts = []
        items = all_items(train, cfg.kinds, only_ok=True)
        total_items = len(items)
        steps_per_epoch = math.ceil(min(len(items), cfg.max_items_per_epoch or len(items)) / cfg.batch_size)
        total = steps_per_epoch * cfg.epochs

    if total <= 0:
        raise ValueError("no usable training boundaries for the selected kinds/config")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total, pct_start=0.1, anneal_strategy="cos")
    rng = np.random.default_rng(cfg.seed)

    hist: list[dict] = []
    best, bad = float("inf"), 0
    start_ep = 1
    global_step = 0
    perm_cycle, perm_pos = 0, 0
    stopped_early = False

    if resume:
        if not last_path.exists():
            raise FileNotFoundError(f"cannot resume: {last_path} does not exist")
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        saved_meta = ck.get("resume_meta")
        if saved_meta != resume_meta:
            diffs = []
            if isinstance(saved_meta, dict):
                for key in sorted(set(saved_meta) | set(resume_meta)):
                    if saved_meta.get(key) != resume_meta.get(key):
                        diffs.append(f"{key}: saved={saved_meta.get(key)!r} vs current={resume_meta.get(key)!r}")
            else:
                diffs.append("missing resume_meta in checkpoint")
            raise ValueError("cannot resume with a different config: " + "; ".join(diffs))
        model.load_state_dict(ck["state"])
        model.kinds = tuple(ck.get("kinds", cfg.kinds))
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng_np"]
        if ck.get("rng_np_global") is not None:
            np.random.set_state(ck["rng_np_global"])
        if ck.get("rng_torch") is not None:
            torch.set_rng_state(ck["rng_torch"].cpu())
        if ck.get("rng_cuda") is not None and str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng_cuda"]])
        if ck.get("rng_py") is not None:
            random.setstate(ck["rng_py"])
        hist = list(ck["hist"])
        best = float(ck["best"])
        bad = int(ck["bad"])
        start_ep = int(ck["epoch"]) + 1
        global_step = int(ck["global_step"])
        perm_cycle = int(ck["perm_cycle"])
        perm_pos = int(ck["perm_pos"])
        bias = ck["bias"]
        cov = ck["cov"]
        base_val = ck["val_stage_a"]
        stopped_early = bool(ck.get("stopped_early", False))
        log(f"resumed from {last_path} after epoch {ck['epoch']} (step {global_step}/{total}, best {best:.1f}, bad {bad})")
        if stopped_early or start_ep > cfg.epochs:
            log(f"nothing left to train (stopped_early={stopped_early}, epoch {ck['epoch']}/{cfg.epochs})")
            return {"best": best, "history": hist, "bias": bias}
    else:
        log(f"model: {n_params(model) / 1e6:.2f} M params, window -{half[0] * HOP_MS}/+{half[1] * HOP_MS} ms ({L} bins), "
            f"kinds {cfg.kinds}, gap hint {cfg.gap_hint}, c_sig {c_sig}, stream {stream}")
        bias = fit_bias(train)
        _atomic_write_text(json.dumps(bias, indent=1), bias_path)
        cov = coverage(train, cfg.left_ms or cfg.half_ms, cfg.right_ms or cfg.half_ms)
        log(f"train Stage A within window: {cov}; constant bias {bias}")
        base_val = val_errors(model, val, device, cfg.decode, cfg.val_q) if val else {}
        if base_val:
            log(f"val Stage A: onset MAE {base_val['a_onset_mae']:.1f} ms, end MAE {base_val['a_end_mae']:.1f}, "
                f"line-end MAE {base_val['a_line_mae']:.1f}")

    stream_pool: StreamPool | None = None
    upload = Uploader(device)
    try:
        if stream:
            stream_pool = StreamPool(
                workers=workers,
                batch_size=cfg.batch_size,
                c_sig=c_sig,
                win_bins=L,
                prefetch=prefetch,
                interleave=interleave,
                pool_songs=pool_songs,
                ipc_dtype=ipc_dtype,
            )
            log(f"stream pool: {stream_pool.workers} workers, pool_songs {pool_songs}, interleave {interleave}, "
                f"max_per_song {max_per_song}, shm {stream_pool.shm_total_bytes / 1e6:.1f} MB ({ipc_dtype})")

        for ep in range(start_ep, cfg.epochs + 1):
            t0 = time.perf_counter()
            t_prog = t0
            model.train()
            if stream:
                assert stream_pool is not None
                ep_songs, perm_cycle, perm_pos = select_epoch_songs(
                    song_counts, seed=cfg.seed, perm_cycle=perm_cycle, perm_pos=perm_pos,
                    max_items_per_epoch=cfg.max_items_per_epoch,
                )
                batch_iter = stream_pool.iter_epoch(
                    train,
                    ep_songs,
                    epoch=ep,
                    base_seed=cfg.seed,
                    half_bins=half,
                    jitter_ms=cfg.jitter_ms,
                    sigma_ms=cfg.sigma_ms,
                    augment=True,
                    vocab=vocab,
                    perturb_p=cfg.perturb_p,
                    perturb_ms=cfg.perturb_ms,
                    kinds=cfg.kinds,
                    only_ok=True,
                    max_per_song=max_per_song,
                    copy_out=False,
                )
                ep_steps_expected = count_epoch_batches(song_counts, ep_songs, pool_songs=pool_songs, batch_size=cfg.batch_size)
            else:
                ep_items = items
                if cfg.max_items_per_epoch and len(items) > cfg.max_items_per_epoch:
                    sel = rng.choice(len(items), cfg.max_items_per_epoch, replace=False)
                    ep_items = [items[i] for i in sel]
                batch_iter = iter_batches(
                    train, ep_items, cfg.batch_size, half, shuffle=True, seed=int(rng.integers(1 << 30)),
                    jitter_ms=cfg.jitter_ms, sigma_ms=cfg.sigma_ms, augment=True,
                    perturb_p=cfg.perturb_p, perturb_ms=cfg.perturb_ms,
                )
                ep_steps_expected = steps_per_epoch

            # summed on the device: reading the loss after every step would make the CPU wait for the GPU
            tot, cnt = torch.zeros((), dtype=torch.float64, device=device), 0
            seen_bounds = 0
            for b in batch_iter:
                global_step += 1
                seen_bounds += int(b.sig.shape[0])
                if b.valid.any():
                    t = upload(sig=b.sig, cls=b.cls, kind=b.kind, scal=b.scal, label=b.label, valid=b.valid)
                    sig_t = t["sig"]
                    if sig_t.dtype != torch.float32:
                        sig_t = sig_t.float()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.amp and str(device).startswith("cuda")):
                        logits = model(sig_t, t["cls"], t["kind"], t["scal"])
                    lab, ok = t["label"], t["valid"]
                    loss = -(lab * torch.log_softmax(logits.float(), dim=1)).sum(1)
                    loss = (loss * ok).sum() / ok.sum().clamp(min=1)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    if sched.last_epoch < total - 1:
                        sched.step()
                    n_ok = int(b.valid.sum())
                    tot += loss.detach().double() * n_ok
                    cnt += n_ok
                now = time.perf_counter()
                if now - t_prog >= progress_every:
                    rate = seen_bounds / max(now - t0, 1e-6)
                    log(f"[{global_step}/{total}] epoch-{ep} loss {float(tot) / max(cnt, 1):.3f} {rate:.0f} b/s")
                    t_prog = now

            row = {
                "epoch": ep,
                "train_loss": float(tot) / max(cnt, 1),
                "seconds": time.perf_counter() - t0,
                "n_items": seen_bounds,
                "rate_bps": seen_bounds / max(time.perf_counter() - t0, 1e-6),
                "steps": ep_steps_expected,
            }
            if val:
                row.update(val_errors(model, val, device, cfg.decode, cfg.val_q))
            hist.append(row)
            msg = f"[{global_step}/{total}] epoch-{ep} loss {row['train_loss']:.3f} ({row['seconds']:.0f}s, {row['rate_bps']:.0f} b/s)"
            if val:
                msg += (f" | val onset MAE {row['b_onset_mae']:.1f} (A {row['a_onset_mae']:.1f}) on100 {row['b_on100']:.1%}"
                        f" end MAE {row['b_end_mae']:.1f} (A {row['a_end_mae']:.1f}) line {row['b_line_mae']:.1f}"
                        f" (A {row['a_line_mae']:.1f})")
            log(msg)
            score = row.get("score", -row["train_loss"])
            if score < best:
                best, bad = score, 0
                _atomic_save_torch({"state": model.state_dict(), "model_cfg": model.cfg, "decode": cfg.decode,
                                    "sources": list(cfg.sources), "train_cfg": asdict(cfg), "epoch": ep, "val": row,
                                    "bias": bias, "kinds": list(cfg.kinds)}, model_path)
            else:
                bad += 1
                if bad >= cfg.patience:
                    stopped_early = True
            _atomic_write_text(
                json.dumps({"config": asdict(cfg), "coverage": cov, "bias": bias, "val_stage_a": base_val, "history": hist},
                           indent=1),
                log_path,
            )
            _atomic_save_torch({
                "format_version": 1,
                "epoch": ep,
                "state": model.state_dict(),
                "model_cfg": model.cfg,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "resume_meta": resume_meta,
                "best": best,
                "bad": bad,
                "hist": hist,
                "bias": bias,
                "cov": cov,
                "val_stage_a": base_val,
                "global_step": global_step,
                "total_steps": total,
                "steps_per_epoch": steps_per_epoch,
                "perm_cycle": perm_cycle,
                "perm_pos": perm_pos,
                "n_train_items": total_items,
                "rng_np": rng.bit_generator.state,
                "rng_np_global": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") and torch.cuda.is_available() else None,
                "rng_py": random.getstate(),
                "kinds": list(cfg.kinds),
                "sources": list(cfg.sources),
                "decode": cfg.decode,
                "stopped_early": stopped_early,
            }, last_path)
            if stopped_early:
                log(f"early stop at epoch {ep} (best {best:.1f})")
                break
    finally:
        if stream_pool is not None:
            stream_pool.close()
    return {"best": best, "history": hist, "bias": bias}


def tune_inference(model, val: list[SongData], device: str, log=print, end_model=None) -> dict:
    """Pick decode mode / passes / monotone repair on the VALIDATION songs only (never on test).

    Score = mean(onset MAE, scored-end MAE) of the final per-unit times against the reference, i.e. what
    the metrics see after post-processing. For a model without ends (v1 onset model) only the onsets count.
    """
    from kugiri.refine.infer import model_kinds, refine_song

    best, best_cfg, table = float("inf"), {"decode": "median", "iters": 1, "monotone": True}, []
    if not val:
        return best_cfg
    for decode in ("median", "mean", "argmax"):
        for iters in (1, 2):
            for mono in (True, False):
                on, en = [], []
                for s in val:
                    start, end = refine_song(model, s, device, iters=iters, decode=decode, monotone=mono,
                                             end_model=end_model)
                    on.append(np.abs(start - s.st.ref_start))
                    m = s.st.real_end
                    en.append(np.abs(end - s.st.ref_end)[m])
                on_mae, en_mae = float(np.concatenate(on).mean()), float(np.concatenate(en).mean())
                has_end = end_model is not None or any(k in model_kinds(model) for k in (1, 2))
                score = 0.5 * (on_mae + en_mae) if has_end else on_mae
                table.append({"decode": decode, "iters": iters, "monotone": mono, "onset_mae": on_mae,
                              "end_mae": en_mae, "score": score})
                if score < best:
                    best, best_cfg = score, {"decode": decode, "iters": iters, "monotone": mono}
    for r in sorted(table, key=lambda r: r["score"])[:4]:
        log(f"  tune {r['decode']:6s} iters {r['iters']} mono {r['monotone']!s:5s} onset MAE {r['onset_mae']:.1f} end MAE {r['end_mae']:.1f}")
    best_cfg["table"] = table
    return best_cfg


def tune_end(model, val: list[SongData], device: str, log=print, decode: str = "median") -> dict:
    """End-model inference settings on the validation songs: decode quantile ``q`` and the line-end clip
    (``line_clip_ms``: max time a line end may run past the next line's start; None = no clip).
    Objective: mean abs error of the line ends (the quantity this model is for)."""
    from kugiri.refine.infer import boundaries_to_times, predict_boundaries

    cache = [(s, {q: predict_boundaries(model, s, device, decode=decode, q=q) for q in (0.4, 0.5, 0.6)}) for s in val]
    table = []
    for q in (0.4, 0.5, 0.6):
        for clip in (None, 0.0, 250.0, 500.0, 1000.0):
            le, ie = [], []
            for s, preds in cache:
                _, end = boundaries_to_times(s, preds[q], monotone=False, line_clip_ms=clip)
                st = s.st
                le.append(np.abs(end - st.ref_end)[st.end_kind == 2])
                ie.append(np.abs(end - st.ref_end)[(st.end_kind != 2) & st.real_end])
            table.append({"q": q, "line_clip_ms": clip, "line_mae": float(np.concatenate(le).mean()),
                          "inner_mae": float(np.concatenate(ie).mean()) if ie and np.concatenate(ie).size else float("nan")})
    best = min(table, key=lambda r: r["line_mae"])
    for r in sorted(table, key=lambda r: r["line_mae"])[:4]:
        log(f"  tune-end q {r['q']} clip {r['line_clip_ms']} line MAE {r['line_mae']:.1f} inner MAE {r['inner_mae']:.1f}")
    return {"q": best["q"], "line_clip_ms": best["line_clip_ms"], "table": table}


def load_split_songs(run_dir: Path, splits: list[str], splits_file: Path, kmbase: Path, sources, *, limit: int = 0,
                     half_ms: int = DEFAULT_HALF_MS, min_coverage: float = 0.3, log=print,
                     gap_hint: bool = False, exclude_kids: set[str] | None = None) -> list[SongData]:
    import pyarrow.parquet as pq

    rows = pq.read_table(splits_file).to_pylist()
    kids = [r["kid"] for r in rows if r["split"] in splits and r.get("usable", True)]
    if exclude_kids:
        before = len(kids)
        kids = [k for k in kids if k not in exclude_kids]
        if before != len(kids):
            log(f"{'+'.join(splits)}: excluded {before - len(kids)} songs via --exclude-kids")
    if limit:
        kids = kids[:limit]
    out = []
    for kid in kids:
        try:
            song = load_song(kid, run_dir, kmbase=kmbase, sources=sources, gap_hint=gap_hint)
        except Exception as e:
            log(f"  skip {kid}: {type(e).__name__}: {e}")
            continue
        cov = coverage([song], half_ms)["onset"]
        if cov < min_coverage:  # whole-song Stage A failure: nothing local to refine
            log(f"  drop {kid}: only {cov:.0%} of Stage A onsets within +-{half_ms} ms of the reference")
            continue
        out.append(song)
    log(f"{'+'.join(splits)}: {len(out)}/{len(kids)} songs, {sum(len(s) for s in out)} boundaries")
    return out


def merge_and_tune(paths: list[Path], out_dir: Path, run_dir: Path, a, sources, device: str) -> int:
    """``--merge``: seed ensemble of already trained checkpoints, inference settings re-tuned on val."""
    import torch

    from kugiri.refine.infer import ck_gap_hint, load_model, merge_checkpoints

    out_dir.mkdir(parents=True, exist_ok=True)
    first = torch.load(paths[0], map_location="cpu", weights_only=False)
    hint = ck_gap_hint(first)
    ck_path = merge_checkpoints(paths, out_dir / "model.pt")
    val = load_split_songs(run_dir, ["val"], a.splits_file, a.kmbase, sources, limit=a.limit_songs, half_ms=a.half_ms,
                           gap_hint=hint)
    model, ck = load_model(ck_path, device)
    kinds = tuple(ck.get("kinds", (0, 1, 2)))
    if kinds and 0 not in kinds:
        tuned = tune_end(model, val, device, decode=ck.get("decode", "median"))
    else:
        tuned = tune_inference(model, val, device)
    ck["infer"] = {k: v for k, v in tuned.items() if k != "table"}
    _atomic_save_torch(ck, ck_path)
    (out_dir / "infer_config.json").write_text(json.dumps(tuned, indent=1), encoding="utf-8")
    print(f"merged {len(paths)} checkpoints -> {ck_path}; inference settings chosen on val: {ck['infer']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True, help="Stage A run with emissions (data/runs/<name>)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits-file", type=Path, default=MANIFEST_DIR / "pilot_splits.parquet")
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    ap.add_argument("--sources", default="mix", help="comma list: mix[,vocals] (vocals needs separated audio for every song)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-songs", type=int, default=0)
    d = TrainConfig()
    ap.add_argument("--half-ms", type=int, default=d.half_ms)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--sigma-ms", type=float, default=d.sigma_ms)
    ap.add_argument("--jitter-ms", type=float, default=d.jitter_ms)
    ap.add_argument("--perturb-p", type=float, default=d.perturb_p)
    ap.add_argument("--perturb-ms", type=float, default=d.perturb_ms)
    ap.add_argument("--patience", type=int, default=d.patience)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--d-model", type=int, default=d.d_model)
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--decode", choices=("median", "mean", "argmax"), default=d.decode)
    ap.add_argument("--max-items-per-epoch", type=int, default=d.max_items_per_epoch)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--kinds", default="0,1,2", help="boundary kinds this model predicts: 0 onset, 1 inner end, 2 line end")
    ap.add_argument("--left-ms", type=int, default=d.left_ms, help="window before the Stage A time (default --half-ms)")
    ap.add_argument("--right-ms", type=int, default=d.right_ms, help="window after the Stage A time (default --half-ms)")
    ap.add_argument("--val-q", type=float, default=d.val_q)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=d.amp, help="bfloat16 autocast when training")
    ap.add_argument("--gap-hint", action=argparse.BooleanOptionalAction, default=d.gap_hint,
                    help="expose the KM gap syllables to the model (--no-gap-hint = plain-lyrics setting)")
    ap.add_argument("--merge", nargs="+", type=Path, default=None, metavar="MODEL.PT",
                    help="no training: merge these same-config checkpoints (seeds) into --out/model.pt as an "
                    "ensemble and tune its inference settings on val")
    ap.add_argument("--tag", default="", help="file prefix: 'end' -> end_model.pt, end_train_log.json, ...")
    ap.add_argument("--end-model", default=None, help="onset model only: companion end checkpoint (file in --out, "
                    "e.g. end_model.pt); recorded in model.pt and used when tuning")
    ap.add_argument("--stream", action="store_true",
                    help="streaming mode for large datasets: keep only metadata for train songs in RAM and "
                    "read song pools sequentially in worker processes")
    ap.add_argument("--workers", type=int, default=4, help="worker processes for streaming mode (default 4)")
    ap.add_argument("--pool-songs", type=int, default=64, help="songs per sequential read pool in streaming mode")
    ap.add_argument("--interleave", type=int, default=4,
                    help="number of pools interleaved per wave (fixed independently of --workers for determinism)")
    ap.add_argument("--max-per-song", type=int, default=0,
                    help="optional per-song boundary cap per epoch in streaming mode (0 = no cap)")
    ap.add_argument("--prefetch", type=int, default=2, help="shared-memory batch slots per worker")
    ap.add_argument("--ipc-dtype", choices=("float32", "float16"), default="float32",
                    help="dtype for batch signal tensors in shared memory")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out>/<prefix>last.pt (refuses a different config)")
    ap.add_argument("--exclude-kids", type=Path, default=None,
                    help="file with one kid per line (# comments) to drop from TRAIN only")
    ap.add_argument("--meta-cache", type=Path, default=None,
                    help="streaming: pickle of the loaded song metadata, reused by later seeds / resumes "
                    "(delete it after re-running Stage A)")
    ap.add_argument("--probs-dir", type=Path, default=None,
                    help="streaming: read the Stage A probabilities from this copy (kugiri.refine.probs), e.g. on "
                    "another disk than the features")
    ap.add_argument("--progress-every", type=float, default=30.0,
                    help="minimum seconds between in-epoch progress lines")
    a = ap.parse_args(argv)

    import torch

    from kugiri.keepawake import keep_awake
    from kugiri.refine.stream import cached_split_songs_meta, read_exclude_kids

    keep_awake()
    lower_priority()
    log = lambda msg: print(msg, flush=True)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sources = tuple(s for s in a.sources.split(",") if s)
    kinds = tuple(int(x) for x in a.kinds.split(",") if x != "")
    cfg = TrainConfig(half_ms=a.half_ms, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, sigma_ms=a.sigma_ms,
                      weight_decay=a.weight_decay, jitter_ms=a.jitter_ms, perturb_p=a.perturb_p,
                      perturb_ms=a.perturb_ms, patience=a.patience, seed=a.seed, d_model=a.d_model,
                      dropout=a.dropout, decode=a.decode, max_items_per_epoch=a.max_items_per_epoch,
                      sources=sources, gap_hint=a.gap_hint, kinds=kinds, left_ms=a.left_ms, right_ms=a.right_ms,
                      val_q=a.val_q, amp=a.amp)
    run_dir = a.runs_dir / a.run_name
    if a.merge:
        return merge_and_tune(a.merge, a.out, run_dir, a, sources, device)
    exclude = read_exclude_kids(a.exclude_kids)
    # whole-song Stage A failures (< 30% of onsets within the window) are dropped from train AND from the
    # validation used for model selection only; inference / the report keep every song.
    if a.stream:
        train = cached_split_songs_meta(a.meta_cache, run_dir, ["train"], a.splits_file, a.kmbase, sources,
                                        limit=a.limit_songs, half_ms=a.half_ms, log=log, gap_hint=a.gap_hint,
                                        workers=a.workers, exclude_kids=exclude, progress_every=a.progress_every)
        if a.probs_dir:
            from kugiri.refine.probs import use_probs_dir

            use_probs_dir(train, a.probs_dir, log=log)
    else:
        train = load_split_songs(run_dir, ["train"], a.splits_file, a.kmbase, sources, limit=a.limit_songs,
                                 half_ms=a.half_ms, log=log, gap_hint=a.gap_hint, exclude_kids=exclude)
    val = load_split_songs(run_dir, ["val"], a.splits_file, a.kmbase, sources, limit=a.limit_songs, half_ms=a.half_ms,
                           log=log, gap_hint=a.gap_hint)
    if not train:
        print("no usable training songs", file=sys.stderr)
        return 1
    pre = f"{a.tag}_" if a.tag else ""
    train_model(train, val, cfg, a.out, device, log=log, prefix=pre, stream=a.stream, workers=a.workers,
                pool_songs=a.pool_songs, interleave=a.interleave, max_per_song=a.max_per_song,
                prefetch=a.prefetch, ipc_dtype=a.ipc_dtype, resume=a.resume, progress_every=a.progress_every)
    from kugiri.refine.infer import load_model

    ck_path = a.out / f"{pre}model.pt"
    model, ck = load_model(ck_path, device)
    if any(k != 0 for k in kinds) and 0 not in kinds:  # a pure end model
        tuned = tune_end(model, val, device, decode=cfg.decode)
    else:
        end_model = None
        if a.end_model:
            end_model, _ = load_model(a.out / a.end_model, device)
            ck["end_model"] = a.end_model
        tuned = tune_inference(model, val, device, end_model=end_model)
    ck["infer"] = {k: v for k, v in tuned.items() if k != "table"}
    _atomic_save_torch(ck, ck_path)
    _atomic_write_text(json.dumps(tuned, indent=1), a.out / f"{pre}infer_config.json")
    print(f"inference settings chosen on val: {ck['infer']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
