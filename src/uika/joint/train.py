"""Train the joint text + audio boundary model.

    uv run python -m uika.joint.train --train-kids a.txt --val-kids b.txt --steps 20000 --out data/refine/joint/x

Songs are held in memory (``--songs`` limits how many; about 6 MB each) or, for the full set, streamed from
packed shards (``--shards``, see ``pack.py``).
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from uika.config import DATA_DIR
from uika.joint import data as D


def load_many(kids: list[str], run_dir: Path, ssl_dir: Path | None, threads: int = 8, log=print) -> list[D.Song]:
    table = D.token_table()

    def one(k):
        try:
            return D.load_song(k, run_dir, ssl_dir=ssl_dir, table=table)
        except Exception as e:
            return f"{k} SKIPPED {type(e).__name__}: {e}"

    out, bad, t = [], 0, time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        for i, s in enumerate(ex.map(one, kids), 1):
            if isinstance(s, str):
                bad += 1
                log(s)
            else:
                out.append(s)
            if time.perf_counter() - t > 10 or i == len(kids):
                t = time.perf_counter()
                log(f"[{i}/{len(kids)}] songs loaded")
    return out


def load_cached(kids: list[str], cache: Path, run_dir: Path, ssl_dir: Path | None, log=print) -> list[D.Song]:
    """``load_many`` that keeps its result in one file: thousands of small reads become one long one."""
    from uika.joint.pack import load_shard, save_shard

    if cache.exists():
        have = {s.kid: s for s in load_shard(cache)}
        if set(kids) <= set(have):
            return [have[k] for k in kids]
    songs = load_many(kids, run_dir, ssl_dir, log=log)
    save_shard(cache, songs)
    return songs


class Batches:
    """Random training chunks from in-memory songs, built by background threads."""

    def __init__(self, songs, batch: int, *, use_ssl: bool, pert: D.Perturb | None, seed: int = 0, threads: int = 4):
        self.songs, self.batch, self.use_ssl, self.pert = songs, batch, use_ssl, pert
        w = np.array([max(1.0, s.frames / D.CHUNK) for s in songs])
        self.p = w / w.sum()
        self.q: queue.Queue = queue.Queue(maxsize=8)
        self.stop = threading.Event()
        for i in range(threads):
            threading.Thread(target=self._work, args=(np.random.default_rng([seed, i]),), daemon=True).start()

    def _work(self, rng) -> None:
        while not self.stop.is_set():
            idx = rng.choice(len(self.songs), self.batch, p=self.p)
            b = D.collate([D.train_item(self.songs[i], rng, self.pert) for i in idx], self.use_ssl)
            augment(b, rng)
            self.q.put(b)

    def __iter__(self):
        while True:
            yield self.q.get()


def augment(b: dict, rng: np.random.Generator) -> None:
    """Hide parts of the input so no single source is relied on alone."""
    B = len(b["mel"])
    md = np.zeros((B, 1, 256), bool)
    for i in range(B):
        for _ in range(2):
            w, a = int(rng.integers(0, 10)), int(rng.integers(0, 54))
            for base in (0, 64, 128, 192):
                md[i, 0, base + a:base + a + w] = True
    b["mel_drop"] = md
    b["em_keep"] = (rng.random((B, 1, 1)) > 0.1).astype(np.float32)
    b["ssl_keep"] = (rng.random((B, 1, 1)) > 0.1).astype(np.float32)
    drop = rng.random(b["mask"].shape) < 0.1
    b["scal"][drop, 3] = 0.0  # Stage A confidence unknown
    b["tok"][rng.random(b["tok"].shape) < 0.02] = 1


def to_device(b: dict, device: str) -> dict:
    import torch

    out = {}
    for k, v in b.items():
        t = torch.from_numpy(v)
        out[k] = t.pin_memory().to(device, non_blocking=True) if device == "cuda" else t
    return out


def predict_song(model, s: D.Song, device: str, *, use_ssl: bool, batch: int = 8, progress=None,
                 chunk: int | None = None) -> list[tuple]:
    """[(f0, unit ids, log-probs [n, 2, T])] for the chunks of one song, every unit once. ``progress(f)``: the
    share of the batches done (it changes nothing in the result). ``chunk``: frames heard at once."""
    import torch

    items = D.infer_items(s, chunk=chunk)
    out = []
    for a in range(0, len(items), batch):
        part = items[a:a + batch]
        b = to_device(D.collate([it for it, _ in part], use_ssl, chunk), device)
        with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            lp = model(b)
        for i, (it, mine) in enumerate(part):
            out.append((it[1], it[2][mine], lp[i, torch.as_tensor(mine, device=lp.device)].float().cpu().numpy()))
        if progress:
            progress(min(1.0, (a + len(part)) / len(items)))
    return out


def p_off(s: D.Song, pred: list[tuple], start: np.ndarray, within_ms: float = 200.0) -> np.ndarray:
    """The model's own probability that each start is more than ``within_ms`` off."""
    out = np.ones(len(s))
    for f0, u, lp in pred:
        t = (np.arange(lp.shape[2]) + f0) * D.FRAME_MS
        out[u] = 1.0 - (np.exp(lp[:, 0]) * (np.abs(t[None] - start[u][:, None]) <= within_ms)).sum(1)
    return np.clip(out, 0.0, 1.0)


def decode_song(s: D.Song, pred: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Line by line. A line whose syllables were read off in two chunks is decoded in two halves."""
    from uika.joint.decode import decode_line, to_ms

    st, en = s.hyp_s.astype(np.float64).copy(), s.hyp_e.astype(np.float64).copy()
    for f0, u, lp in pred:
        for ln in np.unique(s.line[u]):
            m = s.line[u] == ln
            a, b = decode_line(lp[m, 0], lp[m, 1])
            st[u[m]], en[u[m]] = to_ms(a, f0), to_ms(b, f0)
    # the two halves of a split line do not know each other: an end must still not pass the next start
    i = np.flatnonzero((s.line[1:] == s.line[:-1]) & (st[1:] >= st[:-1]))
    en[i] = np.minimum(en[i], st[i + 1])
    return st, en


def score(songs, results) -> dict:
    """Error numbers over all songs; ``results[i] = (start, end)``."""
    e = np.concatenate([r[0] - s.ref_s for s, r in zip(songs, results)])
    c = np.concatenate([(r[0] - s.ref_s) - np.median(r[0] - s.ref_s) for s, r in zip(songs, results)])
    le = np.concatenate([(r[1] - s.ref_e)[s.last] for s, r in zip(songs, results)])
    ge = np.concatenate([(r[1] - s.ref_e)[s.end_ok & ~s.last] for s, r in zip(songs, results)])
    a, ca, la, ga = np.abs(e), np.abs(c), np.abs(le), np.abs(ge)
    return dict(mae=a.mean(), clip=np.minimum(a, 500).mean(), med=np.median(a), h50=(a <= 50).mean(), h100=(a <= 100).mean(),
                h200=(a <= 200).mean(), gt500=(a > 500).mean(), gt1s=(a > 1000).mean(), centred=ca.mean(),
                line_end=la.mean(), line_end_clip=np.minimum(la, 500).mean(), line_end_med=np.median(la),
                inner_end=ga.mean() if len(ga) else 0.0, inner_end_clip=np.minimum(ga, 500).mean() if len(ga) else 0.0)


def fmt(m: dict) -> str:
    return (f"onset MAE {m['mae']:.1f} clip500 {m['clip']:.1f} med {m['med']:.1f} h50 {m['h50']:.3f} h100 {m['h100']:.3f} "
            f"h200 {m['h200']:.3f} >500 {m['gt500'] * 100:.2f}% >1s {m['gt1s'] * 100:.2f}% centred {m['centred']:.1f} | line end "
            f"{m['line_end']:.1f} clip {m['line_end_clip']:.1f} med {m['line_end_med']:.1f} | inner end {m['inner_end']:.1f} "
            f"clip {m['inner_end_clip']:.1f}")


def evaluate(model, songs, device: str, use_ssl: bool, threads: int = 6) -> tuple[dict, list]:
    model.eval()
    with ThreadPoolExecutor(threads) as ex:
        fut = [ex.submit(decode_song, s, predict_song(model, s, device, use_ssl=use_ssl)) for s in songs]
        res = [f.result() for f in fut]
    model.train()
    return score(songs, res), res


def main(argv: list[str] | None = None) -> int:
    import torch

    from uika.eval.run import read_kids
    from uika.joint.model import JointModel, boundary_loss
    from uika.keepawake import keep_awake
    from uika.refine.infer import _lower_priority

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-kids", type=Path, default=None)
    ap.add_argument("--shards", type=Path, nargs="*", default=None, help="folders of packed shards (full set)")
    ap.add_argument("--val-kids", type=Path, required=True)
    ap.add_argument("--songs", type=int, default=0)
    ap.add_argument("--val-songs", type=int, default=0)
    ap.add_argument("--run-name", default="full_global_v2")
    ap.add_argument("--ssl-dir", type=Path, default=None, help="folder of uika.joint.ssl files (omit: train without)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--end-weight", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--line-p", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    keep_awake()
    _lower_priority()
    log = lambda m: print(m, flush=True)  # noqa: E731
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.device == "cuda":  # a full card makes Windows move memory to RAM, which is slow; about 5 GB are needed
        torch.cuda.set_per_process_memory_fraction(0.8)
    run_dir = DATA_DIR / "runs" / a.run_name
    use_ssl = a.ssl_dir is not None
    pert = D.Perturb(line_p=a.line_p)
    val_kids = read_kids(a.val_kids)[: a.val_songs or None]
    val = load_cached(val_kids, DATA_DIR / "refine" / "pack" / f"{a.val_kids.stem}.pkl", run_dir, a.ssl_dir, log=log)
    n_ssl = val[0].ssl.shape[1] if use_ssl else 0
    model = JointModel(len(D.token_table()), n_mel=val[0].mel.shape[1], n_em=val[0].em.shape[1], n_ssl=n_ssl, d=a.d,
                       layers=a.layers, drop=a.drop).to(a.device)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}], lr=a.lr,
                            betas=(0.9, 0.98), fused=a.device == "cuda")
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    step, hist = 0, []
    last = a.out / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location=a.device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        ema, step, hist = ck["ema"], ck["step"], ck["hist"]
        log(f"resumed at step {step}")
    # built after resuming: another seed, or a restarted run would read the same songs again
    if a.shards:
        from uika.joint.pack import ShardBatches

        batches = ShardBatches(a.shards, a.batch, use_ssl=use_ssl, pert=pert, seed=a.seed + step, exclude=set(val_kids))
        n_songs = batches.n_songs
    else:
        songs = load_many(read_kids(a.train_kids)[: a.songs or None], run_dir, a.ssl_dir, log=log)
        batches = Batches(songs, a.batch, use_ssl=use_ssl, pert=pert, seed=a.seed + step)
        n_songs = len(songs)
    log(f"{n_songs} training songs, {len(val)} validation songs, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M weights, ssl {n_ssl}")
    lr_at = lambda s: a.lr * (min(1.0, s / a.warmup) if s < a.warmup else  # noqa: E731
                              0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))
    model.train()
    acc = torch.zeros(2, device=a.device)
    t0, n0, tl = time.perf_counter(), step, time.perf_counter()
    wait, tw = 0.0, time.perf_counter()  # time spent waiting for the readers
    for b in batches:
        wait += time.perf_counter() - tw
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b = to_device(b, a.device)
        with torch.autocast(a.device, torch.bfloat16, enabled=a.device == "cuda"):
            logp = model(b)
        ls, le = boundary_loss(logp.float(), b)
        (ls + a.end_weight * le).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            k = min(a.ema, (1 + step) / (10 + step))
            sd = model.state_dict()
            torch._foreach_lerp_(list(ema.values()), [sd[n] for n in ema], 1 - k)
            acc += torch.stack([ls.detach(), le.detach()])
        if time.perf_counter() - tl > 10 or step == a.steps:
            m = (acc / max(1, step - n0)).tolist()
            dt = time.perf_counter() - t0
            held = torch.cuda.memory_reserved() / 2**30 if a.device == "cuda" else 0.0
            log(f"[{step}/{a.steps}] epoch-1 loss {m[0]:.3f} end {m[1]:.3f} {(step - n0) * a.batch / dt:.0f} chunks/s "
                f"wait {wait / dt * 100:.0f}% gpu {held:.1f} GB")
            acc.zero_()
            wait = 0.0
            t0, n0, tl = time.perf_counter(), step, time.perf_counter()
        if step % a.eval_every == 0 or step == a.steps:
            live = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            m, _ = evaluate(model, val, a.device, use_ssl)
            log(f"  val step {step}: {fmt(m)}")
            hist.append({"step": step, **{k: float(v) for k, v in m.items()}})
            torch.save({"state": ema, "cfg": model.cfg, "args": {k: str(v) for k, v in vars(a).items()}, "hist": hist}, a.out / "model.pt")
            if m["mae"] <= min(h["mae"] for h in hist):
                shutil.copyfile(a.out / "model.pt", a.out / "model_best.pt")
            model.load_state_dict(live)
            torch.save({"model": live, "opt": opt.state_dict(), "ema": ema, "step": step, "hist": hist}, last)
            (a.out / "hist.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
            t0, n0, tl = time.perf_counter(), step, time.perf_counter()
            acc.zero_()
            wait = 0.0
        if step >= a.steps:
            break
        tw = time.perf_counter()
    return 0


if __name__ == "__main__":
    sys.exit(main())
