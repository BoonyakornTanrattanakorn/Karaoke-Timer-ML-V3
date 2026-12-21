"""Hidden states of the Stage A speech model, compressed, as extra input for the joint boundary model.

    uv run python -m kugiri.joint.ssl --kids-file kids.txt [--threads 6]

Stage A only passes on 29 letter probabilities per 20 ms. The layers below hold much more about what is
sounding. Per song: ``[T, len(LAYERS) * DIM]`` uint8 at 20 ms, each layer reduced with a PCA fitted once
(``pca.npz`` next to the files) and scaled to unit variance; ``decode`` undoes the 8-bit packing.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from kugiri.config import AUDIO_DIR, DATA_DIR

LAYERS = (6, 12, 18, 24)  # hidden_states index: output of that many transformer layers
DIM = 128
SSL_DIR = DATA_DIR / "refine" / "ssl" / "v1"
STEP = 1.0 / 25.0  # unit-variance values are stored in steps of 0.04, clipped at +-5.1
CHUNK_S = 240.0  # longer songs are read in overlapping pieces


def encode(x):
    """float tensor (unit variance) -> uint8 tensor."""
    import torch

    return (x / STEP + 128.0).round().clamp(0, 255).to(torch.uint8)


def decode(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.float32) - 128.0) * STEP


def read_pca(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def song_features(emitter, wav16: np.ndarray, pca: dict) -> np.ndarray:
    """Features of one song with the model of a ``NextFireEmitter``. If its last call was this very audio and
    kept its layers, they are used as they are; otherwise the model runs once more."""
    ex = Extractor.__new__(Extractor)
    ex.device, ex.half = str(emitter.device), getattr(emitter, "half", False)
    ex.set_pca(pca)
    kept, emitter.kept = emitter.kept, None
    if kept is not None and kept[0] == len(wav16) <= CHUNK_S * 16000:
        return ex.compress([h.float() for h in kept[1]])
    ex.proc, ex.model = emitter._processor, emitter._model.wav2vec2
    return ex(wav16)


class Extractor:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        from kugiri.align.nextfire import MODEL_ID

        self.device = device
        self.half = device.startswith("cuda")
        self.proc = Wav2Vec2Processor.from_pretrained(MODEL_ID)
        dt = torch.float16 if self.half else torch.float32
        m = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, dtype=dt, attn_implementation="sdpa")
        self.model = m.wav2vec2.eval().to(device)
        self.pca = None

    def hidden(self, wav: np.ndarray) -> list:
        """The chosen layers as ``[T, 1024]`` float tensors on the device."""
        import torch

        x = self.proc(audio=wav, sampling_rate=16000, return_tensors="pt").input_values
        x = x.to(self.device, torch.float16 if self.half else torch.float32)
        with torch.inference_mode():
            hs = self.model(x, output_hidden_states=True).hidden_states
        return [hs[i][0].float() for i in LAYERS]

    def fit(self, wavs, path: Path) -> None:
        import torch

        n, mu, cov = 0, [0.0] * len(LAYERS), [0.0] * len(LAYERS)
        for w in wavs:
            for i, h in enumerate(self.hidden(w[: int(CHUNK_S * 16000)])):
                h = h.double()
                mu[i] = mu[i] + h.sum(0)
                cov[i] = cov[i] + h.T @ h
            n += h.shape[0]
        out = {}
        for i, layer in enumerate(LAYERS):
            m = mu[i] / n
            c = cov[i] / n - torch.outer(m, m)
            val, vec = torch.linalg.eigh(c)
            val, vec = val.flip(0)[:DIM], vec.flip(1)[:, :DIM]
            print(f"layer {layer}: {DIM} of {len(m)} dimensions keep {float(val.sum() / torch.trace(c)):.1%} of the variance", flush=True)
            out[f"mean_{layer}"] = m.float().cpu().numpy()
            out[f"proj_{layer}"] = (vec / val.clamp(min=1e-8).sqrt()).float().cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)

    def load_pca(self, path: Path) -> None:
        self.set_pca(read_pca(path))

    def set_pca(self, z: dict) -> None:
        import torch

        self.pca = [tuple(torch.as_tensor(z[f"{n}_{i}"], dtype=torch.float32, device=self.device) for n in ("mean", "proj"))
                    for i in LAYERS]

    def compress(self, hs: list) -> np.ndarray:
        import torch

        with torch.inference_mode():
            return encode(torch.cat([(h - m) @ p for h, (m, p) in zip(hs, self.pca)], dim=1)).cpu().numpy()

    def _encode(self, wav: np.ndarray) -> np.ndarray:
        return self.compress(self.hidden(wav))

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        from kugiri.align.nextfire import emit_chunked

        return emit_chunked(self._encode, wav, CHUNK_S if len(wav) > CHUNK_S * 16000 else 0.0, 8.0)


def main(argv: list[str] | None = None) -> int:
    import torch

    from kugiri.align.nextfire import load_audio_16k
    from kugiri.durable import write_durable
    from kugiri.eval.run import read_kids
    from kugiri.keepawake import keep_awake
    from kugiri.refine.infer import _lower_priority

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=SSL_DIR)
    ap.add_argument("--threads", type=int, default=6, help="audio readers")
    ap.add_argument("--pca-songs", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    keep_awake()
    _lower_priority()
    torch.set_num_threads(1)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.8)
    kids = read_kids(a.kids_file)
    ex = Extractor(a.device)
    pca = a.out / "pca.npz"
    if not pca.exists():
        pick = np.random.default_rng(0).permutation(len(kids))[: a.pca_songs]
        ex.fit((load_audio_16k(AUDIO_DIR / f"{kids[i]}.flac") for i in pick), pca)
    ex.load_pca(pca)
    todo = [k for k in kids if not (a.out / f"{k}.npy").exists()]
    print(f"[{len(kids) - len(todo)}/{len(kids)}] already there", flush=True)
    src: queue.SimpleQueue = queue.SimpleQueue()
    for k in todo:
        src.put(k)
    q: queue.Queue = queue.Queue(maxsize=2 * a.threads)

    def read() -> None:
        while True:
            try:
                k = src.get_nowait()
            except queue.Empty:
                return
            try:
                q.put((k, load_audio_16k(AUDIO_DIR / f"{k}.flac")))
            except Exception as e:
                q.put((k, e))

    for _ in range(a.threads):
        threading.Thread(target=read, daemon=True).start()
    t0 = t1 = time.perf_counter()
    done, sec, bad = len(kids) - len(todo), 0.0, 0
    for _ in todo:
        k, w = q.get()
        done += 1
        try:
            if isinstance(w, Exception):
                raise w
            f = ex(w)
            write_durable(a.out / f"{k}.npy", lambda h: np.save(h, f))
            sec += len(w) / 16000
        except Exception as e:  # one broken file must not stop the rest
            bad += 1
            print(f"[{done}/{len(kids)}] {k} SKIPPED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
        if time.perf_counter() - t1 > 5 or done == len(kids):
            t1 = time.perf_counter()
            print(f"[{done}/{len(kids)}] {sec / (t1 - t0):.0f}x real time", flush=True)
    print(f"{len(kids) - bad}/{len(kids)} songs done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
