"""5 ms log-mel features for Stage B, cached per song as float16 ``.npy``.

Two mel views of the mono audio resampled to 24 kHz (hop 120 samples = exactly 5 ms; frame ``j``
is centred at ``j * 5`` ms):

* n_fft 512 (21 ms window) -> sharp onsets / bursts,
* n_fft 1024 (43 ms window) -> harmonic stacks / vowel vs noise,

64 mel bands each, 30 Hz .. 11.5 kHz, so the array is ``[T, 128]``. Values are loudness-normalised
per song (``(ln power - p99.5) / 8 + 1``, clipped to ``>= -2``) so quiet and loud songs look alike.

    uv run python -m kugiri.refine.features --kids-file data/manifest/pilot_kids.txt [--source mix|vocals] [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from kugiri.config import AUDIO_DIR, DATA_DIR, MANIFEST_DIR, VOCALS_DIR
from kugiri.durable import write_durable

SR = 24000
HOP = 120
HOP_MS = 5
VIEWS = ((512, 64), (1024, 64))  # (n_fft, n_mels)
N_FEAT = sum(m for _, m in VIEWS)
FEATS_DIR = DATA_DIR / "refine" / "feats"
FEATS_DIR_2 = DATA_DIR / "refine" / "feats2"  # optional, e.g. a junction to a second disk: new files go there
TAG = "v1"  # bump when the feature definition changes


def feat_path(kid: str, source: str = "mix", feats_dir: Path = FEATS_DIR) -> Path:
    p = Path(feats_dir) / TAG / source / f"{kid}.npy"
    if Path(feats_dir) == FEATS_DIR and not p.exists() and FEATS_DIR_2.exists():
        return FEATS_DIR_2 / TAG / source / p.name
    return p


def log_mel(wav: np.ndarray, sr: int = SR) -> np.ndarray:
    """mono float32 ``wav`` at ``sr`` (= SR) -> ``[T, N_FEAT]`` float32, T = len // HOP + 1."""
    import torch
    import torchaudio

    x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    outs = []
    for n_fft, n_mels in VIEWS:
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, win_length=n_fft, hop_length=HOP, f_min=30.0, f_max=11500.0,
            n_mels=n_mels, power=2.0, center=True, pad_mode="reflect", norm=None, mel_scale="htk",
        )
        outs.append(torch.log(mel(x) + 1e-8).T)  # [T, n_mels]
    f = torch.cat(outs, dim=1).numpy()
    if f.size:
        f = (f - np.percentile(f, 99.5)) / 8.0 + 1.0
    return np.maximum(f, -2.0).astype(np.float32)


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    import torch
    from torchaudio.functional import resample

    from kugiri.audio_io import read_audio

    data, in_sr = read_audio(path)
    mono = torch.from_numpy(data.mean(axis=1))
    if in_sr != sr:
        mono = resample(mono, in_sr, sr)
    return mono.numpy().astype(np.float32)


def build_features(audio_path: str | Path, out: str | Path, *, force: bool = False) -> Path:
    out = Path(out)
    if out.exists() and not force:
        return out
    feats = log_mel(load_audio(audio_path)).astype(np.float16)
    write_durable(out, lambda f: np.save(f, feats))
    return out


def source_audio(kid: str, source: str, audio_dir: Path = AUDIO_DIR, vocals_dir: Path = VOCALS_DIR) -> Path:
    return (vocals_dir if source == "vocals" else audio_dir) / f"{kid}.flac"


def ensure_features(kid: str, source: str = "mix", *, feats_dir: Path = FEATS_DIR, audio_dir: Path = AUDIO_DIR,
                    vocals_dir: Path = VOCALS_DIR) -> Path | None:
    """Path of the cached features, built on demand; None if the audio does not exist."""
    p = feat_path(kid, source, feats_dir)
    if p.exists():
        return p
    a = source_audio(kid, source, audio_dir, vocals_dir)
    if not a.exists():
        return None
    return build_features(a, p)


def _build_one(job: tuple[str, str, bool]) -> str:
    """Worker: build one song, return a one-word-first status for the progress line."""
    kid, source, force = job
    src, out = source_audio(kid, source), feat_path(kid, source)
    if out.exists() and not force:
        return "cached"
    if not src.exists():
        return f"SKIPPED no {source} audio"
    try:
        build_features(src, out, force=force)
    except Exception as e:  # one broken file must not stop thousands of others
        return f"SKIPPED {type(e).__name__}: {e}"
    return "built"


def _init_worker() -> None:
    import torch

    from kugiri.refine.infer import _lower_priority

    torch.set_num_threads(1)
    _lower_priority()


def main(argv: list[str] | None = None) -> int:
    from kugiri.eval.run import read_kids
    from kugiri.keepawake import keep_awake

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kids-file", type=Path, default=MANIFEST_DIR / "pilot_kids.txt")
    ap.add_argument("--source", choices=("mix", "vocals"), default="mix")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="processes (each single-threaded, below-normal priority)")
    a = ap.parse_args(argv)
    keep_awake()
    kids = read_kids(a.kids_file)
    jobs = [(kid, a.source, a.force) for kid in kids]
    n_bad = 0
    with Pool(a.workers, initializer=_init_worker) if a.workers > 1 else nullcontext() as pool:
        for i, (kid, msg) in enumerate(zip(kids, pool.imap(_build_one, jobs) if pool else map(_build_one, jobs)), 1):
            n_bad += msg.startswith("SKIPPED")
            print(f"[{i}/{len(kids)}] {kid} {msg}", flush=True)
    print(f"{len(kids) - n_bad}/{len(kids)} songs have {a.source} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
