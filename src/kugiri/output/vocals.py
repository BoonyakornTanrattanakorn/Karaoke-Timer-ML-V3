"""Take the singing out of a song: MelBand-RoFormer in plain torch, for the second try on songs the model doubts
(:mod:`kugiri.output.second_try`).

Only what one published model needs (``MelBandRoformer.ckpt`` of Kimberley Jensen, MIT; one stem, stereo, 44.1 kHz), so
the app needs no separation package. The network follows the MIT code of ``lucidrains/BS-RoFormer`` as it is used in
``audio-separator``, and the output was checked against that package.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kugiri.packed import is_packed, load_packed

SAMPLE_RATE = 44100
N_FFT, HOP = 2048, 441
CHUNK = HOP * 1100  # 11 s, what the model was made for
BANDS, DIM, DEPTH, HEADS, HEAD_DIM = 60, 384, 6, 8, 64
OVERLAP = 1  # windows covering every moment; 1 is what the second try was tested with, more costs time in proportion
PEAK = 0.99  # louder songs are turned down to this first


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x.float(), dim=-1).to(x.dtype) * len(self.gamma) ** 0.5 * self.gamma


class Rotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.zeros(HEAD_DIM // 2))

    def forward(self, n: int) -> tuple[Tensor, Tensor]:
        a = torch.outer(torch.arange(n, device=self.freqs.device, dtype=torch.float32), self.freqs.float())
        a = a.repeat_interleave(2, -1)
        return a.cos(), a.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    return (x * cos + half * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rotary_embed = Rotary()
        self.norm = RMSNorm(DIM)
        self.to_qkv = nn.Linear(DIM, HEADS * HEAD_DIM * 3, bias=False)
        self.to_gates = nn.Linear(DIM, HEADS)
        self.to_out = nn.Sequential(nn.Linear(HEADS * HEAD_DIM, DIM, bias=False))

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, n, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        cos, sin = self.rotary_embed(n)
        out = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v)
        out = out * self.to_gates(x).sigmoid().transpose(1, 2)[..., None]
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()  # the empty places are the dropouts of the original: they keep the names of the weights
        self.net = nn.Sequential(RMSNorm(DIM), nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Identity(), nn.Linear(DIM * 4, DIM))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    """Attention along one axis (time or bands)."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(), FeedForward()])])
        self.norm = RMSNorm(DIM)

    def forward(self, x: Tensor) -> Tensor:
        for attn, ff in self.layers:  # type: ignore[misc]
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.sizes = sizes
        self.to_features = nn.ModuleList(nn.Sequential(RMSNorm(n), nn.Linear(n, DIM)) for n in sizes)

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([f(p) for f, p in zip(self.to_features, x.split(self.sizes, -1))], -2)


class MaskEstimator(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        h = DIM * 4
        self.to_freqs = nn.ModuleList(
            nn.Sequential(nn.Sequential(nn.Linear(DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, n * 2)),
                          nn.GLU(-1)) for n in sizes)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([f(p) for f, p in zip(self.to_freqs, x.unbind(-2))], -1)


def mel_bands() -> Tensor:
    """[band, frequency] bool: the frequencies of each band. They overlap, like the filters of a mel scale."""
    from torchaudio.functional import melscale_fbanks

    fb = melscale_fbanks(N_FFT // 2 + 1, 0.0, SAMPLE_RATE / 2, BANDS, SAMPLE_RATE, norm="slaney", mel_scale="slaney").T
    on = fb > 0
    on[0, 0] = on[-1, -1] = True
    return on


class MelBandRoformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        on = mel_bands()
        where = on.nonzero()[:, 1]
        sizes = [int(n) * 4 for n in on.sum(1)]  # two channels, real and imaginary part
        self.layers = nn.ModuleList(nn.ModuleList([Block(), Block()]) for _ in range(DEPTH))
        self.band_split = BandSplit(sizes)
        self.mask_estimators = nn.ModuleList([MaskEstimator(sizes)])
        self.register_buffer("where", (where[:, None] * 2 + torch.arange(2)).flatten(), persistent=False)
        self.register_buffer("shared", on.sum(0).repeat_interleave(2)[:, None], persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def forward(self, wav: Tensor) -> Tensor:
        """[2, samples] -> the vocals, [2, samples rounded down to whole hops]."""
        spec = torch.stft(wav, N_FFT, HOP, window=self.window, return_complex=True)  # [2, F, T]
        spec = spec.transpose(0, 1).flatten(0, 1)  # [F * 2, T]: left and right side by side
        x = torch.view_as_real(spec[self.where]).transpose(0, 1).flatten(1)  # [T, all bands]
        x = self.band_split(x)  # [T, band, dim]
        for over_time, over_bands in self.layers:  # type: ignore[misc]
            x = over_time(x.transpose(0, 1)).transpose(0, 1)
            x = over_bands(x)
        m = self.mask_estimators[0](x).float()
        m = torch.view_as_complex(m.view(len(m), -1, 2).contiguous()).T  # [all bands, T]
        mask = torch.zeros_like(spec).index_add_(0, self.where, m) / self.shared
        out = (spec * mask).view(-1, 2, spec.shape[-1]).transpose(0, 1)
        return torch.istft(out, N_FFT, HOP, window=self.window)


def load_separator(path: str | Path, device: str) -> MelBandRoformer:
    state = load_packed(path) if is_packed(path) else torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = MelBandRoformer()
    model.load_state_dict(state, assign=True)
    return model.eval().to(device)


def chunk_starts(n: int, step: int) -> list[int]:
    """Windows of ``CHUNK`` samples every ``step``; the last one ends with the song."""
    out = list(range(0, max(1, n - CHUNK), step))
    return out + [n - CHUNK] if n > CHUNK else out


def separate(model: MelBandRoformer, mono: np.ndarray, progress: Callable[[float], None] | None = None,
             overlap: int = OVERLAP) -> np.ndarray:
    """Mono song at 44.1 kHz -> its vocals, same length. ``progress(f)`` after every window (it may raise to stop)."""
    device = model.window.device
    x = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    n = len(x)
    if n == 0:
        return np.zeros(0, np.float32)
    x = x * min(1.0, PEAK / max(float(x.abs().max()), 1e-9))
    x = F.pad(x, (0, max(0, N_FFT - n)))
    out, weight = torch.zeros(len(x)), torch.zeros(len(x))
    win = torch.hamming_window(CHUNK, periodic=False)
    starts = chunk_starts(len(x), CHUNK // overlap)
    cuda = device.type == "cuda"
    with torch.inference_mode():
        for i, a in enumerate(starts):
            part = x[a : a + CHUNK].to(device).expand(2, -1)
            with torch.autocast("cuda", torch.float16, enabled=cuda):
                y = model(part).float().mean(0).cpu()
            k = len(y)
            out[a : a + k] += y * win[:k]
            weight[a : a + k] += win[:k]
            if progress:
                progress((i + 1) / len(starts))
    return (out / weight.clamp_min(1e-10))[:n].numpy()
