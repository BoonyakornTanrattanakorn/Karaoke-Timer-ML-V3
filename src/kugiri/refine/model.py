"""Stage B network: window features + boundary conditioning -> distribution over 5 ms offsets.

A dilated residual 1D CNN over the window, one small self-attention layer, and a 1x1 conv head
giving one logit per 5 ms bin. The conditioning vector (boundary kind, token classes, Stage A
scalars) is embedded and added to the stem output and to every residual block.

The window need not be symmetric: ``n_left`` bins lie before the centre (the Stage A estimate), the other
``win_bins - 1 - n_left`` after it. Default (None) = symmetric, which is what every v0 checkpoint is.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from kugiri.refine.classes import N_CLASSES, N_FIELDS
from kugiri.refine.dataset import HOP_MS, N_SCALARS


class ResBlock(nn.Module):
    def __init__(self, d: int, dilation: int, cond_dim: int, dropout: float):
        super().__init__()
        self.n1 = nn.GroupNorm(8, d)
        self.c1 = nn.Conv1d(d, d, 5, padding=2 * dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(8, d)
        self.c2 = nn.Conv1d(d, d, 1)
        self.cond = nn.Linear(cond_dim, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.c1(torch.nn.functional.gelu(self.n1(x)))
        h = h + self.cond(cond)[:, :, None]
        h = self.c2(self.drop(torch.nn.functional.gelu(self.n2(h))))
        return x + h


class Refiner(nn.Module):
    def __init__(self, c_sig: int, win_bins: int, *, d: int = 128, dilations: Sequence[int] = (1, 2, 4, 8, 16, 1),
                 heads: int = 4, attn_layers: int = 1, dropout: float = 0.1, n_kinds: int = 3,
                 n_left: int | None = None):
        super().__init__()
        self.win_bins = win_bins
        self.n_left = (win_bins - 1) // 2 if n_left is None else int(n_left)
        self.cfg = dict(c_sig=c_sig, win_bins=win_bins, d=d, dilations=list(dilations), heads=heads,
                        attn_layers=attn_layers, dropout=dropout, n_kinds=n_kinds, n_left=self.n_left)
        emb = 12
        self.kind_emb = nn.Embedding(n_kinds, 16)
        self.cls_emb = nn.ModuleList([nn.Embedding(N_CLASSES if i < N_FIELDS - 1 else 8, emb) for i in range(N_FIELDS)])
        cond_dim = 16 + emb * N_FIELDS + N_SCALARS
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, d), nn.GELU(), nn.Linear(d, d))
        self.in_norm = nn.GroupNorm(1, c_sig)
        self.stem = nn.Conv1d(c_sig, d, 5, padding=2)
        self.blocks = nn.ModuleList([ResBlock(d, dl, d, dropout) for dl in dilations])
        self.pos = nn.Parameter(torch.zeros(1, win_bins, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.attn = nn.TransformerEncoder(layer, attn_layers, enable_nested_tensor=False) if attn_layers else None
        self.out_norm = nn.GroupNorm(8, d)
        self.head = nn.Conv1d(d, 1, 1)

    def forward(self, sig: torch.Tensor, cls: torch.Tensor, kind: torch.Tensor, scal: torch.Tensor) -> torch.Tensor:
        """sig [B,C,L], cls [B,5], kind [B], scal [B,S] -> logits [B,L]."""
        c = torch.cat([self.kind_emb(kind)] + [e(cls[:, i]) for i, e in enumerate(self.cls_emb)] + [scal], dim=1)
        c = self.cond_mlp(c)
        h = self.stem(self.in_norm(sig)) + c[:, :, None]
        for blk in self.blocks:
            h = blk(h, c)
        if self.attn is not None:
            t = h.transpose(1, 2) + self.pos[:, : h.shape[2]]
            h = self.attn(t).transpose(1, 2)
        return self.head(torch.nn.functional.gelu(self.out_norm(h)))[:, 0]


class Ensemble(nn.Module):
    """Mean of the output distributions of several ``Refiner`` members trained with different seeds.

    ``forward`` returns the log of the averaged softmax, which ``decode_offsets`` turns back into the averaged
    distribution; window geometry and kinds are the members' (they must agree).
    """

    def __init__(self, members: Sequence[Refiner]):
        super().__init__()
        self.members = nn.ModuleList(members)
        m0 = members[0]
        for m in members[1:]:
            if (m.win_bins, m.n_left) != (m0.win_bins, m0.n_left):
                raise ValueError("ensemble members must share the window geometry")
        self.win_bins, self.n_left = m0.win_bins, m0.n_left

    def forward(self, sig, cls, kind, scal):
        p = torch.stack([torch.softmax(m(sig, cls, kind, scal).float(), dim=1) for m in self.members]).mean(0)
        return torch.log(p.clamp(min=1e-12))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def decode_offsets(logits: torch.Tensor, mode: str = "median", q: float = 0.5, n_left: int | None = None
                   ) -> torch.Tensor:
    """Logits [B,L] -> offset from the window centre in bins (float, may be fractional).
    ``n_left``: index of the centre bin (default: the middle of a symmetric window).

    ``argmax`` mode; ``mean`` expected value; ``median`` (default) = quantile ``q`` of the predicted
    distribution (linear interpolation inside a bin), the MAE-optimal point estimate; q < 0.5 leans early.
    """
    B, L = logits.shape
    K = (L - 1) // 2 if n_left is None else n_left
    p = torch.softmax(logits.float(), dim=1)
    if mode == "argmax":
        return p.argmax(dim=1).float() - K
    idx = torch.arange(L, device=logits.device, dtype=torch.float32)
    if mode == "mean":
        return (p * idx).sum(dim=1) - K
    if mode != "median":
        raise ValueError(f"unknown decode mode {mode!r}")
    cdf = p.cumsum(dim=1)
    j = (cdf < q).sum(dim=1).clamp(max=L - 1)  # first bin with cdf >= q
    prev = torch.where(j > 0, cdf.gather(1, (j - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(cdf[:, 0]))
    pj = p.gather(1, j[:, None])[:, 0].clamp(min=1e-9)
    frac = ((q - prev) / pj).clamp(0.0, 1.0)  # position inside bin j, 0 = left edge
    return j.float() + frac - 0.5 - K


def offsets_to_ms(off_bins: torch.Tensor | np.ndarray) -> np.ndarray:
    a = off_bins.detach().cpu().numpy() if isinstance(off_bins, torch.Tensor) else np.asarray(off_bins)
    return a.astype(np.float64) * HOP_MS
