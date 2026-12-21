"""Joint text + audio boundary model.

Two streams that keep looking at each other: 25.6 s of audio at 10 ms (log-mel, Stage A letter probabilities,
hidden states of the Stage A speech model) and the syllables of the lyrics with the time Stage A gave them.
The output is, for every syllable, a distribution over the frames of the chunk for its start and for its end.
Nothing forces an order between lines, so two singers can overlap and a misplaced line can move by seconds.

``logit(u, t) = <text_u, audio_t> + prior(u, t)``: the prior is a peak around the Stage A time (width and
trust predicted per syllable) on top of a flat floor.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from kugiri.joint.data import CHUNK, N_SCAL


def rope(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """Rotary encoding. x [B,H,N,D], pos [B,N] or [1,N] (any real number)."""
    d = x.shape[-1] // 2
    inv = base ** (-torch.arange(d, device=x.device, dtype=torch.float32) / d)
    a = pos.float()[:, None, :, None] * inv
    c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class Attn(nn.Module):
    def __init__(self, d: int, heads: int, base: float):
        super().__init__()
        self.h, self.base = heads, base
        self.q, self.kv = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, y, px, py, mask=None, drop: float = 0.0):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(y).view(B, y.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        q, k = rope(q, px, self.base), rope(k, py, self.base)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop if self.training else 0.0)
        return self.o(z.transpose(1, 2).reshape(B, N, D))


class FF(nn.Sequential):
    def __init__(self, d: int, mult: int, drop: float):
        super().__init__(nn.Linear(d, mult * d), nn.GELU(), nn.Dropout(drop), nn.Linear(mult * d, d))


class ConvMod(nn.Module):
    """Depthwise-separable convolution along time (Conformer style)."""

    def __init__(self, d: int, k: int):
        super().__init__()
        self.a = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.n = nn.LayerNorm(d)
        self.b = nn.Linear(d, d)

    def forward(self, x):
        x = F.glu(self.a(x), dim=-1)
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return self.b(F.gelu(self.n(x)))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, kernel: int, drop: float):
        super().__init__()
        self.drop = drop
        self.na = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)])
        self.nt = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.nk = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.conv = ConvMod(d, kernel)
        self.a_self, self.a_text, self.a_ff = Attn(d, heads, 10000.0), Attn(d, heads, 10000.0), FF(d, 2, drop)
        self.t_self, self.t_audio, self.t_ff = Attn(d, heads, 1000.0), Attn(d, heads, 10000.0), FF(d, 2, drop)
        self.res = nn.Dropout(drop)

    def forward(self, a, t, pa, pt, pi, tm):
        a = a + self.res(self.conv(self.na[0](a)))
        n = self.na[1](a)
        a = a + self.res(self.a_self(n, n, pa, pa, drop=self.drop))
        a = a + self.res(self.a_text(self.na[2](a), self.nk[0](t), pa, pt, tm))
        a = a + self.res(self.a_ff(self.na[3](a)))
        n = self.nt[0](t)
        t = t + self.res(self.t_self(n, n, pi, pi, tm, self.drop))
        t = t + self.res(self.t_audio(self.nt[1](t), self.nk[1](a), pt, pa))
        t = t + self.res(self.t_ff(self.nt[2](t)))
        return a, t


class JointModel(nn.Module):
    def __init__(self, n_tok: int, n_mel: int = 256, n_em: int = 29, n_ssl: int = 0, d: int = 256, heads: int = 4,
                 layers: int = 4, kernel: int = 31, drop: float = 0.1, stem_dil: tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.cfg = dict(n_tok=n_tok, n_mel=n_mel, n_em=n_em, n_ssl=n_ssl, d=d, heads=heads, layers=layers,
                        kernel=kernel, drop=drop, stem_dil=tuple(stem_dil))
        self.mel = nn.Conv1d(n_mel, d, 5, padding=2)
        self.em = nn.Linear(n_em, 2 * d)
        self.ssl = nn.Linear(n_ssl, 2 * d) if n_ssl else None
        self.stem_n = nn.ModuleList([nn.LayerNorm(d) for _ in stem_dil])
        self.stem = nn.ModuleList([nn.Conv1d(d, d, 5, padding=2 * k, dilation=k) for k in stem_dil])
        self.tok = nn.Embedding(n_tok, d, padding_idx=0)
        self.slot = nn.Parameter(torch.randn(6, d) * 0.02)
        self.scal = nn.Sequential(nn.Linear(N_SCAL, d), nn.GELU(), nn.Linear(d, d))
        self.tconv = nn.Conv1d(d, d, 3, padding=1)
        self.blocks = nn.ModuleList([Block(d, heads, kernel, drop) for _ in range(layers)])
        self.out_a, self.out_t = nn.LayerNorm(d), nn.LayerNorm(d)
        self.key = nn.Linear(d, 2 * d)  # start keys, end keys
        self.query = nn.Linear(d, 2 * d)
        self.trust = nn.Linear(d, 4)  # per kind: log width, trust
        nn.init.zeros_(self.trust.weight)
        with torch.no_grad():
            self.trust.bias.copy_(torch.tensor([math.log(6.0), 3.0, math.log(12.0), 3.0]))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, b: dict) -> torch.Tensor:
        """-> log-probabilities [B, U, 2, T] (kind 0 start, 1 end)."""
        mel = b["mel"].float() / 64.0 - 2.0
        B, T, _ = mel.shape
        if "mel_drop" in b:
            mel = mel.masked_fill(b["mel_drop"], -1.0)
        em = torch.exp(-b["em"].float() / 20.0)
        x = self.mel(mel.transpose(1, 2)).transpose(1, 2)
        y = self.em(em).view(B, T, -1)
        x = x + (y if "em_keep" not in b else y * b["em_keep"])
        if self.ssl is not None:
            y = self.ssl((b["ssl"].float() - 128.0) / 25.0).view(B, T, -1)
            x = x + (y if "ssl_keep" not in b else y * b["ssl_keep"])
        for n, c in zip(self.stem_n, self.stem):
            x = x + F.gelu(c(n(x).transpose(1, 2)).transpose(1, 2))
        t = (self.tok(b["tok"]) + self.slot * (b["tok"] > 0)[..., None]).sum(2) + self.scal(b["scal"])
        t = t * b["mask"][..., None]
        t = t + self.tconv(t.transpose(1, 2)).transpose(1, 2)
        pa = torch.arange(T, device=x.device, dtype=torch.float32)[None]
        pt = b["pos"][..., 0]
        pi = torch.arange(t.shape[1], device=x.device, dtype=torch.float32)[None]
        tm = b["mask"][:, None, None, :]
        for blk in self.blocks:
            x, t = blk(x, t, pa, pt, pi, tm)
        x, t = self.out_a(x), self.out_t(t)
        d = x.shape[-1]
        k = self.key(x).view(B, T, 2, d).permute(0, 2, 3, 1)  # [B,2,d,T]
        q = self.query(t).view(B, -1, 2, d).transpose(1, 2)  # [B,2,U,d]
        with torch.autocast(x.device.type, enabled=False):
            s = (q.float() @ k.float()) * self.scale / math.sqrt(d)  # [B,2,U,T]
            tr = self.trust(t.float()).view(B, -1, 2, 2).transpose(1, 2)
            w = tr[..., 0:1].clamp(-1.0, 6.0)
            dt = (pa[:, None, None] - b["pos"].float().transpose(1, 2)[..., None]).abs()
            peak = F.logsigmoid(tr[..., 1:2]) - dt * torch.exp(-w) - w - math.log(2.0)
            flat = F.logsigmoid(-tr[..., 1:2]) - math.log(CHUNK)
            s = s + torch.logaddexp(peak, flat)
            pad = pa[:, None, None] >= b["alen"][:, None, None, None]
            return s.masked_fill(pad, -1e4).log_softmax(-1).transpose(1, 2)


def boundary_loss(logp: torch.Tensor, b: dict, sigma: float = 1.0, reach: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy against a Gaussian around the reference frame. Returns (start loss, end loss)."""
    ref, ok, T = b["ref"], b["ok"], logp.shape[-1]
    c = ref.round().long()
    off = torch.arange(-reach, reach + 1, device=logp.device)
    idx = (c[..., None] + off).clamp(0, T - 1)
    w = torch.exp(-0.5 * ((c[..., None] + off - ref[..., None]) / sigma) ** 2)
    w = w / w.sum(-1, keepdim=True)
    ce = -(logp.gather(-1, idx) * w).sum(-1)
    m = ok.float()
    n = m.sum((0, 1)).clamp(min=1.0)
    tot = (ce.clamp(max=20.0) * m).sum((0, 1)) / n
    return tot[0], tot[1]
