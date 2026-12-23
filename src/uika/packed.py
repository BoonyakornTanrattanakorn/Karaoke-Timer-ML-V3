"""Small files for the models: big weight matrices as 8 or 4 bit whole numbers, everything else in half precision.

A packed file is an ordinary ``.safetensors`` file (nothing in it can run code). A matrix ``name`` of ``bits`` bits is
stored as ``name|q8`` (int8) or ``name|q4`` (uint8, two numbers per byte) next to ``name|s``, one half-precision scale
per group of ``group`` neighbouring numbers of a row. Any other tensor keeps its name. Reading a file gives back an
ordinary state dict, so the model that uses it runs exactly as before, at the same speed and with the same memory: only
the file is smaller. How little this changes the timing: ``docs/findings.md``, "Smaller model files".
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

# The app was called Kugiri when the published model files were made. They carry that name, so it stays.
FORMAT = "kugiri-packed-1"
Plan = Callable[[str, "Tensor"], "tuple[int, int] | None"]  # (name, weight) -> (bits, group; 0 = whole row) or None


def read_meta(path: str | Path) -> dict[str, str] | None:
    """The notes stored with a packed file; None for any other file. Reads only the header."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n <= 100_000_000:
                return None
            meta = json.loads(f.read(n)).get("__metadata__") or {}
        return meta if meta.get("kugiri") == FORMAT else None
    except (OSError, ValueError, struct.error, AttributeError):
        return None


def is_packed(path: str | Path) -> bool:
    return read_meta(path) is not None


def best_scale(rows: Tensor, bits: int) -> Tensor:
    """[n, group] -> [n, 1]: the scale with the smallest squared error. With few levels it pays to clip the outliers."""
    import torch

    top = 2 ** (bits - 1) - 1
    peak = rows.abs().amax(1, keepdim=True).clamp(min=1e-7)
    best, scale = None, peak / top
    for r in [1.0] if bits >= 8 else torch.linspace(1, 0.5, 24).tolist():
        s = peak * r / top
        e = ((rows / s).round().clamp(-top - 1, top) * s - rows).square().sum(1, keepdim=True)
        if best is None:
            best, scale = e, s
        else:
            scale = torch.where(e < best, s, scale)
            best = torch.minimum(e, best)
    return scale


def quantize(w: Tensor, bits: int, group: int = 0, scale: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Matrix [rows, columns] -> (int8 numbers of the same shape, half-precision scales [rows, columns / group]). The
    weights of a convolution count as a matrix with one row per output channel.
    ``scale``: use these scales, for weights that already lie on such a grid."""
    if w.ndim < 2 or bits not in (4, 8):
        raise ValueError("only matrices, in 4 or 8 bits")
    cols = w[0].numel()
    g = group or cols
    if cols % g:
        raise ValueError(f"{cols} columns do not split into groups of {g}")
    rows = w.float().reshape(-1, g)
    s = (best_scale(rows, bits).clamp(min=1e-6) if scale is None else scale.reshape(-1, 1)).half()
    if not bool((s.float() > 0).all()) or not bool(s.isfinite().all()):
        raise ValueError("a scale does not fit half precision")
    top = 2 ** (bits - 1) - 1
    q = (rows / s.float()).round().clamp(-top - 1, top)
    return q.char().reshape(w.shape), s.reshape(w.shape[0], -1)


def dequantize(q: Tensor, scale: Tensor) -> Tensor:
    return (q.reshape(*scale.shape, -1).float() * scale.float()[..., None]).reshape(q.shape)


def save_packed(path: str | Path, state: dict[str, Tensor], plan: Plan, meta: dict[str, str] | None = None,
                scales: dict[str, Tensor] | None = None) -> None:
    """``plan(name, weight)`` says how each tensor is stored; None: half precision (whole numbers stay as they are)."""
    from safetensors.torch import save_file

    out: dict[str, Tensor] = {}
    for name, w in state.items():
        w = w.detach().cpu()
        how = plan(name, w)
        if how is None:
            out[name] = (w.half() if w.is_floating_point() else w).contiguous().clone()
            continue
        bits, group = how
        q, s = quantize(w, bits, group, (scales or {}).get(name))
        if bits == 4:
            if q.ndim != 2 or q.shape[1] % 2:
                raise ValueError(f"{name}: 4 bits need a matrix with an even number of columns")
            u = (q + 8).byte()
            out[f"{name}|q4"] = (u[:, ::2] | (u[:, 1::2] << 4)).contiguous()
        else:
            out[f"{name}|q8"] = q.contiguous()
        out[f"{name}|s"] = s.contiguous()
    save_file(out, str(path), metadata={**(meta or {}), "kugiri": FORMAT})


def load_packed(path: str | Path, dtype: "object | None" = None) -> dict[str, Tensor]:
    """The state dict of a packed file, every float tensor in ``dtype`` (default: full precision)."""
    import torch
    from safetensors import safe_open

    if not is_packed(path):
        raise ValueError(f"{path} is not a packed model file")
    dtype = dtype or torch.float32
    out: dict[str, Tensor] = {}
    with safe_open(str(path), "pt") as f:
        for key in f.keys():
            name, _, kind = key.partition("|")
            if kind == "s":
                continue
            t = f.get_tensor(key)
            if kind == "q4":
                t = torch.stack((t & 15, t >> 4), -1).flatten(1).char() - 8
            if kind:
                t = dequantize(t, f.get_tensor(f"{name}|s"))
            out[name] = t.to(dtype) if t.is_floating_point() else t
    return out
