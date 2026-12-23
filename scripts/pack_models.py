"""Make the small model files the app can read (format: ``kugiri.packed``).

    uv run python scripts/pack_models.py aligner --out OUT_DIR     # 1,262 MB -> 329 MB
    uv run python scripts/pack_models.py aligner --out OUT_DIR --bits 4 --songs songs.txt     # -> 197 MB
    uv run python scripts/pack_models.py vocals --src MelBandRoformer.ckpt --out OUT.safetensors     # 913 -> 141 MB
    uv run python scripts/pack_models.py refiner --src model.pt --out OUT.pt     # 21 -> 10 MB

The listening model in 8 bits gives the same times as the original. 4 bits is a little riskier on difficult songs, and
plain rounding is not good enough there: the rounding error of each column is pushed onto the columns that are not
rounded yet, weighted by how the inputs of that matrix go together in real songs (GPTQ,
https://arxiv.org/abs/2210.17323). That needs an NVIDIA graphics card, about 10 GB of memory and ``--songs``: ids of
about 24 *training* songs, one per line; their first minute is used. The separator keeps 8 bits in its transformer
(4 bits there is audible in the result) and has 4 bits in its mask layers, which are three quarters of the file.
``docs/findings.md``, "Smaller model files".
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

from kugiri.packed import best_scale, save_packed

GROUP = 32  # neighbouring weights that share a scale, in 4 bits


def factor(h: Tensor, damp: float = 0.01) -> Tensor:
    """Upper Cholesky factor of the inverse of the (damped) input correlation."""
    h = h.clone()
    d = torch.arange(len(h), device=h.device)
    h[d, d] += damp * h[d, d].mean() + 1e-6
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)


@torch.no_grad()
def gptq(w: Tensor, u: Tensor, bits: int = 4, group: int = GROUP, block: int = 128) -> tuple[Tensor, Tensor]:
    """``w`` [layers, rows, columns], ``u`` [layers, columns, columns] from :func:`factor` -> (rounded weights, scales
    [layers, rows, columns / group]). All layers at once: the loop over columns is what takes the time."""
    w = w.float().clone()
    n_l, n, m = w.shape
    if block % group or m % block:
        raise ValueError(f"{m} columns do not split into blocks of {block} and groups of {group}")
    top = 2 ** (bits - 1) - 1
    out, scales = torch.zeros_like(w), []
    for a in range(0, m, block):
        b = a + block
        part, err, ub = w[:, :, a:b].clone(), torch.zeros(n_l, n, block, device=w.device), u[:, a:b, a:b]
        for i in range(block):
            if i % group == 0:
                s = best_scale(part[:, :, i:i + group].reshape(-1, group), bits).clamp(min=1e-6).half().float().view(n_l, n)
                scales.append(s)
            x = part[:, :, i]
            z = (x / s).round().clamp(-top - 1, top) * s
            out[:, :, a + i] = z
            e = (x - z) / ub[:, i, i][:, None]
            part[:, :, i:] -= e[:, :, None] * ub[:, i, i:][:, None]
            err[:, :, i] = e
        if b < m:
            w[:, :, b:] -= err @ u[:, a:b, b:]
    return out, torch.stack(scales, -1)


def correlations(model: nn.Module, mats: dict[str, nn.Linear], waves: list[Tensor]) -> dict[str, Tensor]:
    """Sum of x x^T over the inputs of every matrix (the three attention inputs of a layer are the same)."""
    out: dict[str, Tensor] = {}

    def hook(name: str):
        def add(_m, args) -> None:
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            out[name] = torch.addmm(out[name], x.T, x) if name in out else x.T @ x
        return add

    hs = [m.register_forward_pre_hook(hook(n)) for n, m in mats.items() if not n.endswith(("k_proj", "v_proj"))]
    with torch.inference_mode():
        for w in waves:
            model(w)
    for h in hs:
        h.remove()
    return {n: h.cpu() for n, h in out.items()}


def pack_aligner(out: Path, bits: int, songs: Path | None) -> None:
    from huggingface_hub import snapshot_download
    from transformers import Wav2Vec2ForCTC

    from kugiri.align.nextfire import MODEL_ID

    state = {k: v.detach().cpu() for k, v in Wav2Vec2ForCTC.from_pretrained(MODEL_ID).state_dict().items()}
    big = {n for n, w in state.items() if w.ndim == 2 and "encoder.layers" in n}
    scales = calibrate(state, songs) if bits == 4 and songs else None
    out.mkdir(parents=True, exist_ok=True)
    save_packed(out / "model.safetensors", state, lambda n, w: (bits, GROUP if bits == 4 else 0) if n in big else None,
                {"from": MODEL_ID}, scales)
    for f in Path(snapshot_download(MODEL_ID, local_files_only=True)).iterdir():
        if f.suffix == ".json":
            shutil.copyfile(f, out / f.name)


def calibrate(state: dict[str, Tensor], songs: Path, seconds: int = 60) -> dict[str, Tensor]:
    """Rounds the big matrices in ``state`` to 4 bits, in place -> their scales."""
    from transformers import Wav2Vec2ForCTC

    from kugiri.align.nextfire import MODEL_ID, load_audio_16k
    from kugiri.config import AUDIO_DIR

    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, dtype=torch.float16, attn_implementation="sdpa").eval().cuda()
    mats = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and "encoder.layers" in n}
    waves = []
    for kid in songs.read_text(encoding="utf-8").split():
        x = torch.from_numpy(load_audio_16k(AUDIO_DIR / f"{kid}.flac")[: 16000 * seconds]).cuda()
        waves.append(((x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7))[None].half())
    corr = correlations(model, mats, waves)
    del model, waves
    torch.cuda.empty_cache()
    kinds: dict[str, list[str]] = {}
    for n in mats:
        kinds.setdefault(n.split(".", 4)[-1], []).append(n)
    scales = {}
    for kind, names in kinds.items():
        u = torch.stack([factor(corr[n.replace("k_proj", "q_proj").replace("v_proj", "q_proj")].cuda()) for n in names])
        w, s = gptq(torch.stack([state[f"{n}.weight"].cuda() for n in names]), u)
        for i, n in enumerate(names):
            state[f"{n}.weight"], scales[f"{n}.weight"] = w[i].cpu(), s[i].cpu()
        del u, w, s
        torch.cuda.empty_cache()
        print(f"{kind}: {len(names)} matrices", flush=True)
    return scales


def pack_vocals(src: Path, out: Path) -> None:
    state = torch.load(src, map_location="cpu", weights_only=True, mmap=True)

    def plan(name: str, w: Tensor) -> tuple[int, int] | None:
        if w.ndim != 2 or w.numel() < 4096:
            return None
        return (4, GROUP) if name.startswith("mask") and w.shape[1] % GROUP == 0 else (8, 0)

    save_packed(out, state, plan, {"from": "MelBand-RoFormer by Kimberley Jensen, MIT"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("aligner", "vocals", "refiner"))
    ap.add_argument("--src", type=Path)
    ap.add_argument("--bits", type=int, choices=(4, 8), default=8, help="listening model only")
    ap.add_argument("--songs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.what == "aligner":
        if a.bits == 4 and not a.songs:
            ap.error("4 bits need --songs")
        pack_aligner(a.out, a.bits, a.songs)
    elif not a.src:
        ap.error("--src is needed")
    elif a.what == "vocals":
        pack_vocals(a.src, a.out)
    else:
        from kugiri.joint.infer import save_small

        save_small(torch.load(a.src, map_location="cpu", weights_only=True), a.out)
    f = a.out / "model.safetensors" if a.out.is_dir() else a.out
    print(f"{f}: {f.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
