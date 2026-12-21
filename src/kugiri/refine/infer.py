"""Apply Stage B (or the constant-bias baseline) to a Stage A run and write a new run directory.

    uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_refined_mix \\
        --model data/refine/pilot_v0/model.pt --split test
    uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_bias_mix \\
        --method bias --bias data/refine/pilot_v0/bias.json --split test

The output directory has the layout of ``kugiri.eval.run`` (``run_config.json``, ``<kid>.json``,
``<kid>.hyp.ass``, ``scores.parquet``, ``summary.md``) so the existing scorer / report works on it.
It does not hold emissions. ``method model`` needs the Stage A run to have been made with
``--save-emissions``.

Post-processing of the refined times: starts are made non-decreasing with isotonic regression
(pool-adjacent-violators, so one outlier does not drag its neighbours), ends of unscored syllables
are the next refined start (KM convention), scored ends are kept >= their start.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.align.common import AlignResult, SylHyp, save_result
from kugiri.align.write_ass import write_ass
from kugiri.config import DATA_DIR, KMBASE_DIR, MANIFEST_DIR
from kugiri.refine.dataset import HOP_MS, KIND_NAMES, SongData, all_items, load_song, make_batch

# --------------------------------------------------------------------------------------
# Model prediction
# --------------------------------------------------------------------------------------


def isotonic_increasing(y: np.ndarray) -> np.ndarray:
    """L2 isotonic (non-decreasing) regression by pool-adjacent-violators."""
    vals: list[float] = []
    wts: list[int] = []
    for v in np.asarray(y, dtype=float):
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop()
            wts.pop()
    return np.repeat(vals, wts) if vals else np.zeros(0)


def predict_boundaries(model, song: SongData, device: str, *, batch_size: int = 256, decode: str = "median",
                       q: float = 0.5) -> np.ndarray:
    """Predicted time (ms) of every boundary of ``song`` (window centred on the current estimate)."""
    import torch

    from kugiri.refine.model import decode_offsets, offsets_to_ms

    n = len(song)
    out = np.zeros(n)
    half = (model.win_bins - 1) // 2
    model.eval()
    with torch.inference_mode():
        for a in range(0, n, batch_size):
            b = make_batch([(song, j) for j in range(a, min(n, a + batch_size))], half)
            logits = model(torch.from_numpy(b.sig).to(device), torch.from_numpy(b.cls).to(device),
                           torch.from_numpy(b.kind).to(device), torch.from_numpy(b.scal).to(device))
            out[a:a + len(b.center)] = b.center + offsets_to_ms(decode_offsets(logits, decode, q))
    return out


def boundaries_to_times(song: SongData, pred: np.ndarray, *, monotone: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-boundary predictions -> (start, end) per unit; see the module docstring."""
    st = song.st
    n = len(st)
    start = song.hyp_start.copy()
    end = song.hyp_end.copy()
    on = song.b_kind == 0
    start[song.b_unit[on]] = pred[on]
    if monotone and n:
        start = isotonic_increasing(start)
    sc = ~on
    end[song.b_unit[sc]] = pred[sc]
    # ends of unscored units follow the next unit of the same line
    for k in range(n):
        if st.end_kind[k] == 0:
            nxt = k + 1
            end[k] = start[nxt] if nxt < n and st.line_pos[nxt] == st.line_pos[k] else end[k] + (start[k] - song.hyp_start[k])
    end = np.maximum(end, start)
    return start, end


def apply_to_result(res: AlignResult, start: np.ndarray, end: np.ndarray) -> AlignResult:
    out = replace(res, hyps=[])
    for h, s, e in zip(res.hyps, start, end):
        out.hyps.append(SylHyp(h.line_id, h.syl_index, h.text, int(round(s)), int(round(e)), h.flagged, h.conf, h.reason))
    return out


def refine_song(model, song: SongData, device: str, *, iters: int = 1, decode: str = "median", q: float = 0.5,
                monotone: bool = True, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    cur = song
    for _ in range(max(1, iters)):
        pred = predict_boundaries(model, cur, device, batch_size=batch_size, decode=decode, q=q)
        start, end = boundaries_to_times(cur, pred, monotone=monotone)
        cur = cur.with_times(start, end)
    return cur.hyp_start, cur.hyp_end


# --------------------------------------------------------------------------------------
# Constant bias baseline
# --------------------------------------------------------------------------------------


def fit_bias(songs: list[SongData]) -> dict[str, float]:
    """Median (reference - Stage A) per boundary kind over songs with a reference."""
    out = {}
    for kd, name in enumerate(KIND_NAMES):
        e = np.concatenate([(s.targets() - s.centers())[s.b_kind == kd] for s in songs if s.has_ref] or [np.zeros(0)])
        out[name] = float(np.median(e)) if e.size else 0.0
    return out


def apply_bias(song: SongData, bias: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    shift = np.array([bias[KIND_NAMES[k]] for k in song.b_kind])
    return boundaries_to_times(song, song.centers() + shift, monotone=False)


# --------------------------------------------------------------------------------------
# Run writer
# --------------------------------------------------------------------------------------


def load_model(path: str | Path, device: str):
    import torch

    from kugiri.refine.model import Refiner

    ck = torch.load(path, map_location=device, weights_only=False)
    m = Refiner(**ck["model_cfg"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def pick_kids(split: str | None, splits_file: Path, kids_file: Path | None, kids: list[str]) -> list[str]:
    from kugiri.eval.run import read_kids

    if kids:
        return kids
    if kids_file:
        return read_kids(kids_file)
    import pyarrow.parquet as pq

    rows = pq.read_table(splits_file).to_pylist()
    wanted = {s.strip() for s in (split or "test").split(",")}
    return [r["kid"] for r in rows if r["split"] in wanted and r.get("usable", True)]


def refine_run(
    base_run: Path,
    out_run: Path,
    kids: list[str],
    *,
    method: str,
    model_path: Path | None = None,
    bias_path: Path | None = None,
    device: str | None = None,
    iters: int | None = None,
    decode: str | None = None,
    q: float = 0.5,
    monotone: bool | None = None,
    sources: tuple[str, ...] | None = None,
    kmbase: Path = KMBASE_DIR,
    feats_dir: Path | None = None,
    audio_dir: Path | None = None,
    vocals_dir: Path | None = None,
    loaded_model: Any = None,
) -> dict:
    """Refine ``kids`` of ``base_run`` into ``out_run`` and score them. Returns ``aggregate()`` output."""
    from kugiri.eval.metrics import aggregate, score_song
    from kugiri.eval.run import load_reference, score_one, summary_md, write_scores
    from kugiri.align.common import load_result

    if method not in ("model", "bias"):
        raise ValueError("method must be 'model' or 'bias'")
    base_cfg = json.loads((base_run / "run_config.json").read_text(encoding="utf-8"))
    model = ck = None
    if method == "model":
        import torch

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, ck = loaded_model if loaded_model else load_model(model_path, device)
        sources = tuple(ck.get("sources", ("mix",))) if sources is None else sources
        tuned = ck.get("infer", {})  # chosen on the validation songs by train.tune_inference
        decode = decode or tuned.get("decode") or ck.get("decode", "median")
        iters = iters if iters is not None else int(tuned.get("iters", 1))
        monotone = monotone if monotone is not None else bool(tuned.get("monotone", True))
        label = f"kugiri-refine:{Path(model_path).parent.name}" if model_path else "kugiri-refine"
        bias = None
    else:
        bias = json.loads(Path(bias_path).read_text(encoding="utf-8"))
        sources = sources or ("mix",)
        decode = decode or "median"
        iters = iters if iters is not None else 1
        monotone = monotone if monotone is not None else True
        label = "kugiri-bias"
    out_run.mkdir(parents=True, exist_ok=True)
    cfg = {"mode": base_cfg.get("mode", "global"), "audio_source": base_cfg.get("audio_source", "mix"),
           "model": label, "snap_ends": base_cfg.get("snap_ends", True), "device": device or "n/a",
           "base_run": base_run.name, "method": method, "iters": iters, "decode": decode, "quantile": q,
           "monotone": monotone, "bias": bias}
    (out_run / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    snap = bool(cfg["snap_ends"])

    scores, extra, notes = [], {}, {}
    for n, kid in enumerate(kids, 1):
        t0 = time.perf_counter()
        err = ""
        res = None
        try:
            lines, dur = load_reference(kid, kmbase)
            base = load_result(base_run / f"{kid}.json")
            try:
                if method == "model":
                    song = load_song(kid, base_run, kmbase=kmbase, sources=sources, feats_dir=feats_dir,
                                     audio_dir=audio_dir, vocals_dir=vocals_dir, lines_dur=(lines, dur))
                    start, end = refine_song(model, song, device, iters=iters, decode=decode, q=q, monotone=monotone)
                else:
                    from kugiri.refine.dataset import build_song

                    song = build_song(kid, lines, base, dur_ms=(base.audio_dur_s or dur) * 1000)
                    start, end = apply_bias(song, bias)
                res = apply_to_result(base, start, end)
            except Exception as e:  # never lose a song: keep Stage A and say so
                notes[kid] = f"kept Stage A: {type(e).__name__}: {e}"
                res = base
            res.elapsed_s = base.elapsed_s + (time.perf_counter() - t0)
            save_result(res, out_run / f"{kid}.json")
            write_ass(out_run / f"{kid}.hyp.ass", lines, res, snap)
            sc = score_one(kid, lines, res, res.audio_dur_s or dur, snap)
            extra[kid] = res
            msg = f"{res.elapsed_s:.1f}s"
            if sc.completed:
                msg += f" on50 {sc.m['onset_hit_50']:.1%} on100 {sc.m['onset_hit_100']:.1%} MAE {sc.m['onset_mae']:.0f}ms"
            if kid in notes:
                msg += f" [{notes[kid]}]"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            sc = score_song([], [], song_id=kid)
            msg = f"SKIPPED {err}"
        scores.append((sc, err))
        print(f"[{n}/{len(kids)}] {kid} {msg}", flush=True)

    agg = aggregate([s for s, _ in scores])
    rows = []
    for row, (sc, err) in zip(agg["per_song"], scores):
        r = extra.get(sc.song_id)
        row = dict(row)
        row["kid"] = row.pop("song_id")
        row.update(mode=cfg["mode"], audio_source=cfg["audio_source"], error=err or (r.error if r else ""),
                   failed=bool(r.failed) if r else False, n_fallback_lines=int(r.n_fallback_lines) if r else 0,
                   elapsed_s=float(r.elapsed_s) if r else float("nan"), emission_s=float(r.emission_s) if r else float("nan"),
                   peak_rss_mb=float(r.peak_rss_mb) if r else float("nan"),
                   peak_vram_mb=float(r.peak_vram_mb) if r else float("nan"),
                   chunk_s=float(r.chunk_s) if r else float("nan"), audio_dur_s=float(r.audio_dur_s) if r else float("nan"),
                   device=r.device if r else "", refine_note=notes.get(row["kid"], ""))
        rows.append(row)
    write_scores(out_run / "scores.parquet", rows)
    md = summary_md(out_run.name, cfg, agg, rows)
    if notes:
        md = md.replace("\n**Songs:**", "\nStage B skipped (Stage A kept): " + "; ".join(f"{k}: {v}" for k, v in notes.items()) + "\n\n**Songs:**", 1)
    (out_run / "summary.md").write_text(md, encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    from kugiri.eval.metrics import format_table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True, help="Stage A run (data/runs/<name>)")
    ap.add_argument("--out-run", required=True)
    ap.add_argument("--method", choices=("model", "bias"), default="model")
    ap.add_argument("--model", type=Path, default=None, help="model.pt from refine.train")
    ap.add_argument("--bias", type=Path, default=None, help="bias.json from refine.train (method bias)")
    ap.add_argument("--split", default="test", help="comma list of pilot splits (default test)")
    ap.add_argument("--splits-file", type=Path, default=MANIFEST_DIR / "pilot_splits.parquet")
    ap.add_argument("--kids-file", type=Path, default=None)
    ap.add_argument("--kid", action="append", default=[])
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--iters", type=int, default=None, help="refinement passes (default: chosen on val at train time)")
    ap.add_argument("--decode", choices=("median", "mean", "argmax"), default=None)
    ap.add_argument("--quantile", type=float, default=0.5, help="median-decode quantile; <0.5 leans early")
    ap.add_argument("--no-monotone", action="store_true", help="skip the isotonic order repair (default: val-chosen)")
    a = ap.parse_args(argv)
    if a.method == "model" and not a.model:
        ap.error("--model is required for --method model")
    if a.method == "bias" and not a.bias:
        ap.error("--bias is required for --method bias")
    from kugiri.keepawake import keep_awake

    keep_awake()
    _lower_priority()
    kids = pick_kids(a.split, a.splits_file, a.kids_file, a.kid)
    agg = refine_run(a.runs_dir / a.run_name, a.runs_dir / a.out_run, kids, method=a.method, model_path=a.model,
                     bias_path=a.bias, device=a.device, iters=a.iters, decode=a.decode, q=a.quantile,
                     monotone=False if a.no_monotone else None)
    print(format_table(agg))
    return 0


def _lower_priority() -> None:
    """Below-normal process priority: the GPU / CPU are shared with other jobs."""
    try:
        import os

        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        else:
            os.nice(5)
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())
