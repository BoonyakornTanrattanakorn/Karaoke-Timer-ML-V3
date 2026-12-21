"""Apply Stage B (or the constant-bias baseline) to a Stage A run and write a new run directory.

    uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_refined_mix \\
        --model data/refine/pilot_v0/model.pt --split test
    uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_bias_mix \\
        --method bias --bias data/refine/pilot_v0/bias.json --split test
    uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_refined_v1 \\
        --model data/refine/pilot_v1/model.pt --split test      # v1: no gap hint, see classes.py

``--run-name`` is any Stage A run of the ``kugiri.eval.run`` format made with ``--save-emissions``. Whether the
model sees the KM gap syllables is a property of the checkpoint (``train_cfg.gap_hint``); the run's
``run_config.json`` records it.

The output directory has the layout of ``kugiri.eval.run`` (``run_config.json``, ``<kid>.json``,
``<kid>.hyp.ass``, ``scores.parquet``, ``summary.md``) so the existing scorer / report works on it.
It does not hold emissions. ``method model`` needs the Stage A run to have been made with
``--save-emissions``.

Post-processing of the refined times: starts are made non-decreasing with isotonic regression
(pool-adjacent-violators, so one outlier does not drag its neighbours), ends of unscored syllables
are the next refined start (KM convention), scored ends are kept >= their start.

Two heads. A checkpoint predicts the boundary ``kinds`` it was trained for (``model.kinds``): the pilot v0
model predicts all three; v1 has an onset model (kind 0) and an end model (kinds 1 and 2, wider and
asymmetric window) stored next to it and named in the onset checkpoint (``end_model``). Boundaries no model
predicts keep the Stage A time (ends: shifted by the refinement of their own start, never after the next
start of the same line).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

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


def model_window(model) -> tuple[int, int]:
    """(bins before, bins after) the window centre of ``model``."""
    return int(model.n_left), int(model.win_bins - 1 - model.n_left)


def model_kinds(model) -> tuple[int, ...]:
    return tuple(getattr(model, "kinds", (0, 1, 2)))


def predict_boundaries(model, song: SongData, device: str, *, batch_size: int = 256, decode: str = "median",
                       q: float = 0.5, kinds: Sequence[int] | None = None) -> np.ndarray:
    """Predicted time (ms) of the boundaries of ``song`` (window centred on the current estimate); NaN for
    boundaries whose kind the model does not handle (``kinds`` defaults to ``model.kinds``)."""
    import torch

    from kugiri.refine.model import decode_offsets, offsets_to_ms

    kinds = model_kinds(model) if kinds is None else tuple(kinds)
    n = len(song)
    out = np.full(n, np.nan)
    idx = np.flatnonzero(np.isin(song.b_kind, kinds))
    win = model_window(model)
    model.eval()
    with torch.inference_mode():
        for a in range(0, len(idx), batch_size):
            sel = idx[a:a + batch_size]
            b = make_batch([(song, int(j)) for j in sel], win)
            logits = model(torch.from_numpy(b.sig).to(device), torch.from_numpy(b.cls).to(device),
                           torch.from_numpy(b.kind).to(device), torch.from_numpy(b.scal).to(device))
            out[sel] = b.center + offsets_to_ms(decode_offsets(logits, decode, q, model.n_left))
    return out


def boundaries_to_times(song: SongData, pred: np.ndarray, *, monotone: bool = True,
                        line_clip_ms: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-boundary predictions (NaN = not predicted) -> (start, end) per unit; see the module docstring.

    ``line_clip_ms``: if not None, a line end may lie at most this long after the (refined) start of the
    next line's first unit (0 = snap the end to that start when it would run past it).
    """
    st = song.st
    n = len(st)
    start = song.hyp_start.copy()
    end = song.hyp_end.copy()
    on = song.b_kind == 0
    got = ~np.isnan(pred)
    start[song.b_unit[on & got]] = pred[on & got]
    if monotone and n:
        start = isotonic_increasing(start)
    sc = (~on) & got
    end[song.b_unit[sc]] = pred[sc]
    predicted_end = np.zeros(n, dtype=bool)
    predicted_end[song.b_unit[sc]] = True
    same_next = np.zeros(n, dtype=bool)
    if n > 1:
        same_next[:-1] = st.line_pos[1:] == st.line_pos[:-1]
    for k in range(n):
        nxt = k + 1
        if st.end_kind[k] == 0:  # hint mode: unscored end follows the next unit of the same line
            end[k] = start[nxt] if same_next[k] else end[k] + (start[k] - song.hyp_start[k])
        elif not predicted_end[k]:  # no head for this end: Stage A end, moved with its start
            end[k] = end[k] + (start[k] - song.hyp_start[k])
            if not st.gap_hint and same_next[k]:
                end[k] = min(end[k], start[nxt])
        elif not st.gap_hint and same_next[k]:  # an inner end cannot lie after the next sung syllable starts
            end[k] = min(end[k], start[nxt])
        if line_clip_ms is not None and st.end_kind[k] == 2 and nxt < n:
            end[k] = min(end[k], start[nxt] + line_clip_ms)
    end = np.maximum(end, start)
    return start, end


def apply_to_result(res: AlignResult, start: np.ndarray, end: np.ndarray) -> AlignResult:
    out = replace(res, hyps=[])
    for h, s, e in zip(res.hyps, start, end):
        out.hyps.append(SylHyp(h.line_id, h.syl_index, h.text, int(round(s)), int(round(e)), h.flagged, h.conf, h.reason))
    return out


def refine_song(model, song: SongData, device: str, *, iters: int = 1, decode: str = "median", q: float = 0.5,
                monotone: bool = True, batch_size: int = 256, end_model=None, end_decode: str | None = None,
                end_q: float | None = None, line_clip_ms: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Refine one song. ``model`` handles its own kinds (all of them for v0); ``end_model`` (optional) the
    end kinds it was trained for, always from the Stage A times (it is not iterated: its window is wide and
    centred on the Stage A end, which is what it was trained on)."""
    cur = song
    end_pred = None
    if end_model is not None:
        end_pred = predict_boundaries(end_model, song, device, batch_size=batch_size, decode=end_decode or decode,
                                      q=q if end_q is None else end_q)
    for _ in range(max(1, iters)):
        pred = predict_boundaries(model, cur, device, batch_size=batch_size, decode=decode, q=q)
        if end_pred is not None:
            m = np.isin(song.b_kind, model_kinds(end_model))
            pred = np.where(m, end_pred, pred)  # the end model owns its kinds (same boundary table, v0 loop)
        start, end = boundaries_to_times(cur, pred, monotone=monotone, line_clip_ms=line_clip_ms)
        cur = cur.with_times(start, end)
    return cur.hyp_start, cur.hyp_end


# --------------------------------------------------------------------------------------
# Constant bias baseline
# --------------------------------------------------------------------------------------


def fit_bias(songs: list[SongData]) -> dict[str, float]:
    """Median (reference - Stage A) per boundary kind over songs with a reference."""
    out = {}
    for kd, name in enumerate(KIND_NAMES):
        e = np.concatenate([(s.targets() - s.centers())[(s.b_kind == kd) & s.b_ok] for s in songs if s.has_ref]
                           or [np.zeros(0)])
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

    from kugiri.refine.model import Ensemble

    ck = torch.load(path, map_location=device, weights_only=True)  # never run code from a model file
    states = ck.get("members") or [ck["state"]]  # a seed ensemble keeps one state dict per member
    members = []
    for st in states:
        m = Refiner(**ck["model_cfg"]).to(device)
        m.load_state_dict(st)
        members.append(m.eval())
    m = members[0] if len(members) == 1 else Ensemble(members).eval()
    m.kinds = tuple(ck.get("kinds", (0, 1, 2)))
    return m, ck


def merge_checkpoints(paths: Sequence[Path | str], out: Path | str) -> Path:
    """Seed ensemble: one checkpoint holding the weights of several runs of the same configuration
    (``members``); the first run's metadata (kinds, config, tuned ``infer`` settings) is kept."""
    import torch

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    base = cks[0]
    for c in cks[1:]:
        if c["model_cfg"] != base["model_cfg"] or c.get("kinds") != base.get("kinds"):
            raise ValueError("checkpoints must share the model config and boundary kinds")
    merged = {k: v for k, v in base.items() if k != "state"}
    merged["members"] = [c["state"] for c in cks]
    merged["seeds"] = [c.get("train_cfg", {}).get("seed") for c in cks]
    torch.save(merged, out)
    return Path(out)


def ck_gap_hint(ck: dict) -> bool:
    """Whether the checkpoint was trained with the KM gap syllables visible (v0: yes)."""
    return bool(ck.get("train_cfg", {}).get("gap_hint", True))


def load_end_model(ck: dict, model_path: Path | str | None, device: str, override: Path | str | None = None):
    """Companion end model named in the onset checkpoint (``end_model`` = file next to it), or ``override``."""
    path = override
    if path is None and ck.get("end_model") and model_path:
        path = Path(model_path).parent / ck["end_model"]
    if not path:
        return None
    em, eck = load_model(path, device)
    if ck_gap_hint(eck) != ck_gap_hint(ck):
        raise ValueError("onset and end model were trained with different gap-hint settings")
    return em, eck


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
    end_model_path: Path | None = None,
    use_end_model: bool = True,
    line_clip_ms: float | None | str = "val",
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
        gap_hint = ck_gap_hint(ck)
        end_model = end_ck = None
        if use_end_model:
            loaded = load_end_model(ck, model_path, device, end_model_path)
            if loaded:
                end_model, end_ck = loaded
        end_decode = (end_ck or {}).get("decode") if end_ck else None
        end_q = float((end_ck or {}).get("infer", {}).get("q", q)) if end_ck else None
        if line_clip_ms == "val":
            line_clip_ms = (end_ck or {}).get("infer", {}).get("line_clip_ms") if end_ck else tuned.get("line_clip_ms")
    else:
        bias = json.loads(Path(bias_path).read_text(encoding="utf-8"))
        sources = sources or ("mix",)
        decode = decode or "median"
        iters = iters if iters is not None else 1
        monotone = monotone if monotone is not None else True
        label = "kugiri-bias"
        gap_hint, end_model, end_decode, end_q = True, None, None, None
        line_clip_ms = None
    out_run.mkdir(parents=True, exist_ok=True)
    cfg = {"mode": base_cfg.get("mode", "global"), "audio_source": base_cfg.get("audio_source", "mix"),
           "model": label, "snap_ends": base_cfg.get("snap_ends", True), "device": device or "n/a",
           "base_run": base_run.name, "method": method, "iters": iters, "decode": decode, "quantile": q,
           "monotone": monotone, "bias": bias, "gap_hint": gap_hint,
           "end_model": bool(end_model is not None), "line_clip_ms": line_clip_ms}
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
                                     audio_dir=audio_dir, vocals_dir=vocals_dir, lines_dur=(lines, dur),
                                     gap_hint=gap_hint)
                    start, end = refine_song(model, song, device, iters=iters, decode=decode, q=q, monotone=monotone,
                                             end_model=end_model, end_decode=end_decode, end_q=end_q,
                                             line_clip_ms=line_clip_ms)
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
    ap.add_argument("--end-model", type=Path, default=None, help="end model.pt (default: the one named in --model)")
    ap.add_argument("--no-end-model", action="store_true", help="ignore the companion end model")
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
                     monotone=False if a.no_monotone else None, end_model_path=a.end_model,
                     use_end_model=not a.no_end_model)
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
