"""Apply the joint boundary model: to one song in memory (``refine``) or to a finished Stage A run (CLI).

    uv run python -m kugiri.joint.infer --run-name full_global_v2 --out-run val_joint --kids-file val.txt \\
        --model data/refine/joint/v3/model.pt
    uv run python -m kugiri.joint.infer --model data/refine/joint/v3/model.pt --export data/refine/joint_v3/model.pt

The first form writes the run-directory layout of ``kugiri.eval.run`` so the same reports work on it, the second
one small file for ``time_song`` and the app.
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

from kugiri.config import DATA_DIR
from kugiri.joint import data as D


def is_joint_checkpoint(ck: dict) -> bool:
    return ck.get("kind") == "joint"


def save_small(ck: dict, out: Path, bits: int = 8) -> None:
    """An exported checkpoint as a small packed file (:mod:`kugiri.packed`): matrices in 8 bits, the rest in half
    precision."""
    from kugiri.packed import save_packed

    state = {f"{i}/{k}": v for i, m in enumerate(ck["members"]) for k, v in m.items()}
    state |= {f"pca/{k}": v for k, v in ck.get("pca", {}).items()}
    info = {k: ck.get(k) for k in ("kind", "cfg", "infer", "note")}
    save_packed(out, state, lambda n, w: (bits, 0) if n[0] != "p" and w.ndim > 1 and w.numel() > 4096 else None,
                {"info": json.dumps(info)})


def read_checkpoint(path: str | Path, device: str) -> dict:
    """An exported model file, small (:func:`save_small`) or ordinary."""
    import torch

    from kugiri.packed import load_packed, read_meta

    meta = read_meta(path)
    if meta is None:
        return torch.load(path, map_location=device, weights_only=True)
    ck: dict[str, Any] = {**json.loads(meta["info"]), "members": [], "pca": {}}
    for name, w in load_packed(path).items():
        part, key = name.split("/", 1)
        if part == "pca":
            ck["pca"][key] = w.to(device)
            continue
        while len(ck["members"]) <= int(part):
            ck["members"].append({})
        ck["members"][int(part)][key] = w.to(device)
    return ck


def load_model(path: str | Path, device: str):
    """-> (model or list of models, checkpoint). Several weight sets in one file are averaged when predicting."""
    from kugiri.joint.model import JointModel

    ck = read_checkpoint(path, device)
    models = []
    for st in ck.get("members") or [ck["state"]]:
        m = JointModel(**ck["cfg"]).to(device)
        m.load_state_dict(st)
        models.append(m.eval())
    return models, ck


def export(src: list[Path], out: Path, infer: dict | None = None, note: str = "", pca: Path | None = None) -> None:
    """Training checkpoints -> one file for use: half precision, no optimiser state, no local paths. ``pca``: the
    projection of the speech model's hidden states, stored along because the model is useless without it."""
    import torch

    from kugiri.joint.ssl import SSL_DIR, read_pca

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in src]
    if any(c["cfg"] != cks[0]["cfg"] for c in cks):
        raise ValueError("the checkpoints have different model settings")
    mem = [{k: v.half() if v.is_floating_point() else v for k, v in c["state"].items()} for c in cks]
    z = read_pca(pca or SSL_DIR / "pca.npz") if cks[0]["cfg"]["n_ssl"] else {}
    torch.save({"kind": "joint", "cfg": cks[0]["cfg"], "members": mem, "infer": infer or {}, "note": note,
                "pca": {k: torch.from_numpy(v) for k, v in z.items()}}, out)


def predict(models, song: D.Song, device: str, passes: int = 1,
            progress=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start, end) in ms and the probability that the start is more than 200 ms off. A second pass looks
    again with the audio centred on the new times. ``progress(f)``: share of the model runs (batches of every
    weight set in every pass) done; it changes nothing in the result."""
    from kugiri.joint.train import decode_song, p_off, predict_song

    use_ssl = models[0].ssl is not None
    runs = max(1, passes) * len(models)
    done = 0
    for _ in range(max(1, passes)):
        preds = []
        for m in models:
            sub = None if progress is None else (lambda f, k=done: progress((k + f) / runs))
            preds.append(predict_song(m, song, device, use_ssl=use_ssl, progress=sub))
            done += 1
        mix = [(p[0][0], p[0][1], np.log(np.mean([np.exp(x[2]) for x in p], axis=0) + 1e-12) if len(p) > 1 else p[0][2])
               for p in zip(*preds)]
        st, en = decode_song(song, mix)
        bad = p_off(song, mix, st)
        song = replace(song, hyp_s=st.astype(np.float32), hyp_e=en.astype(np.float32))
    return st, en, bad


# The probabilities are well calibrated (200 validation songs: 93% said, 92% true), so these are plain choices.
# Lines marked at 0.1: 14% of all, among them 77% of the lines with a start over 200 ms off (Stage A's own flags:
# 30% for 82%).
LINE_CHECK = 0.1
SYL_CHECK = 0.2


def apply_result(res, start: np.ndarray, end: np.ndarray, bad: np.ndarray):
    """New times plus review flags from the model's own certainty (they replace the Stage A flags)."""
    from kugiri.refine.infer import apply_to_result

    out = apply_to_result(res, start, end)
    worst: dict[int, float] = {}
    for h, p in zip(out.hyps, bad):
        h.flagged = bool(p > SYL_CHECK)
        worst[h.line_id] = max(worst.get(h.line_id, 0.0), float(p))
    out.line_info = [replace(li, score=worst.get(li.line_id, li.score), flagged=worst.get(li.line_id, 1.0) > LINE_CHECK)
                     for li in res.line_info]
    return out


def refine(models, ck: dict, lines, res, emission: np.ndarray, mel5: np.ndarray, hidden: np.ndarray | None, device: str,
           progress=None):
    """New ``AlignResult`` for text-only ``lines`` (their times are ignored). ``mel5``: 5 ms log-mel of the
    song, ``hidden``: ``joint.ssl`` features (needed if the model was trained with them)."""
    from kugiri.refine.classes import unit_structure

    if models[0].ssl is not None and hidden is None:
        raise ValueError("this model needs the speech model's hidden states")
    st = unit_structure(lines, gap_hint=False)
    if len(st) != len(res.hyps):
        raise ValueError(f"{len(res.hyps)} hypotheses for {len(st)} syllables")
    song = D.make_song("adhoc", lines, res, D.pack_mel(mel5), D.pack_em(emission), hidden, D.token_table(), st,
                       (res.audio_dur_s or len(mel5) * 0.005) * 1000.0)
    return apply_result(res, *predict(models, song, device, int(ck.get("infer", {}).get("passes", 1)), progress))


def refine_run(base_run: Path, out_run: Path, kids: list[str], model_path: Path, device: str = "cuda",
               passes: int | None = None, ssl_dir: Path | None = None) -> dict:
    from kugiri.align.common import load_result, save_result
    from kugiri.align.write_ass import write_ass
    from kugiri.eval.metrics import aggregate, score_song
    from kugiri.eval.run import load_reference, score_one, summary_md, write_scores
    from kugiri.joint.ssl import SSL_DIR

    models, ck = load_model(model_path, device)
    passes = int(ck.get("infer", {}).get("passes", 1)) if passes is None else passes
    base_cfg = json.loads((base_run / "run_config.json").read_text(encoding="utf-8"))
    out_run.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"mode": base_cfg.get("mode", "robust"), "audio_source": "mix", "model": f"kugiri-joint:{model_path.parent.name}",
                           "snap_ends": base_cfg.get("snap_ends", True), "device": device, "base_run": base_run.name, "passes": passes}
    (out_run / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    table, scores, rows, extra = D.token_table(), [], [], {}
    for n, kid in enumerate(kids, 1):
        t0, err, res = time.perf_counter(), "", None
        try:
            lines, dur = load_reference(kid)
            res = load_result(base_run / f"{kid}.json")
            try:
                song = D.load_song(kid, base_run, ssl_dir=(ssl_dir or SSL_DIR) if models[0].ssl is not None else None, table=table)
                res = apply_result(res, *predict(models, song, device, passes))
            except Exception as e:  # never lose a song: keep Stage A and say so
                err = f"kept Stage A: {type(e).__name__}: {e}"
            save_result(res, out_run / f"{kid}.json")
            write_ass(out_run / f"{kid}.hyp.ass", lines, res, bool(cfg["snap_ends"]))
            sc = score_one(kid, lines, res, res.audio_dur_s or dur, bool(cfg["snap_ends"]))
            msg = f"{time.perf_counter() - t0:.1f}s on100 {sc.m['onset_hit_100']:.1%} MAE {sc.m['onset_mae']:.0f}ms {err}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            sc, msg = score_song([], [], song_id=kid), f"SKIPPED {err}"
        scores.append(sc)
        extra[kid] = (res, err)
        print(f"[{n}/{len(kids)}] {kid} {msg}", flush=True)
    agg = aggregate(scores)
    for row in agg["per_song"]:
        row = dict(row)
        row["kid"] = row.pop("song_id")
        r, err = extra[row["kid"]]
        row.update(mode=cfg["mode"], audio_source="mix", error=err, failed=bool(r.failed) if r else False,
                   n_fallback_lines=0, elapsed_s=0.0, emission_s=0.0, peak_rss_mb=0.0, peak_vram_mb=0.0, chunk_s=0.0,
                   audio_dur_s=float(r.audio_dur_s) if r else float("nan"), device=device, refine_note=err)
        rows.append(row)
    write_scores(out_run / "scores.parquet", rows)
    (out_run / "summary.md").write_text(summary_md(out_run.name, cfg, agg, rows), encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    from kugiri.eval.metrics import format_table
    from kugiri.eval.run import read_kids
    from kugiri.refine.infer import _lower_priority

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name")
    ap.add_argument("--out-run")
    ap.add_argument("--kids-file", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--export", type=Path, default=None, metavar="OUT", help="only write the model as one file for use")
    ap.add_argument("--note", default="", help="text stored in the exported file")
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.export:
        a.export.parent.mkdir(parents=True, exist_ok=True)
        export([a.model], a.export, note=a.note)
        print(f"wrote {a.export}")
        return 0
    if not (a.run_name and a.out_run and a.kids_file):
        ap.error("--run-name, --out-run and --kids-file are needed (or --export)")
    _lower_priority()
    print(format_table(refine_run(a.runs_dir / a.run_name, a.runs_dir / a.out_run, read_kids(a.kids_file), a.model, a.device, a.passes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
