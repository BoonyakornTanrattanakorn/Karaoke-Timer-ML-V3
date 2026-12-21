"""Run an aligner over a list of kids, cache hypotheses, score against the KM reference.

    uv run python -m kugiri.eval.run --run-name nextfire_global_mix --kids-file data/manifest/pilot_kids.txt \\
        --limit 5 --audio-source mix --mode global --device cpu

Layout of ``data/runs/<run_name>/``:

    run_config.json      settings of the run (a rerun with different mode/source/model is refused)
    <kid>.json           hypothesis per song (AlignResult); presence = song done, so reruns resume
                         (failed alignments are not cached: a rerun tries them again)
    <kid>.hyp.ass        same hypothesis as KM-style karaoke Comment lines, for Aegisub
    <kid>.emission.npy   with --save-emissions: log-probs [T, V] at 20 ms (+ <kid>.emission.vocab.json)
    scores.parquet       one row per song: all metrics of kugiri.eval.metrics + run info
    summary.md           run settings + ``format_table`` of the aggregate

``--mode oracle-lines`` reads reference line times: diagnostic only (see kugiri.align.nextfire).
``--mode robust`` is Stage A v2 (kugiri.align.robust); ``--emissions-from <run dir>`` re-decodes the cached
emissions of an earlier run on CPU instead of running the model, ``--reflag`` re-applies the line flag model to
cached hypotheses of a robust run (no re-alignment).
``--shard I/N`` processes every N-th kid, so N processes can fill one run dir (they take turns on the GPU).
On one GPU prefer ``--threads 4`` in a single process: processes lose most of their time swapping GPU memory.
A shard writes ``scores.shard_I.parquet``; rerun without ``--shard`` afterwards for the full scores and summary.
Hypothesis ends are snapped to the next syllable start (yohane's ``make_ass`` convention) unless
``--no-snap``; the gap-only / line-end metrics are the meaningful offset numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.align import flags as flags_mod
from kugiri.align.common import AlignResult, load_result, save_result, to_units
from kugiri.align.write_ass import write_ass
from kugiri.config import AUDIO_DIR, DATA_DIR, KMBASE_DIR, MANIFEST_DIR, VOCALS_DIR
from kugiri.data.ass import parse_ass
from kugiri.data.kmbase import ass_path, load_kara
from kugiri.eval.metrics import aggregate, format_table, score_song, units_from_lines
from kugiri.keepawake import keep_awake
from kugiri.types import Line

RUN_KEYS = ("mode", "audio_source", "model", "snap_ends")


def read_kids(path: str | Path) -> list[str]:
    out = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            out.append(s)
    return out


def parse_shard(s: str) -> tuple[int, int]:
    """``"0/3"`` -> (0, 3)."""
    try:
        i, n = (int(x) for x in s.split("/"))
    except ValueError:
        i, n = 0, 0
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError(f"--shard wants I/N with 0 <= I < N, got {s!r}")
    return i, n


def audio_path_for(kid: str, source: str, audio_dir: Path = AUDIO_DIR, vocals_dir: Path = VOCALS_DIR) -> Path:
    return (vocals_dir if source == "vocals" else audio_dir) / f"{kid}.flac"


def load_reference(kid: str, kmbase: Path = KMBASE_DIR) -> tuple[list[Line], float]:
    """KM reference lines (ground truth) and the media duration of one kid. Raises on any problem."""
    meta = load_kara(Path(kmbase) / "karaokes" / f"{kid}.kara.json")
    p = ass_path(Path(kmbase), meta)
    if p is None or not p.exists():
        raise FileNotFoundError(f"no lyrics file for {kid}")
    lines = parse_ass(p).lines
    if not any(not s.is_gap for ln in lines for s in ln.syllables):
        raise ValueError("no karaoke syllables in the reference .ass")
    return lines, meta.duration_s


def score_one(kid: str, lines: list[Line], res: AlignResult, duration_s: float, snap: bool = True):
    """Score a hypothesis against the reference. ValueError on length mismatch."""
    ref = units_from_lines(lines)
    hyp = to_units(lines, res, snap=snap)
    return score_song(ref, hyp, duration_s=duration_s or None, song_id=kid)


def _show(lines: list[Line], res: AlignResult, n: int) -> None:
    by = {(h.line_id, h.syl_index): h for h in res.hyps}
    for ln in lines[:n]:
        row = []
        for si, s in enumerate(ln.syllables):
            h = by.get((ln.line_id, si))
            if h is not None:
                row.append(f"{s.text.strip() or '_'}[{s.start_ms / 1000:.2f}|{h.start_ms / 1000:.2f}{'!' if h.flagged else ''}]")
        print(f"   L{ln.line_id}: " + " ".join(row), flush=True)


def cached_emission_align_fn(src_run: Path):
    """``align_fn`` that decodes the ``<kid>.emission.npy`` of an earlier run (CPU, no audio, no model)."""

    def fn(audio_path, lines, emitter, *, mode, margin_ms, chunk_s, kid, audio_source, emission_out=None):
        from kugiri.align import nextfire

        t0 = time.perf_counter()
        em = np.load(src_run / f"{kid}.emission.npy")
        meta = json.loads((src_run / f"{kid}.emission.vocab.json").read_text(encoding="utf-8"))
        src = load_result(src_run / f"{kid}.json") if (src_run / f"{kid}.json").exists() else None
        dur_s = src.audio_dur_s if src and src.audio_dur_s else em.shape[0] * meta["frame_ms"] / 1000.0
        res = nextfire.align_lines(lines, em, meta["vocab"], meta["blank"], mode=mode, audio_dur_s=dur_s,
                                   margin_ms=margin_ms)
        res.kid, res.audio_source, res.model, res.device = kid, audio_source, nextfire.MODEL_ID, "cpu (cached emission)"
        res.emission_s = src.emission_s if src else 0.0
        res.chunk_s = src.chunk_s if src else 0.0
        res.elapsed_s = time.perf_counter() - t0
        res.peak_rss_mb = nextfire.peak_rss_mb()
        if emission_out is not None:
            import shutil

            out = Path(emission_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_run / f"{kid}.emission.npy", out)
            shutil.copyfile(src_run / f"{kid}.emission.vocab.json", out.with_suffix(".vocab.json"))
        return res, em

    return fn


def run(
    kids: list[str],
    run_dir: Path,
    *,
    mode: str,
    audio_source: str,
    device: str | None,
    snap: bool = True,
    margin_ms: int = 300,
    chunk_s: float = 0.0,
    save_emissions: bool = False,
    show: int = 0,
    audio_dir: Path = AUDIO_DIR,
    vocals_dir: Path = VOCALS_DIR,
    kmbase: Path = KMBASE_DIR,
    emitter: Any = None,
    align_fn: Any = None,
    emissions_from: Path | None = None,
    reflag: bool = False,
    shard: tuple[int, int] | None = None,
    threads: int = 1,
) -> dict:
    """Process ``kids`` (resumable) and return ``aggregate()`` output. ``align_fn``/``emitter`` are for tests.
    ``emissions_from``: decode the cached emissions of that run dir instead of running the model."""
    from kugiri.align import nextfire

    if shard is not None:
        kids = kids[shard[0] :: shard[1]]
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"mode": mode, "audio_source": audio_source, "model": nextfire.MODEL_ID, "snap_ends": snap}
    cfg_path = run_dir / "run_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), cfg[k]) for k in RUN_KEYS if old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"{cfg_path} was made with different settings {diff}; use another --run-name")
    cfg.update(device=device or "auto", margin_ms=margin_ms, chunk_s=chunk_s)
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    if emissions_from is not None:
        align_fn = cached_emission_align_fn(Path(emissions_from))
    align_fn = align_fn or nextfire.align_song
    if emitter is None and align_fn is nextfire.align_song:
        alone = shard is None or shard[1] == 1
        emitter = nextfire.NextFireEmitter(device, gpu_lock=None if alone else run_dir / "gpu.lock",
                                           keep_memory=alone)

    def one(kid: str):
        err = ""
        res: AlignResult | None = None
        try:
            lines, dur = load_reference(kid, kmbase)
            cache = run_dir / f"{kid}.json"
            cached = cache.exists()
            if cached:
                res = load_result(cache)
                if reflag:
                    flags_mod.apply_flags(res, flags_mod.FlagModel.load())
                    save_result(res, cache)
                    write_ass(run_dir / f"{kid}.hyp.ass", lines, res, snap)
            else:
                ap = audio_path_for(kid, audio_source, audio_dir, vocals_dir)
                if emissions_from is None and not ap.exists():
                    raise FileNotFoundError(f"missing audio {ap}")
                res, _ = align_fn(
                    ap, lines, emitter, mode=mode, margin_ms=margin_ms, chunk_s=chunk_s, kid=kid,
                    audio_source=audio_source,
                    emission_out=(run_dir / f"{kid}.emission.npy") if save_emissions else None,
                )
                if res.failed and "CUDA" in res.error:
                    # The CUDA context is gone (e.g. the PC slept): every later song would fail too.
                    raise SystemExit(f"CUDA failed on {kid}, stopping; rerun to resume.\n{res.error}")
                if not res.failed:
                    save_result(res, cache)
                write_ass(run_dir / f"{kid}.hyp.ass", lines, res, snap)
            sc = score_one(kid, lines, res, res.audio_dur_s or dur, snap)
            if show:
                _show(lines, res, show)
            msg = f"{'cached' if cached else f'{res.elapsed_s:.1f}s'}"
            if sc.completed:
                msg += f" on50 {sc.m['onset_hit_50']:.1%} on100 {sc.m['onset_hit_100']:.1%} MAE {sc.m['onset_mae']:.0f}ms"
            if res.failed:
                msg += f" FAILED({res.error})"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            sc = score_song([], [], song_id=kid)
            msg = f"SKIPPED {err}"
        return sc, err, res, msg

    scores, extra = [], {}
    pool = ThreadPoolExecutor(threads)
    try:
        for n, (kid, (sc, err, res, msg)) in enumerate(zip(kids, pool.map(one, kids)), 1):
            if res is not None and not err:
                extra[kid] = res
            scores.append((sc, err))
            print(f"[{n}/{len(kids)}] {kid} {msg}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)

    agg = aggregate([s for s, _ in scores])
    rows = []
    for row, (sc, err) in zip(agg["per_song"], scores):
        r = extra.get(sc.song_id)
        row = dict(row)
        row["kid"] = row.pop("song_id")
        row.update(
            mode=mode, audio_source=audio_source,
            error=err or (r.error if r else ""),
            failed=bool(r.failed) if r else False,
            n_fallback_lines=int(r.n_fallback_lines) if r else 0,
            elapsed_s=float(r.elapsed_s) if r else float("nan"),
            emission_s=float(r.emission_s) if r else float("nan"),
            peak_rss_mb=float(r.peak_rss_mb) if r else float("nan"),
            peak_vram_mb=float(r.peak_vram_mb) if r else float("nan"),
            chunk_s=float(r.chunk_s) if r else float("nan"),
            audio_dur_s=float(r.audio_dur_s) if r else float("nan"),
            device=r.device if r else "",
            song_conf=float(r.song_conf) if r else float("nan"),
            song_failed=bool(r.song_failed) if r else False,
        )
        rows.append(row)
    if shard is not None:
        write_scores(run_dir / f"scores.shard_{shard[0]}.parquet", rows)
        return agg
    write_scores(run_dir / "scores.parquet", rows)
    (run_dir / "summary.md").write_text(summary_md(run_dir.name, cfg, agg, rows), encoding="utf-8")
    return agg


def write_scores(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)


def summary_md(name: str, cfg: dict, agg: dict, rows: list[dict]) -> str:
    done = [r for r in rows if r["completed"]]
    el = [r["elapsed_s"] for r in done if r["elapsed_s"] == r["elapsed_s"]]
    head = [
        f"# Run `{name}`",
        "",
        f"mode `{cfg['mode']}`"
        + ("  **(uses reference line times: diagnostic, not a real result)**" if cfg["mode"] == "oracle-lines" else "")
        + f", audio `{cfg['audio_source']}`, model `{cfg['model']}`, device `{cfg.get('device')}`, "
        + f"ends {'snapped to next start' if cfg['snap_ends'] else 'raw token ends'}.",
        "",
    ]
    if el:
        head.append(f"Align time per song: mean {sum(el) / len(el):.1f} s, max {max(el):.1f} s "
                    f"(peak RSS {max(r['peak_rss_mb'] for r in done):.0f} MB, peak VRAM {max(r['peak_vram_mb'] for r in done):.0f} MB).")
        head.append("")
    fb = [r["kid"] for r in rows if r.get("failed")]
    if fb:
        head += [f"Whole-song fallback: {', '.join(fb)}", ""]
    skipped = [f"{r['kid']}: {r['error']}" for r in rows if r["error"] and not r.get("failed")]
    if skipped:
        head += ["Not scored:", *[f"- {s}" for s in skipped], ""]
    return "\n".join(head) + format_table(agg) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--kids-file", type=Path, default=MANIFEST_DIR / "pilot_kids.txt")
    ap.add_argument("--kid", action="append", default=[], help="explicit kid (repeatable); overrides --kids-file")
    ap.add_argument("--limit", type=int, default=0, help="first N kids only (0 = all)")
    ap.add_argument("--audio-source", choices=("mix", "vocals"), default="mix")
    ap.add_argument("--mode", choices=("global", "oracle-lines", "robust"), default="global")
    ap.add_argument("--device", default=None, help="cpu | cuda | cuda:0 (default: cuda if available)")
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--margin-ms", type=int, default=300, help="oracle-lines window margin")
    ap.add_argument("--chunk-s", type=float, default=0.0, help="emission window in s (0 = whole song, like yohane)")
    ap.add_argument("--no-snap", action="store_true", help="score raw token ends instead of snapped ends")
    ap.add_argument("--save-emissions", action="store_true")
    ap.add_argument("--emissions-from", type=Path, default=None, help="decode the cached emissions of this run dir (CPU)")
    ap.add_argument("--reflag", action="store_true", help="re-apply the line flag model to cached results (robust)")
    ap.add_argument("--show", type=int, default=0, help="print N lines per song: syllable[ref|hyp start s]")
    ap.add_argument("--shard", type=parse_shard, default=None, metavar="I/N", help="every N-th kid from the I-th (0-based)")
    ap.add_argument("--threads", type=int, default=1,
                    help="songs in progress at once; reading and decoding overlap, the GPU still does one at a time")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # a redirected Windows console is cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    keep_awake()

    kids = a.kid or read_kids(a.kids_file)
    if a.limit:
        kids = kids[: a.limit]
    agg = run(
        kids, a.runs_dir / a.run_name, mode=a.mode, audio_source=a.audio_source, device=a.device,
        snap=not a.no_snap, margin_ms=a.margin_ms, chunk_s=a.chunk_s, save_emissions=a.save_emissions,
        show=a.show, emissions_from=a.emissions_from, reflag=a.reflag, shard=a.shard, threads=a.threads,
    )
    print(format_table(agg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
