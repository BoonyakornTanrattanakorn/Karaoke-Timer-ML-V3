"""Batch vocal separation (python-audio-separator) for the Kugiri training audio.

Reads ``AUDIO_DIR/<kid>.flac`` (mono, 44.1/48 kHz), writes mono FLAC vocals at the *input* sample
rate to ``VOCALS_DIR/<kid>.flac``. The model is loaded once; songs are processed sequentially.

  * resumable: an existing output is never recomputed (``--force`` overrides); outputs are written
    to ``<kid>.flac.part`` and renamed, so a crash never leaves a truncated file behind
  * keeps going on errors (CUDA OOM, unreadable file, ...); every song gets a row in
    ``MANIFEST_DIR/separate_state.sqlite`` (status, seconds, audio seconds, real-time factor, RMS)
  * everything is in memory (``Separator.separate_numpy``): no temp WAVs, nothing to clean up.
    The model wants stereo at its own rate (44.1 kHz): mono is duplicated to stereo, the stems are
    resampled back to the input rate (soxr, very high quality), averaged to mono and trimmed or
    padded to exactly the input length.
  * the instrumental is only written with ``--save-instrumental`` (default off, saves disk)

    uv run python -m kugiri.data.separate --kids-file data/manifest/pilot_kids.txt --limit 5
    uv run python -m kugiri.data.separate --kids-file data/manifest/pilot_kids.txt --device cpu
    uv run python -m kugiri.data.separate --status

Needs the ``sep`` extra (``uv sync --extra sep``) and ``ffmpeg`` on PATH.

Model choice (see README): default ``vocals_mel_band_roformer.ckpt`` (MelBand-RoFormer, Kimberley
Jensen), the highest-SDR plain-vocals model in audio-separator's list. The "karaoke" RoFormers
split *lead vs backing* vocals; for alignment we want every sung syllable (choruses, call-and-
response, harmonies that carry lyrics), so they are not the default (use ``--model`` to try them).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from kugiri.config import AUDIO_DIR, DATA_DIR, MANIFEST_DIR, VOCALS_DIR
from kugiri.keepawake import keep_awake

log = logging.getLogger("kugiri.separate")

DEFAULT_MODEL = "vocals_mel_band_roformer.ckpt"
MODEL_DIR = DATA_DIR / "models" / "audio-separator"  # model weights: out of the repo, on the data drive
INSTRUMENTAL_DIR = DATA_DIR / "instrumental"
STATE_PATH = MANIFEST_DIR / "separate_state.sqlite"

DONE, FAILED = "done", "failed"
PEAK_LIMIT = 0.99  # separator only attenuates when a stem would exceed this (no clipping)
MIN_AUDIO_S = 0.5


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------------------------


def read_mono(path: Path) -> tuple[np.ndarray, int, str]:
    """Return (float32 mono samples, sample rate, soundfile subtype)."""
    info = sf.info(path)
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1, dtype=np.float32), int(sr), info.subtype


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad the last axis to exactly ``n`` samples."""
    if len(x) == n:
        return x
    if len(x) > n:
        return x[:n]
    return np.pad(x, (0, n - len(x)))


def to_mono_at(stem: np.ndarray, sr_from: int, sr_to: int, n: int) -> np.ndarray:
    """(frames, channels) or (frames,) at ``sr_from`` -> mono float32, ``n`` samples at ``sr_to``."""
    x = np.asarray(stem, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1, dtype=np.float32)
    if sr_from != sr_to:
        import soxr  # installed with librosa (audio-separator dependency)

        x = soxr.resample(x, sr_from, sr_to, quality="VHQ").astype(np.float32, copy=False)
    return fit_length(x, n)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * math.log10(r) if r > 0 else float("-inf")


def pick_stems(stems: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    """Vocals and (if present) the other stem from ``separate_numpy`` output, matched by name."""
    by_name = {k.lower(): v for k, v in stems.items()}
    if "vocals" not in by_name:
        raise KeyError(f"model produced no 'vocals' stem (got {sorted(stems)})")
    vocals = by_name.pop("vocals")
    rest = next(iter(by_name.values()), None)
    return vocals, rest


def separate_mono(
    separator: Any, audio: np.ndarray, sr: int, *, want_instrumental: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Separate one mono song. Returns mono vocals (and instrumental) at ``sr``, same length."""
    n = len(audio)
    stems = separator.separate_numpy(np.ascontiguousarray(audio, dtype=np.float32), sr)
    model_sr = int(separator.sample_rate)
    vocals, rest = pick_stems(stems)
    v = to_mono_at(vocals, model_sr, sr, n)
    inst = to_mono_at(rest, model_sr, sr, n) if (want_instrumental and rest is not None) else None
    return v, inst


def write_flac_atomic(path: Path, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> int:
    """Write ``x`` to ``path`` via ``<path>.part`` + rename. Returns file size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        sf.write(tmp, np.clip(x, -1.0, 1.0), sr, subtype=subtype, format="FLAC")
        size = tmp.stat().st_size
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return size


def flac_subtype(input_subtype: str) -> str:
    return input_subtype if input_subtype in ("PCM_16", "PCM_24") else "PCM_16"


# --------------------------------------------------------------------------------------------
# SQLite state
# --------------------------------------------------------------------------------------------

_COLUMNS = {
    "kid": "TEXT PRIMARY KEY",
    "status": "TEXT NOT NULL",
    "model": "TEXT",
    "device": "TEXT",
    "seconds": "REAL",  # wall time for the song (read + separate + write)
    "audio_s": "REAL",  # input duration
    "rtf": "REAL",  # seconds / audio_s
    "sample_rate": "INTEGER",
    "mix_rms_db": "REAL",
    "vocals_rms_db": "REAL",
    "out_bytes": "INTEGER",
    "error": "TEXT",
    "updated_at": "TEXT",
}


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(path, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        cols = ", ".join(f"{k} {v}" for k, v in _COLUMNS.items())
        self._db.execute(f"CREATE TABLE IF NOT EXISTS separated ({cols})")
        have = {r[1] for r in self._db.execute("PRAGMA table_info(separated)")}
        for k, v in _COLUMNS.items():
            if k not in have:
                self._db.execute(f"ALTER TABLE separated ADD COLUMN {k} {v}")
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def record(self, kid: str, status: str, **fields: Any) -> None:
        row = {"kid": kid, "status": status, "updated_at": now_iso(), **fields}
        unknown = set(row) - set(_COLUMNS)
        if unknown:
            raise KeyError(f"unknown state columns {sorted(unknown)}")
        names = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        self._db.execute(f"INSERT OR REPLACE INTO separated ({names}) VALUES ({marks})", list(row.values()))
        self._db.commit()

    def counts(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self._db.execute("SELECT status, COUNT(*) FROM separated GROUP BY status")}

    def totals(self) -> tuple[float, float]:
        r = self._db.execute("SELECT COALESCE(SUM(seconds),0), COALESCE(SUM(audio_s),0) FROM separated WHERE status=?", (DONE,)).fetchone()
        return float(r[0]), float(r[1])


# --------------------------------------------------------------------------------------------
# Separator construction
# --------------------------------------------------------------------------------------------


def resolve_device(device: str) -> str:
    """'auto' -> 'cuda' if torch sees a GPU else 'cpu'. Explicit 'cuda' without a GPU raises."""
    import torch

    avail = torch.cuda.is_available()
    if device == "auto":
        return "cuda" if avail else "cpu"
    if device == "cuda" and not avail:
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return device


def make_separator(
    model: str, device: str, model_dir: Path, *, autocast: bool = False, log_level: int = logging.WARNING
) -> Any:
    """Create an audio-separator ``Separator`` with ``model`` loaded (downloads it on first use)."""
    if device == "cpu":
        # audio-separator picks CUDA whenever torch sees it; hide it so --device cpu really is CPU
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    if device == "cpu":
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]  # in case torch was imported already
    from audio_separator.separator import Separator

    model_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        log_level=log_level,
        model_file_dir=str(model_dir),
        output_format="FLAC",
        normalization_threshold=PEAK_LIMIT,
        use_autocast=autocast and device == "cuda",
    )
    sep.load_model(model_filename=model)
    return sep


# --------------------------------------------------------------------------------------------
# Batch driver
# --------------------------------------------------------------------------------------------


def read_kids(path: Path) -> list[str]:
    seen: dict[str, None] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            seen.setdefault(Path(ln).name.removesuffix(".flac"), None)
    return list(seen)


def clean_stale_parts(*dirs: Path) -> int:
    n = 0
    for d in dirs:
        if d.is_dir():
            for p in d.glob("*.flac.part"):
                with contextlib.suppress(OSError):
                    p.unlink()
                    n += 1
    return n


def process_one(
    separator: Any,
    kid: str,
    *,
    audio_dir: Path,
    out_dir: Path,
    inst_dir: Path | None,
) -> dict[str, Any]:
    """Separate one song and write the outputs. Returns the state fields. Raises on failure."""
    t0 = time.perf_counter()
    src = audio_dir / f"{kid}.flac"
    audio, sr, subtype = read_mono(src)
    audio_s = len(audio) / sr
    if audio_s < MIN_AUDIO_S:
        raise ValueError(f"audio too short ({audio_s:.2f}s)")
    if not np.isfinite(audio).all():
        raise ValueError("input contains non-finite samples")
    vocals, inst = separate_mono(separator, audio, sr, want_instrumental=inst_dir is not None)
    if not np.isfinite(vocals).all():
        raise ValueError("separated vocals contain non-finite samples")
    st = flac_subtype(subtype)
    size = write_flac_atomic(out_dir / f"{kid}.flac", vocals, sr, st)
    if inst_dir is not None and inst is not None:
        write_flac_atomic(inst_dir / f"{kid}.flac", inst, sr, st)
    seconds = time.perf_counter() - t0
    return {
        "seconds": seconds,
        "audio_s": audio_s,
        "rtf": seconds / audio_s,
        "sample_rate": sr,
        "mix_rms_db": rms_db(audio),
        "vocals_rms_db": rms_db(vocals),
        "out_bytes": size,
    }


def run(
    kids: list[str],
    *,
    separator: Any,
    state: State,
    model: str,
    device: str,
    audio_dir: Path = AUDIO_DIR,
    out_dir: Path = VOCALS_DIR,
    inst_dir: Path | None = None,
    force: bool = False,
    on_progress: Any = None,
) -> dict[str, int]:
    """Process ``kids`` sequentially. Returns counts: done / skipped / failed / missing."""
    stats = {"done": 0, "skipped": 0, "failed": 0, "missing": 0}
    for i, kid in enumerate(kids, 1):
        out = out_dir / f"{kid}.flac"
        if out.exists() and not force and (inst_dir is None or (inst_dir / f"{kid}.flac").exists()):
            stats["skipped"] += 1
            continue
        if not (audio_dir / f"{kid}.flac").exists():
            stats["missing"] += 1
            state.record(kid, FAILED, model=model, device=device, error="input audio missing")
            log.warning("[%d/%d] %s: input audio missing", i, len(kids), kid)
            continue
        try:
            fields = process_one(separator, kid, audio_dir=audio_dir, out_dir=out_dir, inst_dir=inst_dir)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going: one bad song must not stop the batch
            stats["failed"] += 1
            err = f"{type(e).__name__}: {e}"
            state.record(kid, FAILED, model=model, device=device, error=err[:500])
            log.error("[%d/%d] %s FAILED: %s", i, len(kids), kid, err)
            log.debug("%s", traceback.format_exc())
            _free_gpu()
            continue
        stats["done"] += 1
        state.record(kid, DONE, model=model, device=device, error=None, **fields)
        log.info(
            "[%d/%d] %s %.0fs audio in %.1fs (rtf %.3f) vocals %.1f dB vs mix %.1f dB",
            i, len(kids), kid, fields["audio_s"], fields["seconds"], fields["rtf"],
            fields["vocals_rms_db"], fields["mix_rms_db"],
        )
        if on_progress:
            on_progress(i, len(kids))
    return stats


def _free_gpu() -> None:
    with contextlib.suppress(Exception):
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kugiri.data.separate", description=__doc__.split("\n\n")[0])
    p.add_argument("--kids-file", type=Path, help="text file, one kid per line (default: every FLAC in the audio dir)")
    p.add_argument("--kids", nargs="+", help="explicit kids (instead of --kids-file)")
    p.add_argument("--limit", type=int, help="process at most N songs (after skipping finished ones)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--model", default=DEFAULT_MODEL, help="audio-separator model filename (default: %(default)s)")
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="where model weights are cached (default: %(default)s)")
    p.add_argument("--autocast", action="store_true", help="fp16 autocast on CUDA (faster, less VRAM; unvalidated)")
    p.add_argument("--save-instrumental", action="store_true", help=f"also write {INSTRUMENTAL_DIR}/<kid>.flac")
    p.add_argument("--force", action="store_true", help="recompute even if the output exists")
    p.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    p.add_argument("--out-dir", type=Path, default=VOCALS_DIR)
    p.add_argument("--instrumental-dir", type=Path, default=INSTRUMENTAL_DIR)
    p.add_argument("--state", type=Path, default=STATE_PATH)
    p.add_argument("--status", action="store_true", help="print state summary and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def print_status(state: State) -> None:
    counts = state.counts()
    sec, aud = state.totals()
    print(f"state: {state.path}")
    for k in sorted(counts):
        print(f"  {k:8s} {counts[k]}")
    if aud:
        print(f"  done: {aud / 60:.1f} min of audio in {sec / 60:.1f} min (mean rtf {sec / aud:.3f})")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    state = State(args.state)
    try:
        if args.status:
            print_status(state)
            return 0

        if args.kids:
            kids = list(dict.fromkeys(args.kids))
        elif args.kids_file:
            kids = read_kids(args.kids_file)
        else:
            kids = sorted(p.stem for p in args.audio_dir.glob("*.flac"))
        inst_dir = args.instrumental_dir if args.save_instrumental else None
        clean_stale_parts(args.out_dir, *( [inst_dir] if inst_dir else [] ))

        todo = [
            k for k in kids
            if args.force or not (args.out_dir / f"{k}.flac").exists()
            or (inst_dir is not None and not (inst_dir / f"{k}.flac").exists())
        ]
        log.info("%d kids listed, %d to do (%d already separated)", len(kids), len(todo), len(kids) - len(todo))
        if args.limit is not None:
            todo = todo[: args.limit]
        if not todo:
            return 0

        keep_awake()
        device = resolve_device(args.device)
        log.info("loading %s on %s (cache: %s)", args.model, device, args.model_dir)
        t = time.perf_counter()
        separator = make_separator(args.model, device, args.model_dir, autocast=args.autocast)
        log.info("model loaded in %.1fs", time.perf_counter() - t)

        try:
            stats = run(
                todo, separator=separator, state=state, model=args.model, device=device,
                audio_dir=args.audio_dir, out_dir=args.out_dir, inst_dir=inst_dir, force=args.force,
            )
        except KeyboardInterrupt:
            log.warning("interrupted; finished outputs are kept, re-run to resume")
            return 130
        log.info("finished: %s", stats)
        print_status(state)
        return 1 if stats["failed"] or stats["missing"] else 0
    finally:
        state.close()


if __name__ == "__main__":
    sys.exit(main())
