"""Thin adapter between the end-to-end command and the Stage A / Stage B code.

Only PUBLIC entry points are used, imported lazily, so a change inside ``align/`` or ``refine/`` shows up
as one clear error here instead of breaking the import of the writer:

* ``kugiri.align.nextfire``: ``NextFireEmitter``, ``align_song(audio, lines, emitter, mode="robust", ...)``
* ``kugiri.align.common``: ``AlignResult``, ``snap_ends``
* ``kugiri.refine.features``: ``load_audio``, ``log_mel``, ``SR`` (5 ms log-mel of the decoded audio)
* ``kugiri.refine.dataset``: ``build_song(..., has_ref=False)``
* ``kugiri.refine.infer``: ``load_model``, ``ck_gap_hint``, ``refine_song``, ``apply_to_result``
* ``kugiri.joint``: the same step done by the joint text + audio model, chosen by the ``kind`` of the model file

What is NOT available without touching ``refine/``: a single function "lines + Stage A result + emission +
audio -> refined times". ``refine.infer.refine_run`` only works on dataset songs (reference ``.ass``,
a run directory with saved emissions, cached features), so :func:`refine_hypotheses` rebuilds those three
inputs in memory and takes the inference settings (decode / iters / monotone) from the checkpoint the same
way ``refine_run`` does. Models that need separated vocals (``sources`` other than ``("mix",)``) cannot
run here (no separation step): :class:`RefineUnavailable` says so and the caller keeps Stage A.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.types import Line

FFMPEG_DEFAULT = Path("C:/ffmpeg/bin/ffmpeg.exe")


class RefineUnavailable(RuntimeError):
    """Stage B cannot run for this input / checkpoint (the caller keeps the Stage A times)."""


def bundled_ffmpeg() -> Path | None:
    """The ffmpeg inside the imageio-ffmpeg package (the app installs it on Linux and macOS), None if not there."""
    try:
        import imageio_ffmpeg

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError, OSError):
        return None
    return exe if exe.is_file() else None


def find_ffmpeg(explicit: str | Path | None = None) -> str:
    if explicit:
        return str(explicit)
    if FFMPEG_DEFAULT.exists():
        return str(FFMPEG_DEFAULT)
    found = shutil.which("ffmpeg") or bundled_ffmpeg()
    if not found:
        raise FileNotFoundError("ffmpeg not found (looked in C:/ffmpeg/bin and PATH); pass --ffmpeg")
    return str(found)


def decode_audio(src: str | Path, dst: str | Path, *, ffmpeg: str | Path | None = None, sr: int = 44100) -> Path:
    """Any audio/video file -> mono 32-bit float WAV at ``sr`` (video streams dropped)."""
    cmd = [find_ffmpeg(ffmpeg), "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr),
           "-c:a", "pcm_f32le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not Path(dst).exists():
        raise RuntimeError(f"ffmpeg failed on {src}: {r.stderr.strip()[:400]}")
    return Path(dst)


@dataclass
class StageAOutput:
    result: Any  # kugiri.align.common.AlignResult
    emission: np.ndarray | None  # log-probs [T, V] or None if Stage A failed
    blank: int
    emitter: Any
    mel: np.ndarray | None = None  # what the joint model looks at, kept by refine_hypotheses: with these a line
    hidden: np.ndarray | None = None  # can be timed again without the audio (kugiri.output.retime)


def run_stage_a(wav: str | Path, lines: list[Line], *, device: str | None = None, emitter: Any = None,
                kid: str = "", progress: Callable[[float], None] | None = None) -> StageAOutput:
    """Robust NextFire alignment of ``lines`` (text only: all times in ``lines`` are ignored). ``progress(f)``
    reports the share of the audio the speech model has covered."""
    from kugiri.align import nextfire

    emitter = emitter or nextfire.NextFireEmitter(device)
    if hasattr(emitter, "keep"):  # spares the joint boundary model a second run of the speech model
        from kugiri.joint.ssl import LAYERS

        emitter.keep(LAYERS)
    res, emission = nextfire.align_song(wav, lines, emitter, mode="robust", kid=kid, audio_source="mix", progress=progress)
    if res.uses_reference_times:  # cannot happen in robust mode; guard the "never use reference times" rule
        raise RuntimeError("Stage A used reference times")
    return StageAOutput(res, emission, int(getattr(emitter, "blank", 0)), emitter)


def load_refiner(path: str | Path, device: str):
    """-> (model, checkpoint) of either kind of Stage B file: the 5 ms window refiner or the joint model."""
    from kugiri.joint.infer import read_checkpoint

    ck = read_checkpoint(path, "cpu")
    if ck.get("kind") == "joint":
        from kugiri.joint.infer import load_model
    else:
        from kugiri.refine.infer import load_model
    return load_model(path, device)


def refine_hypotheses(
    model_path: str | Path,
    wav: str | Path,
    lines: list[Line],
    stage_a: StageAOutput,
    *,
    device: str | None = None,
    iters: int | None = None,
    decode: str | None = None,
    monotone: bool | None = None,
    loaded: Any = None,
    progress: Callable[[float], None] | None = None,
) -> Any:
    """Stage B on in-memory inputs. Returns a new ``AlignResult`` (start/end refined, conf/flags kept).
    Raises :class:`RefineUnavailable` when it cannot run. ``progress(f)``: the share of the model's batches done
    (joint model only; the older refiner reports nothing). The joint model's inputs are kept on ``stage_a``, and
    ``wav`` is not read if they are there already."""
    res, emission = stage_a.result, stage_a.emission
    if res.failed or emission is None:
        raise RefineUnavailable(f"Stage A failed ({res.error}); nothing to refine")
    try:
        import torch

        from kugiri.refine import dataset as D
        from kugiri.refine import features as F
        from kugiri.refine import infer as I
    except Exception as e:
        raise RefineUnavailable(f"cannot import the refiner: {type(e).__name__}: {e}") from e
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model, ck = loaded if loaded else load_refiner(model_path, device)
    except Exception as e:
        raise RefineUnavailable(f"cannot load {model_path}: {type(e).__name__}: {e}") from e
    if ck.get("kind") == "joint":
        from kugiri.align.nextfire import load_audio_16k
        from kugiri.joint import infer as J
        from kugiri.joint.ssl import song_features

        if stage_a.mel is None:
            stage_a.mel = F.log_mel(F.load_audio(wav, F.SR))
            stage_a.hidden = song_features(stage_a.emitter, load_audio_16k(wav), ck["pca"]) if ck["cfg"]["n_ssl"] else None
        return J.refine(model, ck, lines, res, emission, stage_a.mel, stage_a.hidden, device, progress=progress)
    sources = tuple(ck.get("sources", ("mix",)))
    if sources != ("mix",):
        raise RefineUnavailable(f"{model_path} needs audio sources {sources}; only the full mix is available here")
    tuned = ck.get("infer", {})
    decode = decode or tuned.get("decode") or ck.get("decode", "median")
    iters = iters if iters is not None else int(tuned.get("iters", 1))
    monotone = monotone if monotone is not None else bool(tuned.get("monotone", True))
    feats = F.log_mel(F.load_audio(wav, F.SR)).astype(np.float16)
    song = D.build_song(
        "adhoc", lines, res, dur_ms=(res.audio_dur_s or len(feats) * F.HOP_MS / 1000.0) * 1000.0,
        feats=[feats], emission_probs=np.exp(emission).astype(np.float16), frame_ms=float(res.frame_ms or 20.0),
        blank=stage_a.blank, has_ref=False,
        gap_hint=I.ck_gap_hint(ck),  # build the inputs the way this checkpoint was trained
    )
    start, end = I.refine_song(model, song, device, iters=iters, decode=decode, monotone=monotone)
    return I.apply_to_result(res, start, end)
