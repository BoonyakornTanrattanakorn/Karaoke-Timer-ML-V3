"""A second try for songs the joint model doubts: listen to the voice alone.

Loud instruments are what most often sends the speech model to the wrong place. So the singing is taken out of the mix
(:mod:`kugiri.output.vocals`), the speech model listens to it, and Stage A runs twice more: on the voice alone and on the
average of both. The joint model then times each of these on the full mix, and every line the first answer doubted
gets the answer the model doubts least. Lines it was sure of stay as they are.

Checked on the 150 songs (of 578) the model doubted most (``docs/findings.md``, "Separated vocals for doubtful songs").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.output import adapter
from kugiri.types import Line

SONG_DOUBT = 0.3  # a line counts as doubted for the song if a start is wrong with at least this probability
SONG_SHARE = 0.045  # share of such lines that makes a second try worth it: about a quarter of the songs
LINE_DOUBT = 0.05  # only lines with at least this much doubt may change
SHARES = (0.5, 1.0)  # weight of the voice alone against the full mix


def doubted_share(res: Any) -> float:
    """Share of the lines the joint model is not sure of (0 if it gave no scores)."""
    s = [li.score for li in res.line_info]
    return float(np.mean([x > SONG_DOUBT for x in s])) if s else 0.0


def worth_it(res: Any) -> bool:
    return doubted_share(res) >= SONG_SHARE


def blend(mix: np.ndarray, voice: np.ndarray, share: float) -> np.ndarray:
    """Log-probabilities of the full mix and of the voice alone, averaged; as long as ``mix``."""
    n = len(mix)
    v = voice[:n] if len(voice) >= n else np.pad(voice, ((0, n - len(voice)), (0, 0)), mode="edge")
    return (1 - share) * mix + share * v.astype(mix.dtype)


def merge(first: Any, tries: list[Any]) -> tuple[Any, dict[int, int]]:
    """For every doubted line the result with the least doubt. -> (merged result, line_id -> index of the try used)."""
    infos = [{li.line_id: li for li in t.line_info} for t in tries]
    used: dict[int, int] = {}
    for li in first.line_info:
        if not li.score >= LINE_DOUBT:
            continue
        best = min(range(len(tries)), key=lambda k: infos[k][li.line_id].score)
        if infos[best][li.line_id].score < li.score:
            used[li.line_id] = best
    return replace(first, hyps=take(first, tries, used),
                   line_info=[infos[used[li.line_id]][li.line_id] if li.line_id in used else li for li in first.line_info]), used


def take(first: Any, tries: list[Any], used: dict[int, int]) -> list[Any]:
    return [tries[used[h.line_id]].hyps[i] if h.line_id in used else h for i, h in enumerate(first.hyps)]


def listen_to_voice(wav: Path, stage_a: adapter.StageAOutput, model: str | Path, device: str,
                    progress: Callable[[float], None]) -> np.ndarray:
    """Letter probabilities of the voice alone, in the frames of ``stage_a.emission``."""
    import torch
    from torchaudio.functional import resample

    from kugiri.align.nextfire import SAMPLE_RATE, emit_chunked
    from kugiri.audio_io import read_audio
    from kugiri.output import vocals as V

    data, sr = read_audio(wav)
    if sr != V.SAMPLE_RATE:
        raise ValueError(f"the separator needs {V.SAMPLE_RATE} Hz audio, not {sr}")
    net = V.load_separator(model, device)
    try:
        voice = V.separate(net, data.mean(axis=1), lambda f: progress(0.6 * f))
    finally:
        del net  # the speech model needs the memory
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    wav16 = resample(torch.from_numpy(voice), sr, SAMPLE_RATE).numpy()
    if hasattr(stage_a.emitter, "keep"):
        stage_a.emitter.keep(())
    return emit_chunked(stage_a.emitter, wav16, float(getattr(stage_a.result, "chunk_s", 0.0) or 0.0),
                        progress=lambda f: progress(0.6 + 0.3 * f))


def try_harder(wav: Path, lines: list[Line], stage_a: adapter.StageAOutput, first: Any, vocals_model: str | Path,
               refine_model: str | Path, *, device: str | None = None, loaded: Any = None,
               progress: Callable[[float], None] | None = None) -> tuple[Any, adapter.StageAOutput, int]:
    """``first``: the joint model's result on the full mix. -> (new result, ``stage_a`` with the rough times that go
    with it, number of lines that changed)."""
    from kugiri.align.robust import align_lines_robust

    if stage_a.mel is None or stage_a.emission is None:
        raise adapter.RefineUnavailable("only the joint model can compare two answers")
    device = device or str(stage_a.emitter.device)
    report = progress or (lambda f: None)
    report(0.0)
    voice = listen_to_voice(Path(wav), stage_a, vocals_model, device, report)
    rough, tries = [], []
    for k, share in enumerate(SHARES):
        res = align_lines_robust(lines, blend(stage_a.emission, voice, share), stage_a.emitter.vocab, stage_a.blank,
                                 audio_dur_s=stage_a.result.audio_dur_s)
        tries.append(adapter.refine_hypotheses(refine_model, wav, lines, replace(stage_a, result=res), device=device,
                                               loaded=loaded))
        rough.append(res)
        report(0.9 + 0.1 * (k + 1) / len(SHARES))
    final, used = merge(first, tries)
    a = replace(stage_a.result, hyps=take(stage_a.result, rough, used))
    return final, replace(stage_a, result=a), len(used)
