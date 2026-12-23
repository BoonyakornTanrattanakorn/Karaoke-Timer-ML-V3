"""NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn baseline at KM-syllable level (Phase 2).

This is yohane's alignment (https://github.com/Japan7/yohane, MIT) re-targeted from "lyrics
text -> .ass" to "KM syllables -> hypothesis times", so the result scores 1:1 against the KM
reference. What is reused / replicated from yohane's ``Wav2Vec2ForcedAligner`` pipeline:

* model: ``Wav2Vec2ForCTC`` with the HF processor (zero-mean/unit-var normalised 16 kHz mono
  waveform), ``log_softmax`` over the logits -> one emission row per 20 ms frame;
* text: ``yohane.lyrics.normalize_uroman`` (lower-case, ``’``->``'``, everything but ``a-z'``
  dropped); one CTC token per character (vocab ``a-z'``); NO word-delimiter tokens between
  words (yohane aligns the flat token sequence);
* alignment: ``yohane.audio._align_token_spans`` = ``torchaudio.functional.forced_align`` over
  the whole sequence + ``merge_tokens`` (a private yohane helper; we fall back to the same two
  torchaudio calls if it cannot be imported);
* timing: frame index -> seconds with yohane's ``ratio = n_samples / n_frames`` (not 20.000 ms);
  syllable start = start of its first token span, end = end of its last token span. The
  "snap end to next syllable start" step of yohane's ``make_ass`` lives in
  ``kugiri.align.common.snap_ends``.

Deviations (all deliberate): the KM syllables ARE the syllables (yohane's ``auto_split`` is not
used); non-ASCII syllables (macrons, kana, ruby) are converted via ``kugiri.data.mora`` to
romaji letters instead of being dropped; the device is explicit (yohane uses CUDA when present);
songs longer than ``max_whole_s`` are windowed (yohane never windows); empty / unalignable
syllables and any CTC failure fall back instead of raising.

Modes -- READ THIS BEFORE QUOTING NUMBERS:

* ``global``       honest baseline. Uses ONLY audio + lyrics text (syllable order and letters).
                   No reference time is read. One CTC alignment over the whole song, like yohane.
* ``robust``       Stage A v2, same inputs as ``global`` (audio + lyrics only, no reference time):
                   blank penalty inside lines, simultaneous duplicate lines tied, held-note
                   syllables placed mid-note, line review flags. See ``kugiri.align.robust``.
* ``oracle-lines`` DIAGNOSTIC / upper-bound-ish. USES REFERENCE TIMES: every line is aligned
                   inside ``[first sung syllable start - margin, last sung syllable end + margin]``
                   of the KM .ass (leading/trailing gap syllables are display lead-in/out that
                   overlap neighbouring lines, so they are excluded). It separates "line
                   placement" errors from "within-line" errors. Never report it as a real result.

Emissions (``emission`` arrays, log-probabilities, shape ``[T, V]``, 20 ms frames, vocab in
``NextFireEmitter.vocab``) are returned by ``align_song`` and can be saved as ``.npy``.
"""

from __future__ import annotations

import functools
import importlib
import logging
import math
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from kugiri.align.common import AlignResult, SylHyp
from kugiri.data.mora import line_to_mora
from kugiri.types import Line, MoraGroup

logger = logging.getLogger(__name__)

MODEL_ID = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 320  # wav2vec2 conv stride: 20 ms at 16 kHz
RECEPTIVE_SAMPLES = 400
MODES = ("global", "oracle-lines", "robust")
DEFAULT_MARGIN_MS = 300
DEFAULT_MAX_WHOLE_S = 480.0

# --------------------------------------------------------------------------------------
# Text -> CTC tokens
# --------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _yohane(module: str, name: str) -> Any | None:
    """``yohane.<module>.<name>``, or None if yohane does not import. Tried once: Python does not remember a failed
    import, and repeating it for every syllable costs more than the alignment itself."""
    try:
        return getattr(importlib.import_module(f"yohane.{module}"), name)
    except Exception:
        return None


def _normalize_uroman(text: str) -> str:
    if (fn := _yohane("lyrics", "normalize_uroman")) is not None:
        return fn(text)
    # yohane missing: identical re-implementation
    text = text.lower().replace("’", "'")
    text = re.sub("([^a-z'\n ])", " ", text)
    text = re.sub(" +", " ", text)
    return text.strip()


def romaji_from_mora(tokens: list[str]) -> str:
    """Mora tokens -> romaji letters ('N' -> n, 'Q' -> nothing: the next mora carries the onset)."""
    return "".join("" if t == "Q" else t.lower() for t in tokens)


def syllable_letters(text: str, group: MoraGroup | None = None) -> str:
    """Letters (a-z and ') fed to the model for one KM syllable. May be empty (unalignable)."""
    if not text.isascii():
        if group is not None and group.ok and group.mora:
            return romaji_from_mora(group.mora)
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    s = _normalize_uroman(text).replace(" ", "")
    return "" if not s.strip("'") else s


# --------------------------------------------------------------------------------------
# Audio + emissions
# --------------------------------------------------------------------------------------


def no_cuda_guard() -> None:
    """Without a usable NVIDIA card, answer "is CUDA capturing a graph?" here instead of in PyTorch.

    transformers 5 asks it on every forward pass, also on the CPU. PyTorch's CUDA build for Windows (2.15) passes the
    question on to the NVIDIA driver, and on a PC without that driver the whole program crashes (access violation)."""
    import torch

    if not torch.cuda.is_available():
        torch.cuda.is_current_stream_capturing = lambda: False


def load_packed_ctc(folder: str | Path) -> Any | None:
    """The speech model from a folder whose ``model.safetensors`` is a small packed file (:mod:`kugiri.packed`), in
    full precision. None if it is an ordinary one."""
    from kugiri.packed import is_packed, load_packed

    file = Path(folder) / "model.safetensors"
    if not is_packed(file):
        return None
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    with torch.device("meta"):
        model = Wav2Vec2ForCTC(Wav2Vec2Config.from_pretrained(folder))
    model.load_state_dict(load_packed(file), assign=True)
    left = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if left:
        raise ValueError(f"{file} lacks {', '.join(left[:3])}")
    return model


def load_audio_16k(path: str | Path) -> np.ndarray:
    """Any-rate audio file -> mono float32 16 kHz (torchaudio resample, as yohane)."""
    import torch
    from torchaudio.functional import resample

    from kugiri.audio_io import read_audio

    data, sr = read_audio(path)
    mono = torch.from_numpy(data.mean(axis=1))
    if sr != SAMPLE_RATE:
        mono = resample(mono, sr, SAMPLE_RATE)
    return mono.numpy().astype(np.float32)


class NextFireEmitter:
    """Callable ``wav16 (float32 [N]) -> log-probs float32 [T, V]``; model loaded lazily. Threads may share one:
    the model runs for one of them at a time.

    ``gpu_lock``: lock file shared by parallel processes, so only one runs the model at a time (two long
    songs together do not fit in 8 GB).

    ``keep_memory``: hold on to GPU memory between songs, up to ``SPARE_VRAM`` below the card's size, instead of
    freeing it after each one, which takes longer than the model itself. For a process that has the GPU to itself."""

    SPARE_VRAM = 2 * 2**30  # left for the desktop
    ROOMY_S = 300.0  # longer songs get the whole, freshly freed card: short of memory, the GPU library switches
    # to other algorithms and a few times come out differently

    def __init__(self, device: str | None = None, model_id: str = MODEL_ID, gpu_lock: str | Path | None = None,
                 keep_memory: bool = False):
        import torch

        if gpu_lock is None:
            self._lock: Any = threading.RLock()
        else:
            from filelock import FileLock

            self._lock = FileLock(str(gpu_lock))

        self.keep_memory = keep_memory
        self._load_lock = threading.Lock()
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._processor = None
        self.vocab: dict[str, int] = {}
        self.blank = 0
        self.keep_layers: tuple[int, ...] = ()  # hidden states to hold on to (see joint.ssl); one caller at a time
        self.kept: tuple[int, list] | None = None  # (samples of the audio, the layers) of the last call

    def keep(self, layers: tuple[int, ...]) -> None:
        self.keep_layers = tuple(layers)

    def take_kept(self) -> tuple[int, list] | None:
        """What the last call kept, once (it holds GPU memory)."""
        k, self.kept = self.kept, None
        return k

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        no_cuda_guard()
        self._processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        model = load_packed_ctc(self.model_id) or Wav2Vec2ForCTC.from_pretrained(self.model_id)
        # Half precision on CUDA: full precision needs over 8 GB for a ~5 min song and then crawls in
        # shared memory. On 5 songs it moved at most 0.8% of onsets, each by one 20 ms frame.
        self.half = str(self.device).startswith("cuda")
        self._model = (model.half() if self.half else model).eval().to(self.device)
        self.vocab = dict(self._processor.tokenizer.get_vocab())
        blank = model.config.pad_token_id
        assert blank is not None
        self.blank = int(blank)

    def __call__(self, wav16: np.ndarray) -> np.ndarray:
        import torch

        with self._load_lock:
            self._load()
        inputs = self._processor(audio=wav16, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.half() if self.half and v.is_floating_point() else v for k, v in inputs.items()}
        with self._lock:
            if not (self.half and self.keep_memory):
                try:
                    return self._forward(inputs)
                finally:
                    # Songs of different lengths otherwise pile up reserved blocks until they spill into shared
                    # memory (several times slower), and the next process needs the room.
                    if self.half:
                        torch.cuda.empty_cache()
            # Under a limit, PyTorch reuses its reserved blocks and frees them only when it runs into the limit.
            index = torch.device(self.device).index or 0  # these calls refuse a plain "cuda"
            total = torch.cuda.get_device_properties(index).total_memory
            torch.cuda.set_per_process_memory_fraction(max(0.5, 1 - self.SPARE_VRAM / total), index)
            if len(wav16) <= self.ROOMY_S * SAMPLE_RATE:
                try:
                    return self._forward(inputs)
                except torch.cuda.OutOfMemoryError:
                    pass  # retried outside the handler: the exception keeps the failed attempt's tensors alive
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(1.0, index)
            try:
                return self._forward(inputs)
            finally:
                torch.cuda.empty_cache()

    def _forward(self, inputs: dict[str, Any]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            out = self._model(**{k: v.to(self.device) for k, v in inputs.items()}, output_hidden_states=bool(self.keep_layers))
            if self.keep_layers:
                self.kept = (inputs["input_values"].shape[-1], [out.hidden_states[i][0] for i in self.keep_layers])
            logits = out.logits.float()
            return torch.nn.functional.log_softmax(logits, dim=-1)[0].float().cpu().numpy()


def emit_chunked(
    fn: Callable[[np.ndarray], np.ndarray],
    wav: np.ndarray,
    chunk_s: float = 0.0,
    overlap_s: float = 4.0,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Emissions of ``wav`` via ``fn``; ``chunk_s <= 0`` -> one pass (yohane). Otherwise windows of
    ``chunk_s`` overlapping by ``overlap_s``; each frame comes from the window it is most central in.
    ``progress(f)``: called after each window with the share of the audio covered so far (once, with 1.0, for a
    single pass); it changes nothing in the result."""
    if chunk_s <= 0 or len(wav) <= chunk_s * SAMPLE_RATE:
        out = fn(wav)
        if progress:
            progress(1.0)
        return out
    c = int(chunk_s * SAMPLE_RATE) // (2 * FRAME_SAMPLES) * (2 * FRAME_SAMPLES)
    o = int(overlap_s * SAMPLE_RATE) // (2 * FRAME_SAMPLES) * (2 * FRAME_SAMPLES)
    o = min(o, c // 2 // (2 * FRAME_SAMPLES) * (2 * FRAME_SAMPLES))
    half = o // 2 // FRAME_SAMPLES  # frames dropped on each side of an overlap
    stride = c - o
    pieces: list[np.ndarray] = []
    a = 0
    while True:
        b = min(a + c, len(wav))
        em = fn(wav[a:b])
        last = b >= len(wav)
        if progress:
            progress(b / len(wav))
        pieces.append(em[(0 if a == 0 else half) : (em.shape[0] if last else c // FRAME_SAMPLES - half)])
        if last:
            break
        a += stride
    return np.concatenate(pieces, axis=0)


# --------------------------------------------------------------------------------------
# CTC forced alignment
# --------------------------------------------------------------------------------------


def ctc_spans(emission: np.ndarray, tokens: list[int], blank: int) -> list[Any]:
    """Forced-align one flat token sequence; returns one ``TokenSpan`` (start, end exclusive, score)
    per token. Raises if the sequence cannot fit (``T < len + repeats``)."""
    import torch

    em = torch.from_numpy(np.ascontiguousarray(emission, dtype=np.float32))
    if (fn := _yohane("audio", "_align_token_spans")) is not None:
        return fn(em, [tokens], blank=blank)[0]
    from torchaudio.functional import forced_align, merge_tokens

    targets = torch.tensor([tokens], dtype=torch.int32)
    aligned, scores = forced_align(em[None], targets, blank=blank)
    return merge_tokens(aligned[0], scores[0].exp(), blank=blank)


# --------------------------------------------------------------------------------------
# Syllable-level alignment
# --------------------------------------------------------------------------------------


class _S:
    """One non-gap KM syllable to time."""

    __slots__ = ("line_id", "syl_index", "text", "letters", "ids")

    def __init__(self, line_id: int, syl_index: int, text: str, letters: str, ids: list[int]):
        self.line_id, self.syl_index, self.text, self.letters, self.ids = line_id, syl_index, text, letters, ids


def _prepare(lines: list[Line], vocab: dict[str, int]) -> list[list[_S]]:
    """Per line: its non-gap syllables with model token ids (characters outside the vocab dropped)."""
    out: list[list[_S]] = []
    for ln in lines:
        try:
            groups = {g.syllable_index: g for g in line_to_mora(ln)}
        except Exception:
            groups = {}
        row = []
        for si, s in enumerate(ln.syllables):
            if s.is_gap:
                continue
            letters = syllable_letters(s.text, groups.get(si))
            ids = [vocab[c] for c in letters if c in vocab and c != "|"]
            row.append(_S(ln.line_id, si, s.text, letters, ids))
        out.append(row)
    return out


def _even(sylls: list[_S], t0: int, t1: int, reason: str = "fallback") -> list[SylHyp]:
    """Spread syllables over [t0, t1] proportionally to their letter count. All flagged."""
    t1 = max(t1, t0)
    w = [max(1, len(s.letters)) for s in sylls]
    tot = float(sum(w)) or 1.0
    out, acc = [], 0.0
    for s, wi in zip(sylls, w):
        a = t0 + (t1 - t0) * acc / tot
        acc += wi
        b = t0 + (t1 - t0) * acc / tot
        out.append(SylHyp(s.line_id, s.syl_index, s.text, int(round(a)), int(round(b)), True, 0.0, reason))
    return out


def _from_spans(sylls: list[_S], spans: list[Any], f0: int, frame_ms: float, cursor_ms: int) -> list[SylHyp]:
    """Token spans -> syllable hypotheses; syllables without tokens are interpolated and flagged."""
    out: list[SylHyp | None] = []
    k = 0
    for s in sylls:
        n = len(s.ids)
        if n == 0:
            out.append(None)
            continue
        sp = spans[k : k + n]
        k += n
        a = int(round((f0 + sp[0].start) * frame_ms))
        b = int(round((f0 + sp[-1].end) * frame_ms))
        conf = float(np.mean([x.score for x in sp]))
        out.append(SylHyp(s.line_id, s.syl_index, s.text, a, max(a, b), False, conf, ""))
    # interpolate empties: zero-length at the previous end, else the next start, else the cursor
    for i, s in enumerate(sylls):
        if out[i] is not None:
            continue
        prev = next((out[j] for j in range(i - 1, -1, -1) if out[j] is not None), None)
        nxt = next((out[j] for j in range(i + 1, len(sylls)) if out[j] is not None), None)
        t = prev.end_ms if prev else (nxt.start_ms if nxt else cursor_ms)
        out[i] = SylHyp(s.line_id, s.syl_index, s.text, t, t, True, 0.0, "empty")
    return out  # type: ignore[return-value]


def align_lines(
    lines: list[Line],
    emission: np.ndarray,
    vocab: dict[str, int],
    blank: int,
    *,
    mode: str = "global",
    audio_dur_s: float,
    margin_ms: int = DEFAULT_MARGIN_MS,
) -> AlignResult:
    """Align KM syllables on a precomputed emission. See the module docstring for the two modes
    (``oracle-lines`` reads the reference start/end of each line's first/last sung syllable)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "robust":
        from kugiri.align.robust import align_lines_robust

        return align_lines_robust(lines, emission, vocab, blank, audio_dur_s=audio_dur_s)
    res = AlignResult(mode=mode, uses_reference_times=(mode == "oracle-lines"))
    T = int(emission.shape[0])
    dur_ms = int(round(audio_dur_s * 1000))
    frame_ms = audio_dur_s * 1000.0 / T if T else 20.0
    res.n_frames, res.frame_ms, res.audio_dur_s = T, frame_ms, audio_dur_s
    per_line = _prepare(lines, vocab)
    all_sylls = [s for row in per_line for s in row]

    if mode == "global":
        try:
            flat = [i for s in all_sylls for i in s.ids]
            if not flat:
                raise ValueError("no alignable letters in the lyrics")
            spans = ctc_spans(emission, flat, blank)
            k, cursor = 0, 0
            for row in per_line:
                n = sum(len(s.ids) for s in row)
                hy = _from_spans(row, spans[k : k + n], 0, frame_ms, cursor)
                k += n
                if hy:
                    cursor = hy[-1].end_ms
                res.hyps.extend(hy)
        except Exception as e:  # never crash: whole-song even spacing, everything flagged
            logger.warning("global alignment failed (%s); even spacing", e)
            res.failed, res.error, res.hyps = True, f"{type(e).__name__}: {e}", []
            res.hyps = _even(all_sylls, 0, dur_ms)
        return res

    # oracle-lines: align each line inside its reference window
    cursor = 0
    for ln, row in zip(lines, per_line):
        if not row:
            continue
        sung = [s for s in ln.syllables if not s.is_gap]  # window = sung span: leading/trailing gaps
        s0, s1 = sung[0].start_ms, sung[-1].end_ms  # are display lead-in/out and overlap the neighbours
        w0 = max(0, s0 - margin_ms)
        w1 = min(dur_ms, s1 + margin_ms)
        f0 = min(max(0, int(math.floor(w0 / frame_ms))), max(T - 1, 0))
        f1 = min(T, max(f0 + 1, int(math.ceil(w1 / frame_ms))))
        try:
            flat = [i for s in row for i in s.ids]
            if not flat:
                raise ValueError("line has no alignable letters")
            spans = ctc_spans(emission[f0:f1], flat, blank)
            hy = _from_spans(row, spans, f0, frame_ms, cursor)
        except Exception as e:
            logger.warning("line %s: %s; even spacing", ln.line_id, e)
            res.n_fallback_lines += 1
            hy = _even(row, s0, s1)
        cursor = hy[-1].end_ms
        res.hyps.extend(hy)
    return res


# --------------------------------------------------------------------------------------
# Whole-song entry point
# --------------------------------------------------------------------------------------


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (MB); 0 if unavailable."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t)
                    for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                              "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                              "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2**20
            return 0.0
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if os.uname().sysname != "Darwin" else r / 2**20
    except Exception:
        return 0.0


def align_song(
    audio_path: str | Path,
    lines: list[Line],
    emitter: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    mode: str = "global",
    margin_ms: int = DEFAULT_MARGIN_MS,
    chunk_s: float = 0.0,
    max_whole_s: float = DEFAULT_MAX_WHOLE_S,
    vocab: dict[str, int] | None = None,
    blank: int | None = None,
    kid: str = "",
    audio_source: str = "",
    emission_out: str | Path | None = None,
    device: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> tuple[AlignResult, np.ndarray | None]:
    """Align the KM syllables of ``lines`` to ``audio_path``. Never raises (see ``AlignResult.failed``).

    ``mode``: ``global`` / ``robust`` (no reference times) or ``oracle-lines`` (uses reference line times).
    ``emitter`` defaults to :class:`NextFireEmitter(device)`; tests pass a fake with ``vocab``/``blank``.
    Returns ``(result, emission)``; ``emission`` is ``[T, V]`` log-probs at ~20 ms (None on failure).
    ``emission_out`` saves it as ``.npy`` (float32) plus ``<name>.vocab.json`` beside it.
    ``progress(f)``: the share of the audio the speech model has covered (see :func:`emit_chunked`).
    """
    t0 = time.perf_counter()
    res = AlignResult(kid=kid, mode=mode, audio_source=audio_source, model=MODEL_ID,
                      uses_reference_times=(mode == "oracle-lines"))
    emission = None
    dur_s = 0.0
    try:
        emitter = emitter or NextFireEmitter(device)
        res.device = str(getattr(emitter, "device", "cpu"))
        wav = load_audio_16k(audio_path)
        dur_s = len(wav) / SAMPLE_RATE
        eff_chunk = chunk_s if chunk_s > 0 else (60.0 if dur_s > max_whole_s else 0.0)
        cuda = str(res.device).startswith("cuda")
        if cuda:
            import torch

            torch.cuda.reset_peak_memory_stats()
        try:
            emission = emit_chunked(emitter, wav, eff_chunk, progress=progress)
        except Exception as e:
            if not (cuda and eff_chunk <= 0 and "out of memory" in str(e).lower()):
                raise
            logger.warning("CUDA OOM on the whole song; retrying in 60 s windows")
            torch.cuda.empty_cache()
            eff_chunk = 60.0
            emission = emit_chunked(emitter, wav, eff_chunk, progress=progress)
        res.chunk_s = eff_chunk
        if cuda:
            res.peak_vram_mb = torch.cuda.max_memory_allocated() / 2**20
        del wav
        vocab = vocab if vocab is not None else emitter.vocab  # type: ignore[attr-defined]
        blank = blank if blank is not None else emitter.blank  # type: ignore[attr-defined]
        t_em = time.perf_counter() - t0
        out = align_lines(lines, emission, vocab, blank, mode=mode, audio_dur_s=dur_s, margin_ms=margin_ms)
        out.emission_s = t_em
        if emission_out is not None:
            import json

            from kugiri.durable import write_durable, write_text_durable

            p = Path(emission_out)
            write_durable(p, lambda f: np.save(f, emission.astype(np.float32)))
            write_text_durable(p.with_suffix(".vocab.json"),
                               json.dumps({"vocab": vocab, "blank": blank, "frame_ms": out.frame_ms}))
        res_fields = (res.kid, res.audio_source, res.model, res.device)
        out.kid, out.audio_source, out.model, out.device = res_fields
        out.chunk_s, out.peak_vram_mb = res.chunk_s, res.peak_vram_mb
        res = out
    except Exception as e:  # unreadable audio, model load failure, ...: flagged even spacing
        logger.warning("align_song failed: %s", e)
        res.failed, res.error = True, f"{type(e).__name__}: {e}"
        res.audio_dur_s = dur_s
        sylls = [s for row in _prepare(lines, {}) for s in row]
        end = int(dur_s * 1000) or max((ln.syllables[-1].end_ms for ln in lines if ln.syllables), default=0)
        res.hyps = _even(sylls, 0, end)
    res.elapsed_s = time.perf_counter() - t0
    res.peak_rss_mb = peak_rss_mb()
    return res, emission
