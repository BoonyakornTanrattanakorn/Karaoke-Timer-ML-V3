"""Robust global CTC alignment (Stage A v2): the same NextFire emissions, a better decoding graph.

Everything here works from the emission matrix and the lyrics text only. No reference time is
read (``AlignResult.uses_reference_times`` stays False).

What changes with respect to ``nextfire.align_lines(mode="global")`` (see ``data/runs/pilot_global_v2/summary.md``
for the evidence behind each item):

1. **Compact lines** (``intra_blank_pen``). Blank frames *inside* a line cost an extra ``pen`` nats
   per frame, blank frames *between* lines (an explicit absorber token, see ``align_flat``) cost
   nothing extra. Plain CTC lets a line's first/last token float anywhere in a long gap (the
   emission is flat there and the tie-break decides), so a line gets stretched across an
   instrumental or repeated "la la la" lines drift. The penalty prefers the placement where the
   line is dense.
2. **Tied duplicate lines** (``tie_dups``). Two adjacent lines with identical text are either sung
   one after the other (a repeat) or simultaneously (duet/unison: KM then lists the text once per
   singer). A monotonic aligner cannot place two lines on the same audio. The first pass aligns
   the song with the second line of every such pair removed; a local likelihood test (does the
   audio next to the first copy really contain the text a second time?) then re-inserts the
   genuine repeats; the tied copies get the times of their partner.
3. **Line confidence** (``line_conf``/``line_features`` + ``flags``): per-line features and a
   logistic score calibrated on the pilot train+val songs; see ``kugiri.align.flags``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from kugiri.align import flags
from kugiri.align.common import AlignResult, LineInfo, SylHyp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RobustConfig:
    intra_blank_pen: float = 0.1  # nats per frame subtracted from blank inside a line (0 = plain CTC)
    tie_dups: bool = True  # decide tied vs repeated for adjacent identical lines
    tie_p: float = 0.5  # a pair of identical lines is tied if the logistic score below exceeds this
    mid_empty: bool = True  # put letterless syllables ("~") halfway to the next sung syllable
    flags: bool = True  # compute line features, flags and the song-level failure flag
    use_model: bool = True  # apply the calibrated line flag model if flag_model.json exists


# --------------------------------------------------------------------------------------
# CTC with a between-line absorber token
# --------------------------------------------------------------------------------------


def aug_emission(em: np.ndarray, blank: int, pen: float) -> np.ndarray:
    """``[T, V]`` log-probs -> ``[T, V+1]``: blank gets ``-pen``; column ``V`` is the between-line blank."""
    T, V = em.shape
    out = np.empty((T, V + 1), dtype=np.float32)
    out[:, :V] = em
    out[:, blank] = em[:, blank] - pen
    out[:, V] = em[:, blank]
    return out


def forced(aug: np.ndarray, groups: list[list[int]], blank: int):
    """Forced alignment of token groups (one per line) separated by the absorber token.

    ``aug`` is the output of :func:`aug_emission`. Returns ``(spans_per_group, total_logprob)``;
    ``spans_per_group[i]`` has one span (start, end exclusive, score) per id of group i. Empty
    groups give an empty list. Raises ``RuntimeError``/``ValueError`` if the tokens do not fit.
    """
    import torch
    from torchaudio.functional import forced_align, merge_tokens

    G = aug.shape[1] - 1
    targets: list[int] = [G]
    owner: list[int] = [-1]
    for gi, ids in enumerate(groups):
        if not ids:
            continue
        targets += ids + [G]
        owner += [gi] * len(ids) + [-1]
    aligned, scores = forced_align(
        torch.from_numpy(np.ascontiguousarray(aug))[None], torch.tensor([targets], dtype=torch.int32), blank=blank
    )
    spans = merge_tokens(aligned[0], scores[0].exp(), blank=blank)
    if len(spans) != len(targets):
        raise RuntimeError(f"{len(spans)} spans for {len(targets)} targets")
    out: list[list[Any]] = [[] for _ in groups]
    for sp, o in zip(spans, owner):
        if o >= 0:
            out[o].append(sp)
    return out, float(scores[0].sum())


# --------------------------------------------------------------------------------------
# Duplicate lines
# --------------------------------------------------------------------------------------


def dup_chains(ids_per_line: list[list[int]]) -> list[list[int]]:
    """Runs of adjacent lines (by index, empty lines skipped) with identical token ids; length >= 2."""
    chains: list[list[int]] = []
    cur: list[int] = []
    last: tuple[int, ...] | None = None
    for i, ids in enumerate(ids_per_line):
        if not ids:
            continue
        key = tuple(ids)
        if key == last:
            cur.append(i)
        else:
            if len(cur) > 1:
                chains.append(cur)
            cur, last = [i], key
    if len(cur) > 1:
        chains.append(cur)
    return chains


# --------------------------------------------------------------------------------------
# Whole-song entry point on a precomputed emission
# --------------------------------------------------------------------------------------


def _mid_empty(hy: list[SylHyp]) -> None:
    """Syllables without letters ("~" = held note) have no acoustic cue. Plain CTC puts them at the end of
    the previous syllable, 67% of them more than 200 ms late on the pilot train+val songs (the note
    change is inside the held vowel); halfway to the next sung syllable it is 12%."""
    sung = [k for k, h in enumerate(hy) if h.reason != "empty"]
    for k, h in enumerate(hy):
        if h.reason != "empty":
            continue
        p = max((j for j in sung if j < k), default=None)
        n = min((j for j in sung if j > k), default=None)
        if p is None:
            continue
        a = hy[p]
        if n is not None:
            h.start_ms = int(round(a.start_ms + 0.5 * (hy[n].start_ms - a.start_ms)))
            h.end_ms = max(h.start_ms, hy[n].start_ms)
        else:
            h.start_ms = int(round(a.start_ms + 0.5 * (a.end_ms - a.start_ms)))
            h.end_ms = max(h.start_ms, a.end_ms)


def _line_conf(spans: list[Any]) -> float:
    return float(np.mean([x.score for x in spans])) if spans else 0.0


# Logistic score for "this adjacent identical pair is sung simultaneously (tied)". Features come from the
# pass-0 alignment, which has to place the copies one after the other: the lower of the two line
# confidences, and the lower seconds per token (a tied copy is squeezed into the other's audio).
# Fitted on the 222 identical-adjacent pairs of the 167 usable pilot train+val songs.
TIE_LOGIT = (2.455, -7.303, -17.803)  # intercept, min conf, min seconds per token
FRAME_S = 0.02


def tie_prob(conf_a: float, conf_b: float, sec_per_tok_a: float, sec_per_tok_b: float) -> float:
    z = TIE_LOGIT[0] + TIE_LOGIT[1] * min(conf_a, conf_b) + TIE_LOGIT[2] * min(sec_per_tok_a, sec_per_tok_b)
    return float(1.0 / (1.0 + np.exp(-z)))


def tied_lines(chains: list[list[int]], spans: list[list[Any]], p_min: float) -> set[int]:
    """Second copies judged simultaneous with the copy before them (see ``TIE_LOGIT``)."""
    tied: set[int] = set()
    for ch in chains:
        for a, b in zip(ch, ch[1:]):
            if not spans[a] or not spans[b]:
                continue
            spt = [(sp[-1].end - sp[0].start) * FRAME_S / len(sp) for sp in (spans[a], spans[b])]
            if tie_prob(_line_conf(spans[a]), _line_conf(spans[b]), spt[0], spt[1]) > p_min:
                tied.add(b)
    return tied


def align_lines_robust(
    lines: list[Any],
    emission: np.ndarray,
    vocab: dict[str, int],
    blank: int,
    *,
    audio_dur_s: float,
    cfg: RobustConfig | None = None,
) -> AlignResult:
    """Robust counterpart of ``nextfire.align_lines(mode="global")``. Never raises."""
    from kugiri.align import nextfire as nf

    cfg = cfg or RobustConfig()
    res = AlignResult(mode="robust", uses_reference_times=False)
    T = int(emission.shape[0])
    frame_ms = audio_dur_s * 1000.0 / T if T else 20.0
    res.n_frames, res.frame_ms, res.audio_dur_s = T, frame_ms, audio_dur_s
    per_line = nf._prepare(lines, vocab)
    rows = [r for r in per_line if r]  # lines with at least one non-gap syllable
    all_sylls = [s for r in rows for s in r]
    ids_per_line = [[i for s in r for i in s.ids] for r in rows]
    try:
        if not any(ids_per_line):
            raise ValueError("no alignable letters in the lyrics")
        aug = aug_emission(emission, blank, cfg.intra_blank_pen)
        spans, _ = forced(aug, ids_per_line, blank)
        chains = dup_chains(ids_per_line) if cfg.tie_dups else []
        tied: set[int] = set()
        if chains:
            tied = tied_lines(chains, spans, cfg.tie_p)
        if tied:
            spans, _ = forced(aug, [[] if i in tied else ids for i, ids in enumerate(ids_per_line)], blank)
            for ch in chains:  # a tied copy takes the spans of the copy before it
                for a, b in zip(ch, ch[1:]):
                    if b in tied:
                        spans[b] = spans[a]
        cursor = 0
        per_hyps: list[list[SylHyp]] = []
        for i, (row, sp) in enumerate(zip(rows, spans)):
            hy = nf._from_spans(row, sp, 0, frame_ms, cursor)
            if cfg.mid_empty:
                _mid_empty(hy)
            if hy:
                cursor = hy[-1].end_ms
            if i in tied:
                for h in hy:
                    h.reason = h.reason or "tied"
            per_hyps.append(hy)
            res.hyps.extend(hy)
        if cfg.flags:
            pnb = 1.0 - np.exp(emission[:, blank].astype(np.float64))
            X = flags.line_features(
                per_hyps, [[len(s.ids) for s in row] for row in rows],
                np.concatenate([[0.0], np.cumsum(pnb)]), frame_ms, tied, {i for ch in chains for i in ch},
            )
            res.line_info = [
                LineInfo(row[0].line_id, float(x[0]), tied=i in tied, feats=[float(v) for v in x])
                for i, (row, x) in enumerate(zip(rows, X))
            ]
            flags.apply_flags(res, flags.FlagModel.load() if cfg.use_model else None)
    except Exception as e:  # never crash: whole-song even spacing, everything flagged
        logger.warning("robust alignment failed (%s); even spacing", e)
        res.failed, res.error = True, f"{type(e).__name__}: {e}"
        res.hyps = nf._even(all_sylls, 0, int(round(audio_dur_s * 1000)))
        res.line_info, res.song_conf, res.song_failed = [], 0.0, True
    return res
