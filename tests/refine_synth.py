"""Synthetic songs for the Stage B tests: no audio files, no model, no real data."""

from __future__ import annotations

import numpy as np

from kugiri.align.common import AlignResult, SylHyp
from kugiri.refine.dataset import SongData, build_song
from kugiri.types import Line, Syllable

SYLS = ["ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "ta", "chi", "na", "ni", "ha", "ma", "ra", "N", "a", "o"]


def make_lines(rng: np.random.Generator, n_lines: int = 6, n_syl: int = 6, gap_in_line: bool = True) -> list[Line]:
    lines, t = [], 1000
    for li in range(n_lines):
        syls, t0 = [], t
        for i in range(n_syl):
            d = int(rng.choice([150, 200, 300, 450]))
            syls.append(Syllable(str(rng.choice(SYLS)), t, t + d, "k", False))
            t += d
            if gap_in_line and i == n_syl // 2:  # a real pause in the middle of the line
                g = int(rng.choice([300, 500]))
                syls.append(Syllable("", t, t + g, "k", True))
                t += g
        lines.append(Line(li, t0, t, "Default", "", syls))
        t += 1500
    return lines


def synth_features(lines: list[Line], dur_ms: float, rng: np.random.Generator) -> np.ndarray:
    """[T,128] float16 features: 'voiced' energy in mid bands while a syllable is sung, a short
    broadband burst at each onset. Boundaries are therefore visible at 5 ms."""
    T = int(dur_ms // 5) + 1
    f = rng.normal(-1.2, 0.05, size=(T, 128)).astype(np.float32)
    for ln in lines:
        for s in ln.syllables:
            if s.is_gap:
                continue
            a, b = s.start_ms // 5, s.end_ms // 5
            f[a:b, 10:50] += 1.2
            f[a:b, 74:114] += 1.2
            f[a:a + 3, :] += 0.6
    return f.astype(np.float16)


def make_hyp(lines: list[Line], rng: np.random.Generator, sd_ms: float = 40.0, bias_ms: float = 0.0,
             end_bias_ms: float = -60.0) -> AlignResult:
    """Stage A stand-in: reference + noise; ends = token end shortly after the start (line ends biased early)."""
    res = AlignResult(kid="syn", mode="global", audio_dur_s=0.0)
    for ln in lines:
        for si, s in enumerate(ln.syllables):
            if s.is_gap:
                continue
            st = int(s.start_ms + bias_ms + rng.normal(0, sd_ms))
            en = int(s.end_ms + end_bias_ms + rng.normal(0, sd_ms))
            res.hyps.append(SylHyp(ln.line_id, si, s.text, st, max(st, en), False, 0.5, ""))
    return res


def make_song(seed: int = 0, kid: str = "syn", n_lines: int = 6, sd_ms: float = 40.0, with_emission: bool = True,
              with_feats: bool = True, gap_hint: bool = True) -> tuple[SongData, list[Line], AlignResult]:
    rng = np.random.default_rng(seed)
    lines = make_lines(rng, n_lines)
    dur_ms = max(s.end_ms for ln in lines for s in ln.syllables) + 2000.0
    res = make_hyp(lines, rng, sd_ms=sd_ms)
    res.audio_dur_s = dur_ms / 1000
    feats = [synth_features(lines, dur_ms, rng)] if with_feats else []
    em = None
    if with_emission:
        T = int(dur_ms // 20)
        em = rng.random((T, 6)).astype(np.float16)
        em /= em.sum(1, keepdims=True)
    song = build_song(kid, lines, res, dur_ms=dur_ms, feats=feats, emission_probs=em, frame_ms=20.0, blank=0,
                      gap_hint=gap_hint)
    return song, lines, res
