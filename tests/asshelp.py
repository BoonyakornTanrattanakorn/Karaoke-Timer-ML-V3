"""Tiny synthetic .ass builder shared by the quality / pairs tests."""

from __future__ import annotations

import random

SYLS = ["ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "se", "so", "ta", "chi", "tsu", "te", "to",
        "na", "ni", "nu", "ne", "no", "ha", "hi", "fu", "he", "ho", "ma", "mi", "mu", "me", "mo",
        "ra", "ri", "ru", "re", "ro"]

HEADER = """[Script Info]
Title: test

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ts(ms: int) -> str:
    cs = round(ms / 10)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def line_text(sylls: list[tuple[str, int]]) -> str:
    """[(text, duration_ms)] -> ``{\\kNN}text...``"""
    return "".join(f"{{\\k{round(d / 10)}}}{t}" for t, d in sylls)


def make_ass(lines: list[tuple[int, list[tuple[str, int]]]], style: str = "S", end_pad_ms: int = 300,
             kind: str = "Comment", effect: str = "karaoke") -> str:
    """lines: [(start_ms, [(text, dur_ms)])]. End = start + sum(dur) + end_pad_ms."""
    out = [HEADER]
    for start, syl in lines:
        end = start + sum(d for _, d in syl) + end_pad_ms
        out.append(f"{kind}: 0,{ts(start)},{ts(end)},{style},,0,0,0,{effect},{line_text(syl)}\n")
    return "".join(out)


def gen_song(seed: int, n_lines: int = 30, n_syl: int = 6, start_ms: int = 5000, gap_ms: int = 1500,
             dur_choices: tuple[int, ...] = (150, 200, 250, 300, 400, 600)) -> list[tuple[int, list[tuple[str, int]]]]:
    """Random but reproducible song: n_lines of n_syl CV syllables with varied durations."""
    rng = random.Random(seed)
    t = start_ms
    lines = []
    for _ in range(n_lines):
        syl = [(rng.choice(SYLS), rng.choice(dur_choices)) for _ in range(n_syl)]
        lines.append((t, syl))
        t += sum(d for _, d in syl) + gap_ms
    return lines


def shift_jitter(lines, offset_ms: int, jitter_ms: int = 0, seed: int = 0):
    """Same lyrics, line starts shifted by offset_ms (+- jitter per line) and duration jitter."""
    rng = random.Random(seed)
    out = []
    for start, syl in lines:
        j = rng.randint(-jitter_ms, jitter_ms) if jitter_ms else 0
        new = [(t, max(10, d + (rng.randint(-jitter_ms, jitter_ms) if jitter_ms else 0))) for t, d in syl]
        out.append((start + offset_ms + j, new))
    return out
