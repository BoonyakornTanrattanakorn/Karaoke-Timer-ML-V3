"""One whole run of the app on a made-up "song": does it work on this computer, and are the times right?

The sound is synthetic vowels (a buzz through two or three resonances) at known times, so no recording is needed.
    python scripts/smoke_test.py OUT_DIR [more options for kugiri.app, such as --device cpu]
Downloads the models if they are missing. Exit code 1 if a line starts more than 0.3 s from the truth.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
FORMANTS = {"a": (800, 1300, 2600), "i": (300, 2300, 3000), "u": (350, 1200, 2400), "e": (500, 1900, 2600),
            "o": (500, 850, 2500)}
LINES = ("a o i i e", "u e o a u", "i e a o i", "o i a e u")  # one syllable per vowel
SYLLABLE, GAP, LEAD = 0.45, 2.0, 1.5  # seconds


def vowel(name: str, f0: float) -> np.ndarray:
    n = int(SYLLABLE * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for h in range(1, int(5000 / f0)):  # harmonics, louder near the resonances
        f = h * f0
        gain = sum(a / (1 + ((f - c) / 90) ** 2) for a, c in zip((1.0, 0.6, 0.3), FORMANTS[name]))
        out += gain * np.sin(2 * np.pi * f * t)
    edge = int(0.04 * SR)
    env = np.ones(n)
    env[:edge], env[-edge:] = np.linspace(0, 1, edge), np.linspace(1, 0, edge)
    return out * env / np.abs(out).max() * 0.5


def make_song(path: Path) -> list[float]:
    """Writes the sound; returns when each line starts (seconds)."""
    parts, starts, t = [np.zeros(int(LEAD * SR))], [], LEAD
    for k, line in enumerate(LINES):
        starts.append(t)
        for j, v in enumerate(line.split()):
            parts.append(vowel(v, 180 + 20 * ((j + k) % 4)))
        parts.append(np.zeros(int(GAP * SR)))
        t += len(line.split()) * SYLLABLE + GAP
    y = np.concatenate(parts)
    y += np.random.default_rng(0).normal(0, 1e-3, len(y))
    sf.write(path, y.astype(np.float32), SR, subtype="PCM_16")
    return starts


def line_starts(ass: Path) -> list[float]:
    """When the first syllable of each karaoke line starts (the event starts earlier: a silent \\k comes first)."""
    out = []
    for row in ass.read_text(encoding="utf-8-sig").splitlines():
        if row.startswith("Comment:") and ",karaoke," in row:
            h, m, s = row.split(",")[1].split(":")
            t = int(h) * 3600 + int(m) * 60 + float(s)
            for cs, text in re.findall(r"\{[^}]*?\\k[fo]?(\d+)[^}]*\}([^{]*)", row):
                if text.strip():
                    break
                t += int(cs) / 100
            out.append(t)
    return out


def main() -> int:
    from kugiri.app.__main__ import main as app

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    truth = make_song(out / "vowels.wav")
    (out / "vowels.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    rc = app(["--song", str(out / "vowels.wav"), "--lyrics", str(out / "vowels.txt"), "--out", str(out / "vowels.ass"),
              "--overwrite", "--verbose", *sys.argv[2:]])
    if rc:
        return rc
    got = line_starts(out / "vowels.ass")
    print("line starts, truth:", [round(t, 2) for t in truth], "Kugiri:", [round(t, 2) for t in got])
    ok = len(got) == len(truth) and all(abs(a - b) <= 0.3 for a, b in zip(got, truth))
    print("OK" if ok else "WRONG: a line is more than 0.3 s off")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
