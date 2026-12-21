"""Black-box check of ``kugiri.output.time_song`` on dataset songs.

    uv run python -m kugiri.output.e2e_check --kid 842986b8-... --kid 68ee9697-... --out-dir DIR

For each kid: the reference ``.ass`` is reduced to plain lyrics TEXT ONLY (one line per karaoke line, no times),
``time_song`` is run through its command line (with Stage B, and with ``--no-refine``), the written ``.ass`` is
parsed with ``kugiri.data.ass`` and compared with the reference. The syllabifier does not reproduce the KM
syllables exactly, so units are matched by the position of their first character in the line (non-space
characters counted); only units that start where a KM syllable starts are scored. Also reported: the cached
Stage A run on the KM syllables for the same matched set, and the line start / end errors (all lines).
No reference time is read before the comparison.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from kugiri.config import AUDIO_DIR, DATA_DIR, KMBASE_DIR
from kugiri.data.ass import parse_ass
from kugiri.eval.run import load_reference
from kugiri.types import Line


def plain_lyrics(lines: list[Line]) -> list[str]:
    """Text only: the syllable texts of each line that has a sung syllable, joined."""
    return [ln.text.strip() for ln in lines if any(not s.is_gap for s in ln.syllables)]


def _offsets(line: Line) -> list[tuple[int, int, int]]:
    """(char offset without whitespace, start_ms, end_ms) of each non-gap syllable."""
    out, pos = [], 0
    for s in line.syllables:
        if not s.is_gap:
            out.append((pos, s.start_ms, s.end_ms))
        pos += len(re.sub(r"\s", "", s.text))
    return out


def compare(ref_lines: list[Line], out_lines: list[Line]) -> dict:
    ref = [ln for ln in ref_lines if any(not s.is_gap for s in ln.syllables)]
    out = [ln for ln in out_lines if any(not s.is_gap for s in ln.syllables)]
    if len(ref) != len(out):
        raise ValueError(f"{len(out)} output lines for {len(ref)} reference lines")
    err, n_units, n_ref, ls, le = [], 0, 0, [], []
    for r, o in zip(ref, out):
        rr, oo = _offsets(r), _offsets(o)
        n_units += len(oo)
        n_ref += len(rr)
        rmap = {p: t for p, t, _ in rr}
        for p, t, _ in oo:
            if p in rmap:
                err.append(t - rmap[p])
        ls.append(oo[0][1] - rr[0][1])
        le.append(o.syllables[-1].end_ms - r.syllables[-1].end_ms if not r.syllables[-1].is_gap else np.nan)
    e = np.array(err, float)
    return {"n_ref": n_ref, "n_units": n_units, "n_matched": len(e), "err": e, "line_start": np.array(ls, float),
            "line_end": np.array([x for x in le if x == x], float)}


def summarise(c: dict) -> str:
    e = c["err"]
    if not len(e):
        return "no matched units"
    a = np.abs(e)
    h = lambda t: 100 * float((a <= t).mean())  # noqa: E731
    return (f"matched {c['n_matched']}/{c['n_units']} units ({c['n_ref']} KM syllables): onset MAE {a.mean():.0f} ms, "
            f"median |e| {np.median(a):.0f}, P95 {np.percentile(a, 95):.0f}, median signed {np.median(e):+.0f}, "
            f"hit@50/100/200 {h(50):.1f}/{h(100):.1f}/{h(200):.1f}%, >500ms {100 * float((a > 500).mean()):.1f}%; "
            f"line start MAE {np.abs(c['line_start']).mean():.0f} ms, line end MAE {np.abs(c['line_end']).mean():.0f} ms")


def cached_stage_a(kid: str, run_dir: Path, ref_lines: list[Line]) -> np.ndarray | None:
    """Errors of the cached Stage A run (KM syllables) for the same kid; all KM syllables."""
    from kugiri.align.common import load_result

    p = run_dir / f"{kid}.json"
    if not p.exists():
        return None
    res = load_result(p)
    by = {ln.line_id: ln for ln in ref_lines}
    return np.array([h.start_ms - by[h.line_id].syllables[h.syl_index].start_ms for h in res.hyps], float)


def main(argv: list[str] | None = None) -> int:
    from kugiri.output import time_song as TS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kid", action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--refine-model", type=Path, default=TS.DEFAULT_REFINE_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    ap.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    ap.add_argument("--cached-run", type=Path, default=DATA_DIR / "runs" / "pilot_global_v2")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for kid in a.kid:
        ref_lines, _ = load_reference(kid, a.kmbase)
        lyr = a.out_dir / f"{kid}.lyrics.txt"
        lyr.write_text("\n".join(plain_lyrics(ref_lines)) + "\n", encoding="utf-8")
        print(f"== {kid}: {len(plain_lyrics(ref_lines))} lyric lines", flush=True)
        results = {}
        for tag, extra in (("stageB", ["--refine-model", str(a.refine_model)]), ("stageA", ["--no-refine"])):
            out = a.out_dir / f"{kid}.{tag}.ass"
            args = ["--audio", str(a.audio_dir / f"{kid}.flac"), "--lyrics", str(lyr), "--out", str(out), *extra]
            if a.device:
                args += ["--device", a.device]
            TS.main(args)
            results[tag] = compare(ref_lines, parse_ass(out).lines)
            print(f"  {tag}: {summarise(results[tag])}", flush=True)
        ce = cached_stage_a(kid, a.cached_run, ref_lines)
        if ce is not None:
            ae = np.abs(ce)
            print(f"  cached Stage A on KM syllables (all {len(ce)}): MAE {ae.mean():.0f} ms, hit@50/100/200 "
                  f"{100 * (ae <= 50).mean():.1f}/{100 * (ae <= 100).mean():.1f}/{100 * (ae <= 200).mean():.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
