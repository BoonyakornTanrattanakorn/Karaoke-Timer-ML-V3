"""Writer -> parser round trip on real hypotheses.

    uv run python -m kugiri.output.roundtrip --run-name pilot_global_mix

Every ``<kid>.json`` of a run is written with :mod:`kugiri.output.ass_writer` (syllable texts and line structure
of the KM reference, times from the hypothesis), parsed back with :mod:`kugiri.data.ass` and compared with the
times the writer was asked to write (after its monotone repair). Reports the largest deviation (<= 5 ms is pure
rounding to centiseconds), texts that changed, negative durations and parser issues. ``--min-syl-cs 1`` shows
what the optional minimum duration costs (syllables pushed later).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from kugiri.config import DATA_DIR, KMBASE_DIR
from kugiri.data.ass import parse_ass
from kugiri.output.ass_writer import WriteOptions, repair_times, to_cs, write_ass


def main(argv: list[str] | None = None) -> int:
    from kugiri.align.common import load_result
    from kugiri.data.ref_offset import list_kids
    from kugiri.eval.run import load_reference
    from kugiri.output.time_song import to_out_lines

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-name")
    g.add_argument("--run-dir", type=Path)
    ap.add_argument("--runs-dir", type=Path, default=DATA_DIR / "runs")
    ap.add_argument("--kmbase", type=Path, default=KMBASE_DIR)
    ap.add_argument("--min-syl-cs", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    run = a.run_dir or a.runs_dir / a.run_name
    kids = list_kids(run)[: a.limit or None]
    devs, issues, n_text, neg, repaired = [], Counter(), 0, 0, 0
    with tempfile.TemporaryDirectory() as td:
        for kid in kids:
            lines, _ = load_reference(kid, a.kmbase)
            ol = to_out_lines(lines, load_result(run / f"{kid}.json"))
            p = Path(td) / f"{kid}.ass"
            write_ass(p, ol, WriteOptions(min_syl_cs=a.min_syl_cs))
            pa = parse_ass(p)
            issues.update(pa.issues)
            got = [(s.text, s.start_ms) for ln in pa.lines for s in ln.syllables if not s.is_gap]
            rep = repair_times(ol)
            raw = np.array([s.start_ms for ln in ol for s in ln.syllables], float)
            moved = np.array([st for r in rep for _, st, _, _ in r], float)
            repaired += int((np.abs(raw - moved) > 0.5).sum())
            # lines may overlap, and the parser sorts them by their start in the file
            want = [(t, int(round(st))) for r in sorted(rep, key=lambda r: to_cs(r[0][1])) for t, st, _, _ in r]
            if len(got) != len(want):
                n_text += len(want)
                continue
            n_text += sum(g[0] != w[0] for g, w in zip(got, want))
            devs.append(np.abs(np.array([g[1] for g in got], float) - np.array([w[1] for w in want], float)))
            neg += sum(s.end_ms < s.start_ms for ln in pa.lines for s in ln.syllables)
    d = np.concatenate(devs) if devs else np.zeros(0)
    print(f"{len(kids)} songs, {len(d)} syllables: max deviation {d.max() if len(d) else 0:.0f} ms, "
          f"> 5 ms: {int((d > 5).sum())}, songs with any > 5 ms: {sum(int(x.max() > 5) for x in devs)}, "
          f"changed texts {n_text}, negative durations {neg}, starts moved by the monotone repair {repaired}, "
          f"parser issues {dict(issues)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
