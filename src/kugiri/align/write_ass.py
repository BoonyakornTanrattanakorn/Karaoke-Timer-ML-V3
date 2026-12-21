"""Tiny writer: hypothesis -> KM-style karaoke ``.ass`` (``Comment: ... karaoke`` events with ``\\k``).

For human inspection in Aegisub. Not the Stage C writer. Line text/syllables come from the KM
lines (text only); every time comes from the hypothesis. Leading and trailing gap syllables are
dropped, inner gap syllables get the time between the neighbouring hypothesis syllables.
Flagged syllables get a ``{\\c&H0000FF&}`` ... ``{\\c}`` colour so low-confidence spots stand out.
"""

from __future__ import annotations

from pathlib import Path

from kugiri.durable import write_text_durable
from kugiri.align.common import AlignResult, snap_ends
from kugiri.types import Line

HEADER = """[Script Info]
ScriptType: v4.00+
WrapStyle: 0
PlayResX: 1920
PlayResY: 1080
; Hypothesis written by kugiri (not a KM file)

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def ass_time(ms: int) -> str:
    cs = max(0, int(round(ms / 10)))
    h, r = divmod(cs, 360000)
    m, r = divmod(r, 6000)
    s, c = divmod(r, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(lines: list[Line], res: AlignResult, snap: bool = True) -> str:
    ends = snap_ends(lines, res.hyps) if snap else [h.end_ms for h in res.hyps]
    by_key = {(h.line_id, h.syl_index): (h, e) for h, e in zip(res.hyps, ends)}
    out = [HEADER]
    for ln in lines:
        seq = [(si, s, by_key.get((ln.line_id, si))) for si, s in enumerate(ln.syllables)]
        while seq and seq[0][2] is None:
            seq.pop(0)
        while seq and seq[-1][2] is None:
            seq.pop()
        if not seq:
            continue
        t_start = seq[0][2][0].start_ms
        t_end = max(e for _, _, he in seq if he for e in [he[1]])
        # cumulative positions in cs (rounded absolute, so no drift)
        cs0 = int(round(t_start / 10))
        pos_cs, parts, prev_end = cs0, [], t_start
        for k, (si, s, he) in enumerate(seq):
            if he is None:  # inner gap: from the previous end to the next start
                nxt = next((x[2][0].start_ms for x in seq[k + 1 :] if x[2]), prev_end)
                a, b, txt, flag = prev_end, max(prev_end, nxt), "", False
            else:
                a, b, txt, flag = he[0].start_ms, he[1], _clean(s.text), he[0].flagged
            new = max(pos_cs, int(round(b / 10)))
            txt = f"{{\\c&H0000FF&}}{txt}{{\\c}}" if flag and txt else txt
            parts.append(f"{{\\k{new - pos_cs}}}{txt}")
            pos_cs, prev_end = new, max(prev_end, b)
        out.append(
            f"Comment: 0,{ass_time(t_start)},{ass_time(max(t_end, t_start))},Default,,0,0,0,karaoke,{''.join(parts)}\n"
        )
    return "".join(out)


def write_ass(path: str | Path, lines: list[Line], res: AlignResult, snap: bool = True) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_durable(p, build_ass(lines, res, snap))
