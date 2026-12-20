"""Survey the romaji/kana -> mora converter over the Japanese Karaoke Mugen karas.

    uv run python scripts/mora_survey.py                 # all JA karas (~25k, a few minutes)
    uv run python scripts/mora_survey.py --sample 2000   # random sample while iterating

Reports: % syllables converted ok / english / failed, top failing syllable strings, token
frequencies (rare / unused tokens), and the conversion rate on the "kana karas" (karas where
>= 20 % of syllables contain kana or kanji).

Lyrics files come from data/manifest/catalogue.parquet (`lyrics_filename`) and are parsed with
kugiri.data.ass.parse_ass. Kana/kanji in non-karaoke text lines (ParsedAss.extra_text_lines)
are only counted separately, not part of the conversion rates.
"""

from __future__ import annotations

import argparse
import re
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kugiri.data.mora import MORA_VOCAB, MoraStats  # noqa: E402
from kugiri.data.ass import parse_ass  # noqa: E402

KANA_KARA_THRESHOLD = 0.05  # karas with >= 5 % kana/kanji syllables count as "kana karas"


def process_chunk(fnames: list[str]) -> tuple[MoraStats, MoraStats, int, int, int, int]:
    base = ROOT / "data" / "karaokebase"
    allst, kanast = MoraStats(), MoraStats()
    n_kana_karas = n_files = n_any_cjk = n_extra_cjk = 0
    cjk = re.compile(r"[\u3041-\u30ff\u4e00-\u9fff]")
    for fn in fnames:
        try:
            parsed = parse_ass(base / "lyrics" / fn)
        except Exception:
            continue
        n_files += 1
        fs = MoraStats()
        for line in parsed.lines:
            fs.add_line(line)
        if any(cjk.search(t[3]) for t in parsed.extra_text_lines):
            n_extra_cjk += 1
        allst.merge(fs)
        if fs.n_cjk_syllables:
            n_any_cjk += 1
        if fs.n_syllables and fs.n_cjk_syllables / fs.n_syllables >= KANA_KARA_THRESHOLD:
            kanast.merge(fs)
            n_kana_karas += 1
    return allst, kanast, n_kana_karas, n_files, n_any_cjk, n_extra_cjk


def pct(a: float, b: float) -> str:
    return f"{100 * a / max(b, 1):6.2f}%"


def report(st: MoraStats, kst: MoraStats, n_kana: int, n_files: int, n_any_cjk: int, n_extra: int, secs: float) -> str:
    out: list[str] = []
    w = out.append
    n = st.n_syllables
    w(f"karas read: {n_files}   non-gap syllables: {n}   ({secs:.0f}s)")
    w("")
    w("== conversion result per syllable ==")
    for k in ("romaji", "kana", "english", "english_inferred", "empty", "kanji", "fail"):
        w(f"  {k:18s}{st.kinds[k]:>10d} {pct(st.kinds[k], n)}")
    w(f"  ok (romaji+kana+english+empty): {pct(st.n_ok, n)}")
    w(f"  english total:                  {pct(st.n_english, n)}")
    w("")
    w("== flags (syllables) ==")
    for k, v in st.flags.most_common():
        w(f"  {k:18s}{v:>10d} {pct(v, n)}")
    w("")
    w("== top 50 failing syllable strings ==")
    for s, v in st.failures.most_common(50):
        w(f"  {v:>8d}  {s!r}")
    w("")
    w("== top 30 lowercase/Title strings inferred as English (not parseable as romaji) ==")
    for s, v in st.inferred_english.most_common(30):
        w(f"  {v:>8d}  {s!r}")
    w("")
    w(f"== token frequency (vocab size {len(MORA_VOCAB)}, tokens used {len(st.tokens)}) ==")
    tot = sum(st.tokens.values())
    w(f"  total mora tokens: {tot}")
    rare = [(t, st.tokens[t]) for t in MORA_VOCAB if st.tokens[t] < 50]
    w(f"  tokens with < 50 occurrences ({len(rare)}): " + ", ".join(f"{t}={c}" for t, c in rare))
    w("  top 20: " + ", ".join(f"{t}={c}" for t, c in st.tokens.most_common(20)))
    w("  all: " + ", ".join(f"{t}={st.tokens[t]}" for t in MORA_VOCAB))
    w("")
    w(f"== kana/kanji karas (>= {KANA_KARA_THRESHOLD:.0%} of syllables contain kana/kanji): {n_kana} karas "
      f"({n_any_cjk} karas have at least one kana/kanji syllable; "
      f"{n_extra} karas have kana/kanji only/also in non-karaoke text lines, not counted here) ==")
    kn = kst.n_syllables
    w(f"  syllables: {kn}   ok overall: {pct(kst.n_ok, kn)}   english: {pct(kst.n_english, kn)}")
    w(f"  syllables containing kana/kanji: {kst.n_cjk_syllables}   ok: {pct(kst.n_cjk_ok, kst.n_cjk_syllables)}")
    for k in ("kana", "kanji", "fail", "romaji"):
        w(f"  {k:18s}{kst.kinds[k]:>10d} {pct(kst.kinds[k], kn)}")
    w("  top 30 failing kana/kanji-containing syllables:")
    for s, v in kst.cjk_failures.most_common(30):
        w(f"    {v:>8d}  {s!r}")
    w(f"  kana-only syllables fail rate excluding kanji: "
      f"{pct(kst.kinds['fail'], kst.kinds['fail'] + kst.kinds['kana'])} (kind=fail vs kind=kana)")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="random sample of N karas (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="", help="also write the report to this file")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    cat = pq.read_table(ROOT / "data" / "manifest" / "catalogue.parquet",
                        columns=["lyrics_filename"]).column("lyrics_filename").to_pylist()
    ja = [f for f in cat if f]
    if args.sample:
        random.Random(args.seed).shuffle(ja)
        ja = ja[:args.sample]
    chunks = [ja[i:i + 200] for i in range(0, len(ja), 200)]
    t0 = time.time()
    st, kst = MoraStats(), MoraStats()
    n_kana = n_files = n_any = n_extra = 0
    with Pool(args.workers) as pool:
        for a, k, nk, nf, na, ne in pool.imap_unordered(process_chunk, chunks):
            st.merge(a)
            kst.merge(k)
            n_kana += nk
            n_files += nf
            n_any += na
            n_extra += ne
    text = report(st, kst, n_kana, n_files, n_any, n_extra, time.time() - t0)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
