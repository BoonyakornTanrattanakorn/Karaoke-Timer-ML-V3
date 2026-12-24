"""Songs and training chunks for the joint text + audio boundary model.

One song = 8-bit audio features (``mel`` 10 ms, ``em`` and ``ssl`` 20 ms) + one row per sung syllable ("unit"):
its sounds, where Stage A put it, and the reference times. A chunk is ``CHUNK`` frames of 10 ms with every
unit that Stage A placed inside it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from uika.config import DATA_DIR, KMBASE_DIR

FRAME_MS = 10.0
CHUNK = 2560  # frames: 25.6 s, a multiple of 2 (20 ms features)
MAX_UNITS = 224
MAX_TOK = 6  # sounds per syllable kept
N_SCAL = 8


def token_table() -> dict[str, int]:
    """Sound -> id: 0 = none, 1 = unknown, the phonetic mora, then letters for English syllables."""
    from uika.data.mora import MORA_VOCAB

    names = ["<pad>", "<unk>", *MORA_VOCAB, *("_" + c for c in "abcdefghijklmnopqrstuvwxyz'")]
    return {n: i for i, n in enumerate(names)}


def syllable_tokens(lines, table: dict[str, int]) -> np.ndarray:
    """``[n_units, MAX_TOK]`` ids of the non-gap syllables, in the order of ``unit_structure``."""
    from uika.align.nextfire import syllable_letters
    from uika.data.mora import line_to_mora

    out = []
    for ln in lines:
        try:
            groups = {g.syllable_index: g for g in line_to_mora(ln)}
        except Exception:
            groups = {}
        for si, s in enumerate(ln.syllables):
            if s.is_gap:
                continue
            g = groups.get(si)
            if g is not None and g.ok and g.mora and g.english is None:
                ids = [table.get(m, 1) for m in g.mora]
            else:
                ids = [table["_" + c] for c in syllable_letters(s.text, g) if "_" + c in table] or [1]
            if len(ids) > MAX_TOK:  # keep both ends: they decide the boundaries
                ids = ids[: MAX_TOK // 2] + ids[-(MAX_TOK - MAX_TOK // 2):]
            out.append(ids + [0] * (MAX_TOK - len(ids)))
    return np.array(out, dtype=np.int64).reshape(-1, MAX_TOK)


@dataclass
class Song:
    kid: str
    mel: np.ndarray  # [T, 256] uint8
    em: np.ndarray  # [T/2, V] uint8
    ssl: np.ndarray | None  # [T/2, S] uint8
    tok: np.ndarray  # [n, MAX_TOK]
    hyp_s: np.ndarray  # [n] ms
    hyp_e: np.ndarray
    conf: np.ndarray
    flag: np.ndarray
    line: np.ndarray  # line number of each unit
    syl: np.ndarray
    ref_s: np.ndarray
    ref_e: np.ndarray
    end_ok: np.ndarray  # the reference end is a real one (pause after it, or line end)
    dur_ms: float

    def __len__(self) -> int:
        return len(self.hyp_s)

    @property
    def frames(self) -> int:
        return self.mel.shape[0]

    @property
    def last(self) -> np.ndarray:
        return np.append(self.line[1:] != self.line[:-1], True) if len(self) else np.zeros(0, bool)


def pack_mel(f: np.ndarray) -> np.ndarray:
    """5 ms log-mel ``[2T, 128]`` (values in -2 .. ~1.5) -> 10 ms uint8 ``[T, 256]``."""
    f = f[: len(f) // 2 * 2]
    return np.clip(np.rint((f.astype(np.float32) + 2.0) * 64.0), 0, 255).astype(np.uint8).reshape(len(f) // 2, -1)


def pack_em(logp: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(-logp * 20.0), 0, 255).astype(np.uint8)


def load_song(kid: str, run_dir: Path, *, ssl_dir: Path | None = None, kmbase: Path = KMBASE_DIR,
              table: dict[str, int] | None = None, realign: bool = True) -> Song:
    """Everything of one song from the Stage A run, the feature caches and the reference file. ``realign``:
    decode the saved Stage A probabilities again with the current aligner instead of using the stored times."""
    from uika.align.common import load_result
    from uika.eval.run import load_reference
    from uika.refine.classes import unit_structure
    from uika.refine.features import feat_path

    lines, dur = load_reference(kid, kmbase)
    res = load_result(Path(run_dir) / f"{kid}.json")
    if res.failed:
        raise ValueError(f"Stage A failed: {res.error}")
    st = unit_structure(lines, gap_hint=False)
    if len(st) != len(res.hyps) or not len(st):
        raise ValueError(f"{len(res.hyps)} hypotheses for {len(st)} syllables")
    mel = pack_mel(np.load(feat_path(kid)))
    logp = np.load(Path(run_dir) / f"{kid}.emission.npy")
    if realign:
        from uika.align.robust import align_lines_robust

        v = json.loads((Path(run_dir) / f"{kid}.emission.vocab.json").read_text(encoding="utf-8"))
        res = align_lines_robust(lines, logp, v["vocab"], v["blank"], audio_dur_s=res.audio_dur_s or dur)
        if res.failed:
            raise ValueError(f"Stage A failed: {res.error}")
    em = pack_em(logp)
    ssl = np.load(Path(ssl_dir) / f"{kid}.npy") if ssl_dir else None
    return make_song(kid, lines, res, mel, em, ssl, table or token_table(), st, (res.audio_dur_s or dur) * 1000.0)


def fit_frames(a: np.ndarray, n: int, fill: int) -> np.ndarray:
    if len(a) >= n:
        return a[:n]
    return np.concatenate([a, np.full((n - len(a), a.shape[1]), fill, a.dtype)])


def make_song(kid, lines, res, mel, em, ssl, table, st, dur_ms) -> Song:
    n2 = (len(mel) + 1) // 2
    h = res.hyps
    f32 = np.float32
    return Song(
        kid, fit_frames(mel, 2 * n2, 0), fit_frames(em, n2, 255), None if ssl is None else fit_frames(ssl, n2, 128),
        syllable_tokens(lines, table).astype(np.int16), np.array([x.start_ms for x in h], f32),
        np.array([x.end_ms for x in h], f32), np.array([x.conf for x in h], f32), np.array([x.flagged for x in h], bool),
        st.line_pos.astype(np.int32), st.syl_index.astype(np.int32), st.ref_start.astype(f32), st.ref_end.astype(f32),
        st.real_end.astype(bool), float(dur_ms))


@dataclass
class Chunk:
    song: Song
    f0: int  # first frame
    units: np.ndarray  # indices into the song's units


def scalars(hyp_s: np.ndarray, hyp_e: np.ndarray, conf: np.ndarray, flag: np.ndarray, line: np.ndarray) -> np.ndarray:
    """What Stage A says about each unit, for the text side."""
    n = len(hyp_s)
    gap_p = np.zeros(n, np.float32)
    gap_n = np.zeros(n, np.float32)
    if n > 1:
        d = np.clip((hyp_s[1:] - hyp_s[:-1]) / 1000.0, -2, 2)
        gap_p[1:], gap_n[:-1] = d, d
    new = np.ones(n, np.float32)
    new[1:] = line[1:] != line[:-1]
    end = np.ones(n, np.float32)
    end[:-1] = new[1:]
    return np.stack([np.clip((hyp_e - hyp_s) / 1000.0, 0, 3), gap_p, gap_n, conf, flag.astype(np.float32), new, end,
                     np.ones(n, np.float32)], axis=1)


@dataclass
class Perturb:
    """Training only: make Stage A's mistakes more frequent and more varied than they are."""

    line_p: float = 0.08
    line_ms: float = 1500.0
    unit_p: float = 0.3
    unit_ms: float = 50.0


def perturbed(s: Song, rng: np.random.Generator, p: Perturb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage A times and confidence with whole lines moved and single syllables shaken."""
    st, en, cf = s.hyp_s.copy(), s.hyp_e.copy(), s.conf.copy()
    m = rng.random(len(s)) < p.unit_p
    d = rng.normal(0, p.unit_ms, len(s)).astype(np.float32) * m
    st += d
    en = np.maximum(en + rng.normal(0, 2 * p.unit_ms, len(s)).astype(np.float32) * m, st)
    nl = int(s.line.max()) + 1
    mv = rng.random(nl) < p.line_p
    shift = (rng.normal(0, p.line_ms, nl) * mv).astype(np.float32)[s.line]
    hit = mv[s.line]
    st, en = np.maximum(st + shift, 0), np.maximum(en + shift, 0)
    cf = np.where(hit, cf * rng.random(nl).astype(np.float32)[s.line], cf)
    return st, en, cf


def collate(items: list[tuple], use_ssl: bool, chunk: int | None = None) -> dict[str, np.ndarray]:
    """``items``: (song, f0, unit indices, hyp_s, hyp_e, conf) -> padded batch arrays (8-bit audio)."""
    chunk = chunk or CHUNK
    B = len(items)
    U = max(8, max(len(it[2]) for it in items))
    s0 = items[0][0]
    mel = np.zeros((B, chunk, s0.mel.shape[1]), np.uint8)
    em = np.full((B, chunk // 2, s0.em.shape[1]), 255, np.uint8)
    out = {"mel": mel, "em": em}
    if use_ssl:
        ssl = out["ssl"] = np.full((B, chunk // 2, s0.ssl.shape[1]), 128, np.uint8)
    tok = np.zeros((B, U, MAX_TOK), np.int64)
    pos = np.zeros((B, U, 2), np.float32)  # Stage A start / end in frames from the chunk start
    ref = np.zeros((B, U, 2), np.float32)
    ok = np.zeros((B, U, 2), bool)
    scal = np.zeros((B, U, N_SCAL), np.float32)
    mask = np.zeros((B, U), bool)
    alen = np.zeros(B, np.int64)
    for b, (s, f0, u, hs, he, cf) in enumerate(items):
        n = min(chunk, s.frames - f0)
        alen[b] = n
        mel[b, :n] = s.mel[f0:f0 + n]
        em[b, : n // 2] = s.em[f0 // 2 : (f0 + n) // 2]
        if use_ssl:
            ssl[b, : n // 2] = s.ssl[f0 // 2 : (f0 + n) // 2]
        k = len(u)
        mask[b, :k] = True
        tok[b, :k] = s.tok[u]
        pos[b, :k, 0], pos[b, :k, 1] = hs[u] / FRAME_MS - f0, he[u] / FRAME_MS - f0
        ref[b, :k, 0], ref[b, :k, 1] = s.ref_s[u] / FRAME_MS - f0, s.ref_e[u] / FRAME_MS - f0
        ok[b, :k, 0], ok[b, :k, 1] = True, s.end_ok[u]
        ok[b, :k] &= (ref[b, :k] >= 0) & (ref[b, :k] <= n - 1)
        scal[b, :k] = scalars(hs, he, cf, s.flag, s.line)[u]
    out.update(tok=tok, pos=pos, ref=ref, ok=ok, scal=scal, mask=mask, alen=alen)
    return out


def train_item(s: Song, rng: np.random.Generator, pert: Perturb | None) -> tuple:
    hs, he, cf = perturbed(s, rng, pert) if pert else (s.hyp_s, s.hyp_e, s.conf)
    lo, hi = float(hs.min()) / FRAME_MS, float(hs.max()) / FRAME_MS
    a = max(0.0, lo - CHUNK * 0.5)
    b = max(a, min(hi - CHUNK * 0.5, s.frames - CHUNK))
    f0 = int(rng.uniform(a, b + 1)) // 2 * 2
    u = np.flatnonzero((hs >= f0 * FRAME_MS) & (hs < (f0 + CHUNK) * FRAME_MS))
    if len(u) > MAX_UNITS:
        k = int(rng.integers(0, len(u) - MAX_UNITS + 1))
        u = u[k:k + MAX_UNITS]
    if len(u) == 0:
        return train_item(s, rng, None) if pert else (s, f0, np.arange(min(1, len(s))), hs, he, cf)
    return s, f0, u, hs, he, cf


LINE_MARGIN = 100  # frames of audio wanted on both sides of a line that is read off in one chunk


def infer_items(s: Song, hop: int | None = None, chunk: int | None = None) -> list[tuple[tuple, np.ndarray]]:
    """Overlapping chunks covering the song. A line is read off as a whole in the chunk where it is most
    central; one that does not fit (very long, or torn apart by Stage A) syllable by syllable.
    Returns (item, positions within the item's units that belong to it)."""
    chunk = chunk or CHUNK
    hop = hop or chunk // 2
    most = MAX_UNITS * chunk // CHUNK
    n = max(1, int(np.ceil(max(0, s.frames - chunk) / hop)) + 1)
    f0s = [min(i * hop, max(0, s.frames - chunk) // 2 * 2) for i in range(n)]
    f0s = sorted(set(f // 2 * 2 for f in f0s))
    h = np.clip(s.hyp_s / FRAME_MS, 0, s.frames - 1)
    mid = np.array(f0s) + chunk / 2
    own = np.abs(h[:, None] - mid[None]).argmin(1)
    for ln in np.unique(s.line):
        m = s.line == ln
        a, b = h[m].min(), h[m].max()
        i = int(np.abs((a + b) / 2 - mid).argmin())
        if (i == 0 or a >= f0s[i] + LINE_MARGIN) and (i == len(mid) - 1 or b < f0s[i] + chunk - LINE_MARGIN):
            own[m] = i
    out = []
    for i, f0 in enumerate(f0s):
        if not (own == i).any():
            continue
        u = np.flatnonzero((h >= f0) & (h < f0 + chunk))
        if len(u) > most:  # keep the ones read off here
            c = np.flatnonzero(own[u] == i)
            k = min(max(0, (c[0] + c[-1]) // 2 - most // 2), len(u) - most)
            u = u[k:k + most]
        mine = np.flatnonzero(own[u] == i)
        out.append(((s, f0, u, s.hyp_s, s.hyp_e, s.conf), mine))
    return out
