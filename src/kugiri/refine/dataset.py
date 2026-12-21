"""Boundaries of one song + the 5 ms windows the refiner sees.

A *boundary* is one thing the refiner moves:

* kind 0 ``onset``    start of a non-gap syllable (every unit),
* kind 1 ``end_gap``  end of a unit followed by a gap syllable (a real pause follows),
* kind 2 ``end_line`` end of the last unit of a line.

These are exactly the quantities the metrics score (ends of other units equal the next start).
Without the gap hint (``SongData.st.gap_hint`` False, see ``classes.py``) kind 1 is the "inner end":
there is one for EVERY non-final unit (gaps are invisible), but only those whose KM end is a real
offset (``b_ok``) have a usable target.
Stage A (NextFire global) gives a centre time for each; the window is ``2K+1`` bins of 5 ms
around it (``K = half_ms / 5``). Input channels of a window (``[C, L]``):

    mel (128 per audio source) | Stage A emission probabilities (V) | 4 bump channels | valid

bump channels: 0 other syllable onsets (Stage A), 1 other scored ends (Stage A), 2 this
boundary's own Stage A time, 3 the other edge of the same syllable (its end for an onset, its start
for an end). Plus a conditioning vector: boundary kind, token classes (``classes.py``) and a few
Stage A scalars (distances to own other edge / neighbours in s, CTC confidence, flagged).

A window is ``left`` bins before and ``right`` bins after its centre (``half_bins`` may be an int =
symmetric, or a ``(left, right)`` tuple): line ends use a longer window on the late side because
the reference is mostly later than the CTC end.

Training windows are centred at ``stage A time + jitter`` (the bumps keep marking the real Stage A
time), so the model cannot learn "the answer is the window centre" and sees Stage A errors of
every size. Evaluation / inference use jitter 0.
"""

from __future__ import annotations

import json
import math
import queue
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from kugiri.align.common import AlignResult, load_result
from kugiri.refine.classes import N_FIELDS, UnitStruct, unit_structure
from kugiri.types import Line

HOP_MS = 5
KIND_NAMES = ("onset", "end_gap", "end_line")
N_SCALARS = 6
N_BUMPS = 4
DEFAULT_HALF_MS = 320


def lr_bins(half_bins) -> tuple[int, int]:
    """int (symmetric) or (left, right) -> (left, right) bins."""
    if isinstance(half_bins, (tuple, list)):
        return int(half_bins[0]), int(half_bins[1])
    return int(half_bins), int(half_bins)
SCAL_CLIP_MS = 2000.0


@dataclass
class SongData:
    kid: str
    st: UnitStruct
    hyp_start: np.ndarray  # [n] float ms, current estimates (Stage A, or an earlier refinement pass)
    hyp_end: np.ndarray  # [n] raw token ends / refined ends
    conf: np.ndarray  # [n]
    flagged: np.ndarray  # [n] bool
    dur_ms: float
    feats: list[np.ndarray] = field(default_factory=list)  # per audio source [Tf, 128] (float16)
    emis: np.ndarray | None = None  # [Te, V] probabilities (float16)
    frame_ms: float = 20.0
    blank: int = 0
    has_ref: bool = True
    # streaming metadata (arrays stay empty/None when loaded via load_song_meta)
    feat_paths: list[Path] = field(default_factory=list)
    emis_path: Path | None = None
    n_vocab: int = 0
    n_mel: int = 0
    # boundary table (derived)
    b_unit: np.ndarray = field(default=None)  # type: ignore[assignment]
    b_kind: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.b_unit is None:
            units, kinds = [], []
            for k in range(len(self.st)):
                units.append(k)
                kinds.append(0)
                if self.st.end_kind[k] > 0:
                    units.append(k)
                    kinds.append(int(self.st.end_kind[k]))
            self.b_unit = np.array(units, dtype=np.int64)
            self.b_kind = np.array(kinds, dtype=np.int64)
        self._events()

    def _events(self) -> None:
        n = len(self.st)
        self._b_ok = np.where(self.b_kind == 0, True, self.st.real_end[self.b_unit]) if n else np.zeros(0, dtype=bool)
        self._on_order = np.argsort(self.hyp_start, kind="stable") if n else np.zeros(0, dtype=np.int64)
        self._on_sorted = self.hyp_start[self._on_order]
        sc = np.flatnonzero(self.st.end_kind > 0)
        o = np.argsort(self.hyp_end[sc], kind="stable") if len(sc) else np.zeros(0, dtype=np.int64)
        self._end_idx = sc[o]
        self._end_sorted = self.hyp_end[self._end_idx]

    def __len__(self) -> int:
        return len(self.b_unit)

    def with_times(self, start: np.ndarray, end: np.ndarray) -> "SongData":
        """Same song with other current estimates (second refinement pass)."""
        return replace(self, hyp_start=np.asarray(start, float), hyp_end=np.asarray(end, float))

    @property
    def b_ok(self) -> np.ndarray:
        """[n_boundaries] bool: the KM time of the boundary is a real boundary (usable as a target / score)."""
        return self._b_ok

    def center(self, b: int) -> float:
        k = self.b_unit[b]
        return float(self.hyp_start[k] if self.b_kind[b] == 0 else self.hyp_end[k])

    def target(self, b: int) -> float:
        k = self.b_unit[b]
        return float(self.st.ref_start[k] if self.b_kind[b] == 0 else self.st.ref_end[k])

    def centers(self) -> np.ndarray:
        return np.where(self.b_kind == 0, self.hyp_start[self.b_unit], self.hyp_end[self.b_unit])

    def targets(self) -> np.ndarray:
        return np.where(self.b_kind == 0, self.st.ref_start[self.b_unit], self.st.ref_end[self.b_unit]).astype(float)


def build_song(
    kid: str,
    lines: list[Line],
    res: AlignResult,
    *,
    dur_ms: float,
    feats: Sequence[np.ndarray] = (),
    emission_probs: np.ndarray | None = None,
    frame_ms: float = 20.0,
    blank: int = 0,
    has_ref: bool = True,
    gap_hint: bool = True,
) -> SongData:
    """Pure constructor (tests use it directly). ValueError if hypotheses and lines disagree."""
    st = unit_structure(lines, gap_hint)
    if len(st) != len(res.hyps):
        raise ValueError(f"{len(res.hyps)} hypotheses for {len(st)} non-gap syllables")
    return SongData(
        kid=kid, st=st,
        hyp_start=np.array([h.start_ms for h in res.hyps], dtype=float),
        hyp_end=np.array([h.end_ms for h in res.hyps], dtype=float),
        conf=np.array([h.conf for h in res.hyps], dtype=np.float32),
        flagged=np.array([h.flagged for h in res.hyps], dtype=bool),
        dur_ms=float(dur_ms), feats=list(feats), emis=emission_probs, frame_ms=float(frame_ms),
        blank=int(blank), has_ref=has_ref,
    )


def npy_shape(path: str | Path) -> tuple[int, ...]:
    """Read a ``.npy`` file's array shape from its header without reading data or keeping an mmap open."""
    with open(path, "rb") as f:
        major, minor = np.lib.format.read_magic(f)
        if (major, minor) == (1, 0):
            shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(f)
        elif (major, minor) == (2, 0):
            shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _fortran, _dtype = np.lib.format._read_array_header(f, (major, minor))
    return tuple(int(x) for x in shape)


def load_song_meta(
    kid: str,
    run_dir: Path,
    *,
    kmbase: Path | None = None,
    sources: Sequence[str] = ("mix",),
    feats_dir: Path | None = None,
    audio_dir: Path | None = None,
    vocals_dir: Path | None = None,
    lines_dur: tuple[list[Line], float] | None = None,
    gap_hint: bool = True,
) -> SongData:
    """Like ``load_song``, but holds NO emission or mel arrays — only structure, times, and file paths."""
    from kugiri.config import AUDIO_DIR, KMBASE_DIR, VOCALS_DIR
    from kugiri.eval.run import load_reference
    from kugiri.refine import features as F

    run_dir = Path(run_dir)
    lines, dur = lines_dur if lines_dur is not None else load_reference(kid, kmbase or KMBASE_DIR)
    jp = run_dir / f"{kid}.json"
    if not jp.exists():
        raise FileNotFoundError(f"no Stage A result {jp}")
    res = load_result(jp)
    if res.failed:
        raise ValueError(f"Stage A failed for {kid}: {res.error}")
    ep = run_dir / f"{kid}.emission.npy"
    vp = run_dir / f"{kid}.emission.vocab.json"
    if not ep.exists() or not vp.exists():
        raise FileNotFoundError(f"no saved emission for {kid} (run Stage A with --save-emissions)")
    meta = json.loads(vp.read_text(encoding="utf-8"))
    eshape = npy_shape(ep)
    if len(eshape) != 2:
        raise ValueError(f"expected 2D emission array for {kid}, got {eshape}")
    n_vocab = eshape[1]
    feat_paths: list[Path] = []
    n_mel = 0
    for src in sources:
        p = F.ensure_features(kid, src, feats_dir=feats_dir or F.FEATS_DIR, audio_dir=audio_dir or AUDIO_DIR,
                              vocals_dir=vocals_dir or VOCALS_DIR)
        if p is None:
            raise FileNotFoundError(f"no {src} audio for {kid}")
        fshape = npy_shape(p)
        if len(fshape) != 2:
            raise ValueError(f"expected 2D feature array for {kid}/{src}, got {fshape}")
        if n_mel and fshape[1] != n_mel:
            raise ValueError(f"mismatched feature width for {kid}/{src}: {fshape[1]} != {n_mel}")
        n_mel = fshape[1]
        feat_paths.append(Path(p))
    dur_ms = (res.audio_dur_s or dur) * 1000.0
    song = build_song(kid, lines, res, dur_ms=dur_ms, feats=[], emission_probs=None,
                      frame_ms=float(meta.get("frame_ms", 20.0)), blank=int(meta.get("blank", 0)), gap_hint=gap_hint)
    song.feat_paths = feat_paths
    song.emis_path = ep
    song.n_vocab = n_vocab
    song.n_mel = n_mel
    return song


def hydrate_song(song: SongData) -> SongData:
    """Load emission and feature files sequentially as whole arrays into RAM (no mmap random seeks)."""
    feats = song.feats
    if not feats and song.feat_paths:
        feats = [np.load(p) for p in song.feat_paths]
    emis = song.emis
    if emis is None and song.emis_path is not None:
        from kugiri.refine.probs import load_probs

        emis = load_probs(song.emis_path)
    if feats is song.feats and emis is song.emis:
        return song
    return replace(song, feats=feats, emis=emis)


def load_song(
    kid: str,
    run_dir: Path,
    *,
    kmbase: Path | None = None,
    sources: Sequence[str] = ("mix",),
    feats_dir: Path | None = None,
    audio_dir: Path | None = None,
    vocals_dir: Path | None = None,
    lines_dur: tuple[list[Line], float] | None = None,
    gap_hint: bool = True,
) -> SongData:
    """Stage A run output + reference + cached features -> SongData. Raises FileNotFoundError /
    ValueError when anything is missing (callers skip the song and say why)."""
    from kugiri.config import AUDIO_DIR, KMBASE_DIR, VOCALS_DIR
    from kugiri.eval.run import load_reference
    from kugiri.refine import features as F

    run_dir = Path(run_dir)
    lines, dur = lines_dur if lines_dur is not None else load_reference(kid, kmbase or KMBASE_DIR)
    jp = run_dir / f"{kid}.json"
    if not jp.exists():
        raise FileNotFoundError(f"no Stage A result {jp}")
    res = load_result(jp)
    if res.failed:  # whole-song fallback (even spacing): nothing local to refine / learn from
        raise ValueError(f"Stage A failed for {kid}: {res.error}")
    ep = run_dir / f"{kid}.emission.npy"
    vp = run_dir / f"{kid}.emission.vocab.json"
    if not ep.exists() or not vp.exists():
        raise FileNotFoundError(f"no saved emission for {kid} (run Stage A with --save-emissions)")
    meta = json.loads(vp.read_text(encoding="utf-8"))
    em = np.exp(np.load(ep)).astype(np.float16)
    feats = []
    for src in sources:
        p = F.ensure_features(kid, src, feats_dir=feats_dir or F.FEATS_DIR, audio_dir=audio_dir or AUDIO_DIR,
                              vocals_dir=vocals_dir or VOCALS_DIR)
        if p is None:
            raise FileNotFoundError(f"no {src} audio for {kid}")
        feats.append(np.load(p, mmap_mode="r"))
    dur_ms = (res.audio_dur_s or dur) * 1000.0
    return build_song(kid, lines, res, dur_ms=dur_ms, feats=feats, emission_probs=em,
                      frame_ms=float(meta.get("frame_ms", 20.0)), blank=int(meta.get("blank", 0)), gap_hint=gap_hint)


# --------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------


@dataclass
class Batch:
    sig: np.ndarray  # [B, C, L] float32
    cls: np.ndarray  # [B, N_FIELDS] int64
    kind: np.ndarray  # [B] int64
    scal: np.ndarray  # [B, N_SCALARS] float32
    center: np.ndarray  # [B] float64: window centre (ms, multiple of 5)
    own: np.ndarray  # [B] float64: this boundary's Stage A / current estimate (ms)
    target: np.ndarray  # [B] float64 ms (nan without reference)
    label: np.ndarray  # [B, L] float32 soft labels (zero rows where invalid)
    valid: np.ndarray  # [B] bool: target inside the window
    ref: list[tuple[int, int]] = field(default_factory=list)  # (item index, boundary) provenance


def n_signal_channels(n_sources: int, vocab: int, mel: int = 128) -> int:
    return mel * n_sources + vocab + N_BUMPS + 1


def _bump(ch: np.ndarray, pos: float) -> None:
    L = ch.shape[0]
    j0 = int(math.floor(pos)) - 2
    for j in range(max(0, j0), min(L, j0 + 6)):
        v = math.exp(-0.5 * (j - pos) ** 2)
        if v > ch[j]:
            ch[j] = v


def make_window(song: SongData, b: int, half_bins: int, *, shift_ms: float = 0.0, sigma_ms: float = 10.0,
                rng: np.random.Generator | None = None, augment: bool = False, vocab: int | None = None,
                own_ms: float | None = None):
    """One boundary -> (sig, cls, kind, scal, c5, label, valid, own_ms, target_ms).

    ``own_ms`` replaces this boundary's Stage A time (training perturbation: pretend Stage A was elsewhere).
    """
    K, Kr = lr_bins(half_bins)
    L = K + Kr + 1
    k = int(song.b_unit[b])
    kind = int(song.b_kind[b])
    own = song.center(b) if own_ms is None else float(own_ms)
    c5 = HOP_MS * round((own + shift_ms) / HOP_MS)
    t_ms = c5 + (np.arange(L) - K) * HOP_MS  # time of each bin

    parts = []
    fidx = (t_ms // HOP_MS).astype(np.int64)
    valid_t = None
    for f in song.feats:
        ok = (fidx >= 0) & (fidx < f.shape[0])
        x = np.full((L, f.shape[1]), -1.0, dtype=np.float32)
        if ok.any():
            x[ok] = f[fidx[ok]]
        parts.append(x.T)
        valid_t = ok if valid_t is None else valid_t
    n_mel_ch = sum(p.shape[0] for p in parts)
    if song.emis is not None:
        V = song.emis.shape[1]
        e = np.clip(np.rint(t_ms / song.frame_ms).astype(np.int64), -1, song.emis.shape[0])
        ok = (e >= 0) & (e < song.emis.shape[0])
        em = np.zeros((L, V), dtype=np.float32)
        em[~ok, min(song.blank, V - 1)] = 1.0
        if ok.any():
            em[ok] = song.emis[e[ok]]
        parts.append(em.T)
    elif vocab:
        em = np.zeros((L, vocab), dtype=np.float32)
        em[:, 0] = 1.0
        parts.append(em.T)
    bumps = np.zeros((N_BUMPS, L), dtype=np.float32)
    lo = np.searchsorted(song._on_sorted, c5 - K * HOP_MS - 15)
    hi = np.searchsorted(song._on_sorted, c5 + Kr * HOP_MS + 15, side="right")
    for q in range(lo, hi):
        if song._on_order[q] != k:
            _bump(bumps[0], (song._on_sorted[q] - c5) / HOP_MS + K)
    lo = np.searchsorted(song._end_sorted, c5 - K * HOP_MS - 15)
    hi = np.searchsorted(song._end_sorted, c5 + Kr * HOP_MS + 15, side="right")
    for q in range(lo, hi):
        if song._end_idx[q] != k:
            _bump(bumps[1], (song._end_sorted[q] - c5) / HOP_MS + K)
    other = song.hyp_end[k] if kind == 0 else song.hyp_start[k]
    _bump(bumps[2], (own - c5) / HOP_MS + K)
    _bump(bumps[3], (other - c5) / HOP_MS + K)
    parts.append(bumps)
    vmask = ((t_ms >= 0) & (t_ms <= song.dur_ms)).astype(np.float32)[None]
    parts.append(vmask)
    sig = np.concatenate(parts, axis=0)

    if augment and rng is not None and n_mel_ch:
        sig[:n_mel_ch] += np.float32(rng.normal(0.0, 0.1))
        if rng.random() < 0.5:  # mask a mel band in every view
            w = int(rng.integers(2, 9))
            for base in range(0, n_mel_ch, 64):
                a = base + int(rng.integers(0, 64 - w))
                sig[a:a + w] = -1.0

    def rel(t: float | None, none: float) -> float:
        return none if t is None else float(np.clip(t - c5, -SCAL_CLIP_MS, SCAL_CLIP_MS)) / 1000.0

    prev_s = song.hyp_start[k - 1] if k > 0 else None
    next_s = song.hyp_start[k + 1] if k + 1 < len(song.st) else None
    s_own = own if kind == 0 else song.hyp_start[k]
    e_own = own if kind > 0 else song.hyp_end[k]
    scal = np.array([rel(s_own, 0.0), rel(e_own, 0.0), rel(prev_s, -2.0), rel(next_s, 2.0),
                     float(song.conf[k]), float(song.flagged[k])], dtype=np.float32)

    tgt = song.target(b) if song.has_ref else float("nan")
    label = np.zeros(L, dtype=np.float32)
    valid = False
    if song.has_ref and song.b_ok[b]:
        pos = (tgt - c5) / HOP_MS + K
        if 0.0 <= pos <= L - 1.0:
            sd = max(sigma_ms / HOP_MS, 0.5)
            label = np.exp(-0.5 * ((np.arange(L) - pos) / sd) ** 2).astype(np.float32)
            label /= label.sum()
            valid = True
    return sig, song.st.cls[k], kind, scal, float(c5), label, valid, own, tgt


def make_batch(items: Sequence[tuple[SongData, int]], half_bins: int, *, jitter_ms: float = 0.0,
               sigma_ms: float = 10.0, rng: np.random.Generator | None = None, augment: bool = False,
               vocab: int | None = None, perturb_p: float = 0.0, perturb_ms: float = 60.0) -> Batch:
    sigs, cls, kinds, scal, cen, own, tgt, lab, val = [], [], [], [], [], [], [], [], []
    for song, b in items:
        shift, own_ms = 0.0, None
        if perturb_p > 0 and rng is not None and song.has_ref and rng.random() < perturb_p:
            # pretend Stage A put this boundary at reference + noise (widens the error modes seen in training)
            own_ms = song.target(b) + float(rng.normal(0.0, perturb_ms))
        base = song.center(b) if own_ms is None else own_ms
        if jitter_ms > 0 and rng is not None:
            shift = float(rng.uniform(-jitter_ms, jitter_ms))
            # keep the reference inside the window: otherwise fall back to the unshifted window
            if song.has_ref:  # (inside the window's usable part, 3 bins from either edge)
                lb, rb = lr_bins(half_bins)
                rel = song.target(b) - (base + shift)
                if rel < -(lb - 3) * HOP_MS or rel > (rb - 3) * HOP_MS:
                    shift = 0.0
        w = make_window(song, b, half_bins, shift_ms=shift, sigma_ms=sigma_ms, rng=rng, augment=augment, vocab=vocab,
                        own_ms=own_ms)
        sigs.append(w[0]); cls.append(w[1]); kinds.append(w[2]); scal.append(w[3]); cen.append(w[4])
        lab.append(w[5]); val.append(w[6]); own.append(w[7]); tgt.append(w[8])
    return Batch(np.stack(sigs), np.stack(cls).astype(np.int64), np.array(kinds, dtype=np.int64),
                 np.stack(scal), np.array(cen), np.array(own), np.array(tgt), np.stack(lab), np.array(val, dtype=bool))


def all_items(songs: Sequence[SongData], kinds: Sequence[int] | None = None, only_ok: bool = False
              ) -> list[tuple[int, int]]:
    """(song index, boundary) pairs, optionally restricted to boundary kinds and to usable targets."""
    out = []
    for i, s in enumerate(songs):
        ok = s.b_ok if only_ok else None
        for b in range(len(s)):
            if kinds is not None and int(s.b_kind[b]) not in kinds:
                continue
            if ok is not None and not ok[b]:
                continue
            out.append((i, b))
    return out


def iter_batches(songs: Sequence[SongData], items: Sequence[tuple[int, int]], batch_size: int, half_bins: int, *,
                 shuffle: bool = False, seed: int = 0, jitter_ms: float = 0.0, sigma_ms: float = 10.0,
                 augment: bool = False, prefetch: int = 4, vocab: int | None = None, perturb_p: float = 0.0,
                 perturb_ms: float = 60.0) -> Iterator[Batch]:
    """Yield batches; building runs in a background thread so the GPU is not starved."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(items))
    if shuffle:
        rng.shuffle(order)
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if prefetch <= 0:
        for ch in chunks:
            yield _build(songs, items, ch, half_bins, jitter_ms, sigma_ms, rng, augment, vocab, perturb_p, perturb_ms)
        return
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()

    def work() -> None:
        try:
            for ch in chunks:
                if stop.is_set():
                    return
                q.put(_build(songs, items, ch, half_bins, jitter_ms, sigma_ms, rng, augment, vocab, perturb_p, perturb_ms))
            q.put(None)
        except BaseException as e:  # surface errors in the consumer
            q.put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            x = q.get()
            if x is None:
                break
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break


def _build(songs, items, ch, half_bins, jitter_ms, sigma_ms, rng, augment, vocab, perturb_p=0.0, perturb_ms=60.0) -> Batch:
    sel = [(songs[items[i][0]], items[i][1]) for i in ch]
    b = make_batch(sel, half_bins, jitter_ms=jitter_ms, sigma_ms=sigma_ms, rng=rng, augment=augment, vocab=vocab,
                   perturb_p=perturb_p, perturb_ms=perturb_ms)
    b.ref = [items[i] for i in ch]
    return b


def coverage(songs: Sequence[SongData], half_ms: float, right_ms: float | None = None) -> dict[str, float]:
    """Fraction of boundaries whose reference lies inside the window of the Stage A time
    (``half_ms`` each side, or ``half_ms`` early / ``right_ms`` late), minus 3 bins of margin."""
    right = half_ms if right_ms is None else right_ms
    out: dict[str, float] = {}
    for kd, name in enumerate(KIND_NAMES):
        e = np.concatenate([(s.targets() - s.centers())[(s.b_kind == kd) & s.b_ok] for s in songs if s.has_ref]
                           or [np.zeros(0)])
        out[name] = float(np.mean((e >= -(half_ms - 3 * HOP_MS)) & (e <= right - 3 * HOP_MS))) if e.size else float("nan")
    return out
