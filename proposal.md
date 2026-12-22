# Proposal: Kugiri (区切り) — coarse-to-fine mora alignment for Japanese karaoke

*Kugiri* = "division / boundary": the system finds the boundary between sung mora.

## 1. Summary

Input: song + lyrics (romaji, or kana/kanji/English mixed). Output: Aegisub `.ass` with per-mora
`\k` timing that needs less manual fixing than the current best (yohane +
`NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn`). New codebase; V1 (BiLSTM boundaries) and V2
(CTC fine-tune on romaji clips) in `..` are reference only.

Core bet: one 20 ms model doing everything is the wrong shape. The same NextFire model goes
**73.6% → 86.8%** (both ends ≤ 100 ms, zet-wu) from separation + post-processing alone, and
karatimer gains ~8 pp at ≤ 50 ms with a second onset-refining model. So V3 is coarse-to-fine:

1. **Stage A** global aligner — every mora in the right place, robust to music.
2. **Stage B** high-resolution refiner — each boundary where a karaoke timer would put it.
3. **Stage C** writer — `\k` conventions, line ends, low-confidence review markers.

### 1a. Outcome goal: "perfect to the human eye"

- **Perception is asymmetric** (ITU-R BT.1359): sound-before-picture is noticed at ~45 ms,
  picture-before-sound at ~125 ms. A late wipe is noticed; a slightly early one isn't.
- **Human timers disagree** by tens of ms, so the real ceiling is human-vs-human agreement.

| Tier | Target (mora onsets; `km-test` + zet-wu JA) |
|---|---|
| T1 Perceptually clean | ≥ 95% within **−100 ms early / +45 ms late**; ≥ 99.5% within 200 ms; **no unflagged error > 500 ms** per song |
| T2 Human-level | Model-vs-label error (MAE, P95) ≤ human-vs-human error, measured on **songs KM has timed more than once** (§4) |
| T3 Product (proxy) | "Mora needing a fix" per song (> 100 ms off, or flagged) cut ≥ 80% vs yohane. Viewer A/B test optional, at the end |

Line ends (last mora / held notes): P95 ≤ 150 ms.

Design consequences: penalise late more than early (Stage B loss, Stage C bias); track worst-case
and > 200 ms counts per song, not just means; cases that can't be perfect (lyrics ≠ sung, heavy
melisma, backing vocals, inaudible) are flagged — ≥ 90% caught by review markers.

Checkpoint: ≥ 90% both-ends ≤ 100 ms on zet-wu JA (beats every published pipeline). Stretch: same
from raw kanji lyrics (yohane: 0/20 songs).

## 2. Gaps addressed

| # | Gap in V1/V2 | V3 fix |
|---|---|---|
| G1 | Frame labels with letters evenly split inside a syllable, decoded by CTC Viterbi (train/inference mismatch) | Mora CTC (same objective as decoding) + boundary head |
| G2 | a–z vocab loses っ, long vowels, ん, English words | Phonetic mora vocab (§4) + `<eng>` spans; reading lattice for kanji input |
| G3 | Selected by frame accuracy; no ms-level eval | Boundary benchmark (50/100/200 ms, MAE, P95, line ends) |
| G4 | `\k` end = next start, not real offset; uneven timer quality | Onset-weighted loss; offsets supervised only at real gaps; quality weights; self-training |
| G5 | Train audio ≠ inference audio; no augmentation; > 5 min songs dropped | Mixed {full mix, separated} audio; augmentation; chunking |
| G6 | 20 ms resolution | Stage B at 5–10 ms on local windows |
| G7 | No post-processing | Learned refiner + rule-based writer |
| G8 | No confidence | Per-mora confidence → review markers |
| G9 | Duets masked out | Phase 6 |

## 3. Architecture

```
 lyrics ──► Reading front-end ──► mora lattice ─┐     song ──► separation (RoFormer, keep mix) ─┐
                                                ▼                                               ▼
           STAGE A  global aligner, 20 ms: SSL encoder (300M) + mora CTC head + onset/offset/voiced
                    head; Viterbi over lattice + line priors → mora spans, reading, confidence
                                                ▼
           STAGE B  refiner, 5 ms: ±300 ms window per boundary; 44.1 kHz multi-res STFT (vocals +
                    mix), Stage A features, F0/voicing, neighbour mora; small CNN/conformer (5–20M)
                                                ▼
           STAGE C  writer: \k conventions, monotonic/min-duration, KM line layout, review markers
                                                ▼
                                            song.ass
```

- **A** solves the global problem (which mora where, which reading) → big pretrained encoder.
- **B** solves the local problem → small, trains on the local 3070 Ti, sees what the 20 ms
  encoder can't, learns timer conventions (lead-in, consonant vs vowel onset, sustain end).
- **C** keeps pure formatting out of the models. Each stage is evaluated and swappable
  (NextFire as Stage A + our B/C is already a product).

**Input representation.** Timers read the spectrogram (fricatives = high noise, plosives =
vertical burst, nasals = low energy, vowels = harmonic stacks). Stage B reads the same picture
at higher fidelity:

| | Stage A | Stage B |
|---|---|---|
| Input | 16 kHz waveform (SSL front-end); ablate `w2v-bert-2.0` (log-mel) | log-mel/STFT from **44.1 kHz** |
| Band / step | 0–8 kHz / 20 ms | **0–16 kHz** (s/sh/ts live at 4–10 kHz) / **5 ms** |
| Extras | — | multi-res STFT, spectral flux, F0+voicing, vocals and mix |

Spectrogram everywhere is not an option: the SSL encoders' 100k+ h pretraining is what makes
Stage A robust to music. Their precision limit is resolution, which Stage B fixes.

## 4. Data

**Source:** Karaoke Mugen base (`kara.json` + `.ass`, public git) and media from
`kara.moe/downloads`. Japanese = lang tag `4dcf9614-7914-42aa-99f4-dbce2e059133`.

**Fact that shapes the pipeline:** almost all JA karas are **romaji-only**; only a few hundred
carry kana/kanji lines.

1. **Fetch:** metadata + `.ass`; exact media size known up front from `kara.json` `filesize`.
   Resumable downloader, no re-fetch, honours 429/503. MP4s (88% of the bytes) fetch only
   their audio track via multi-range requests (bit-exact, ~3-15% of the file); other
   containers download whole. Extract mono FLAC, then delete the source.
2. **Parse `.ass`:** lines → `{text, start, end, line_id, style/actor}`; syllables from `\k`,
   `\kf`, `\ko`, `\K`; comment lines with original text; multiple styles.
3. **Phonetic mora, not kana spelling.** Timing only depends on sound (`wa` is the same whether
   は or わ), so the vocab is phonetic mora derived from romaji. KM's `\k` splits resolve most
   ambiguity (`n'a` vs `na`, `kko` = っ+こ, `ō`/`ou` held as one note). Multi-mora syllables
   are kept as a group (boundaries at group edges only). English words → `<eng>` spans
   (`ROCK`, not `rokku`).
4. **Kana/kanji karas (few hundred)** are special: test set for the romaji→mora converter,
   test set for the Phase 5 front-end, and the only source of kanji+ruby output. Known gap:
   particles は/へ are spelled `ha`/`he` but sung `wa`/`e`; fixed by the Phase 5 morphological
   reader, until then counted as errors on this set.
5. **Quality score per kara:** blob syllables, zero/negative durations, overlaps, outliers,
   later disagreement with a baseline aligner → weighting/filtering.
6. **Audio:** mono at source rate (FLAC); Stage A resamples to 16 kHz on the fly. Separated
   vocals for training. Opus only for Stage A copies (lossy codecs damage consonants).
7. **Splits by song, grouped by series/artist:** ~300 `km-test`, ~200 `km-val`, rest train.
   Frozen once.
8. **Human-vs-human pairs (no hand labelling):** songs KM has timed more than once by
   different authors (TV size vs full, re-timed versions; also re-timing commits in git
   history). Overlapping sections → label-noise estimate and T2 ceiling. Never split across
   train/test.

## 5. Plan

**Phase 1 — Data pipeline.** Sharded private HF dataset, manifest, stats report (songs, hours,
mora, quality, sizes), frozen splits, human-vs-human pair list. Pilot on ~200 songs first
(disk, separation time, parse failure rate), then full JA catalogue.

**Phase 2 — Benchmark + baselines.** Metrics: onset/offset/both-ends hit @50/100/200 ms, MAE,
P95, > 1 s errors, line-end error, asymmetric T1 window, "mora needing a fix", completion rate.
Eval sets: `km-test`, zet-wu `lyric-auto-report` 20 JA songs (AGPL, eval only, kept outside the
repo), human-vs-human pairs. Baselines: yohane+NextFire (Demucs / RoFormer), torchaudio MMS_FA,
karatimer (Linux + 16 GB → Colab if feasible). Deliverable: `eval/` + baseline table.

**Phase 3 — Stage B + C on NextFire (first usable tool).** Train refiner on NextFire outputs →
KM labels (plus perturbed boundaries). Writer + confidence markers. Never crash: fall back to
line-level spacing. Expect ≥ ~87% before training any big model.

**Phase 4 — New Stage A.** Init from NextFire; ablate `facebook/mms-300m`, `w2v-bert-2.0`,
`rinna/japanese-hubert-base`. Heads: mora CTC (~110 mora + `<eng>` letters + blank) and
onset/offset/voiced (Gaussian σ≈20 ms, offsets only after real gaps). Decode: Viterbi over
lattice, CTC + λ·boundary, line priors. Recipe: 20–30 s chunks cut at lines; audio source
sampled per step; augmentation (speed 0.9–1.1 with label rescale, pitch, reverb, remix gain,
EQ/codec); quality-weighted loss. Self-training: re-align train set, fix/drop labels where model
and label disagree confidently (> 300 ms), retrain A and B. Deliverable: ablation table.

**Phase 5 — Reading front-end.** Sudachi/MeCab + UniDic → top-N readings, numbers/symbols,
English spans → mora lattice. Kanji line + ruby in the output. Eval: zet-wu auto-reading
condition and the KM kana/kanji karas.

**Phase 6 — Later.** Duets/overlapping vocals; CLI, Aegisub script, HF Space.

| Milestone | Exit criterion |
|---|---|
| M1 Data | Dataset built, stats report, splits frozen |
| M2 Benchmark | Baselines reproduce published yohane numbers within a few points |
| M3 B+C on NextFire | ≥ ~87% both-ends @100 ms on zet-wu JA |
| M4 New Stage A | ≥ 90% on zet-wu JA; beats M3 on `km-test` |
| M5 Front-end | 20/20 zet-wu songs from raw kanji |
| M6 Human-level | T1 met; T2 met on human-vs-human pairs; T3 proxy met |
| M7 Release | CLI/Aegisub tool, CC BY-NC-SA weights, model card with eval numbers |

## 6. Decisions

**2026-12-20**
1. Release public, non-commercial: weights **CC BY-NC-SA 4.0** (allows NextFire init, credit
   NextFire/Japan7; model card confirms CC BY-NC-SA 4.0). Audio and raw
   karas never redistributed.
2. Compute: local RTX 3070 Ti 8 GB + 200 Colab CU/month (§7).
3. Duets later (Phase 6). V1/V2 reference only.
4. **No hand-checked set.** T2 uses KM songs timed more than once; T3 uses an automatic proxy.
5. **Vocab = phonetic mora from romaji** (most karas are romaji-only); kana/kanji karas are a
   test set.
6. Mirroring KM media is out of scope for Kugiri. If wanted, ask KM (Discord/GitLab);
   it would mean keeping full videos and serving bandwidth long term.
7. Stack: `uv`, Python 3.11, PyTorch 2.15 cu132; `audio-separator` with
   `vocals_mel_band_roformer` (all vocals, so choruses survive; karaoke lead/backing models rejected); private GitHub repo; zet-wu in a git-ignored folder.
8. Data lives on `E:\kugiri` (`./data` is a junction to it). No bandwidth cap; 4 connections.
9. **T2 ceiling** (1,195 independent human-vs-human pairs): onset MAE 40 ms, P95 120 ms,
   hit@50/100/200 = 80.0 / 93.5 / 98.2%.
10. **Pilot (200 songs, 25 held-out test songs): coarse-to-fine works, go to full data.** Onset
    hit@50/100/200: Stage A (NextFire) 73.0 / 88.8 / 95.4%, + constant bias 74.8 / 89.1 / 95.3%,
    + Stage B 82.2 / 91.3 / 95.6%. MAE 104 / 103 / 95 ms. Stage B does not fix Stage A errors
    over 200 ms or line ends (MAE 220 -> 216 ms). It sees the KM gap syllables, a hint that plain
    lyrics lack; to be measured without them.
11. Off-vocal versions (1,376) are excluded everywhere.
12. Separated vocals helped neither stage in the pilot (5 songs for Stage A, val only for Stage B),
    so the full catalogue is not separated for now.

**2026-12-21**
13. **Stage A v2 (`--mode robust`)** is the default input for Stage B. Test onsets more than 200 ms off:
    372 -> 285 of 8,022; hit@50/100/200 73.9 / 89.9 / 96.4%; MAE unchanged (104 ms) because one song got
    worse (795 -> 1164 ms). Part of the gain comes from KM listing duet lines twice. Overlapping lines with
    different text are only flagged, not fixed.
14. **No gap hint.** Hiding the KM gap syllables from Stage B costs nothing measurable on test (onset MAE
    -0.4 ms, 95% CI -1.1 to +0.4), so the plain-lyrics setting is the default. That comparison is a 3-seed
    ensemble without the hint against one seed with it.
15. **Line ends: no separate head.** It did not beat the joint model on val. Two human timers differ by about
    200 ms MAE at line ends and Stage A by 204 ms (val), so these labels leave little to gain; a line-end P95 of
    150 ms cannot be shown against them.
16. **Stage B v2** (3 seeds, no hint, trained on Stage A v2), test: hit@50/100/200 82.9 / 92.5 / 96.9%, onset
    MAE 94.5 ms, line-end MAE 199 ms. Against Stage B v0 the only onset gain clear of noise at 50/100 ms is
    hit@100 (+1.2 pp, CI +0.1 to +2.7). The remaining large errors are misplaced lines, a Stage A problem.

**2026-12-22**
17. **Stage B v3 is the default.** One model reads 25.6 s of audio together with the lyrics (`src/kugiri/joint/`),
    trained on 20,032 songs and stopped at step 15,000 of 93,000: further short runs made it surer but not closer.
    Scored once on the 300 frozen test songs: onset MAE 47.7 ms against 74.4 ms for the previous default (95% CI of the
    change -41.6 to -14.7), hit@50/100/200 82.4 / 92.9 / 97.8%, line-end MAE 153 ms. Details: `docs/findings.md`.

## 7. Compute budget

| GPU (Colab, approx. 2026) | CU/h | hours / 200 CU |
|---|---|---|
| T4 16 GB | 1.2 | ~165 |
| L4 24 GB | 1.7–1.9 | ~105–115 |
| A100 40 GB | ~5.4 | ~37 |

Full Stage A run ≈ 5–15 A100-h (30–80 CU), to be confirmed by a pilot. Local: data, separation,
all eval, all Stage B, Stage A pilots. Colab L4: Stage A ablations. A100: 1–2 winning runs/month.
Resume-safe `.py` scripts, checkpoints every ~500 steps to HF Hub/Drive, data as HF shards copied
to local disk at session start.

## 8. Risks

| Risk | Mitigation |
|---|---|
| KM label noise caps accuracy | Human-vs-human pairs to measure it; quality weights; self-training |
| Romaji → mora ambiguity | `\k` splits resolve most; validate on kana karas; flag leftovers |
| Few kana/kanji karas for Phase 5 eval | Also use zet-wu; synthesise kanji input from lyric sites only for eval if needed |
| 8 GB VRAM vs 300M encoder | Chunking, HuBERT-base option, Colab |
| Refiner overfits Stage A errors | Perturbed boundaries; retrain B after A changes |
| zet-wu small and author-biased | Primary metric on 300-song `km-test` |
| KM/kara.moe terms, load on their server | Private raw data; polite downloader; check terms before publishing anything derived |
| Colab budget / disconnects | Local pilots, resume-safe checkpoints |
