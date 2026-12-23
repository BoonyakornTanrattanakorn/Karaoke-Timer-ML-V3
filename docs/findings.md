# Kugiri Project Findings (through 23 Dec 2026)

## Summary

Kugiri times Japanese karaoke lyrics in three stages: **Stage A** (global aligner at 20 ms resolution) places every syllable, **Stage B** (boundary model) refines start and end times, and **Stage C** writes the Aegisub `.ass` file. Training uses 20,032 songs (840 h) from Karaoke Mugen with no song or related-version overlap across train, validation (`km_val`, 200 frozen songs, about 57,800 syllables), and test (`km_test`, 300 frozen songs, scored once at the end).

**Where quality stands.** Replacing the per-boundary window Stage B model with a joint audio-and-lyrics model cut validation onset MAE from **53.3 ms** (`seed_0`, full run) to **44.4 ms** (`e1`, 1,483 songs, 2,500 steps) on the same Stage A times. The new Stage A rule for repeated lines brought `e1` to **40.8 ms**, and training on all songs brought it down to **35.8 ms** (`v3`, all 20,032 songs, step 15,000; training on to step 93,000 did not clearly improve it, averaging the weights of three checkpoints gives **34.7 ms**). For reference, two human timers disagree by **40.2 ms** onset MAE (and roughly **200 ms** on line ends). On 26 validation songs with an independent second human timing (median shift removed), `e1` was closer than the second human on all 26 songs (20.8 vs 33.0 ms); however, those songs are easier than average and human-vs-human error includes both people's noise, so this does not mean "better than human." **Final test:** on the 300 `km_test` songs, scored once, `v3` at step 15,000 is **47.7 ms** off against **74.4 ms** for the previous default `pilot_v2`. It was the default until the average of three checkpoints replaced it on 22 Dec (`data/refine/joint_v3_avg/model.pt`, 19.8 MB). The average was not scored on `km_test`.

**What made the difference.**
- Moving from a 1 s local window around each Stage A time to a **joint model** reading 25.6 s of audio together with the lyrics, log-mel, Stage A letter probabilities, and compressed hidden states from the Stage A speech model, with no forced order between lines.
- Fitting a **tree model for duplicate adjacent lines** in Stage A (`tie_model.json`, 6% error in cross-validation vs 14% for the older two-number rule), cutting Stage A validation onset MAE from **66.8 to 62.7 ms**.
- **Decoding fixes**: reading each line off in one chunk and clamping each end so it cannot pass the next start eliminated end-after-next-start violations (156 → 0) and improved inner-end error (99.8 → 97.2 ms) without changing onset error.
- **Training stability and throughput**: capping PyTorch GPU memory at 80% held training steady at 75–76 chunks/s (5.3 GB reserved); tying the shard-reader seed to the training step stopped restarts from re-reading the same songs; keeping the PC awake across chained jobs prevented idle sleep.

**What did not work.**
- Second pass refinement, isotonic step, choosing the Stage A variant by certainty, re-placing free lines, 60 s extraction pieces, and other decoding variants.
- Averaging overlapping chunks at inference (`v3@5000`: onset MAE 38.4 → 38.0 ms, but line end worsened 127.9 → 132.4 ms).
- Ensembling `v3@5000` with `e1` (37.8 ms, 95% range −1.70 to +0.37 ms, within noise).
- `torch.compile` (matched eager loss on one batch, but did not finish compiling a single batch shape in over 4 minutes; speed was never measured).
- Vocal separation for every song (helped neither stage in the pilot, so the full catalogue was not separated). As a second
  try on songs the model doubts it does help, see "Separated vocals for doubtful songs".
- Adding a GTX 1070 Ti (unsupported by the CUDA 13 PyTorch build and lacks `bfloat16`).

---

## Terms

| Term | Definition |
|---|---|
| **Onset** | Start time of a sung syllable (in ms). |
| **Line end** | End time of the last syllable in a lyric line (in ms). |
| **MAE** | Mean absolute error (ms) between predicted time and reference time. |
| **clip500** | Mean absolute error (ms) with each syllable error capped at 500 ms, reducing the effect of multi-second outliers. |
| **h50 / h100 / h200** | Fraction of syllables whose onset error is within 50 ms / 100 ms / 200 ms. |
| **Centred** | Onset MAE (ms) after subtracting each song's median signed error, removing constant per-song timing shifts. |
| **Inner end** | End time of a non-final syllable that is followed by a real pause/gap in the reference timing. |

---

## System Overview and Data

The pipeline and code live in `README.md`, `proposal.md`, `src/kugiri/align/robust.py`, and `src/kugiri/joint/*.py`.

- **Stage A (global aligner, 20 ms):** Pretrained `NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn` emissions decoded in robust mode (`src/kugiri/align/robust.py`):
  - Extra blank penalty inside lines (`intra_blank_pen = 0.1` nats/frame) keeps lines compact instead of drifting across gaps.
  - Adjacent identical lines are tested as simultaneous (duet/unison) vs repeated using 19 local alignment features and a fitted tree model (`tie_model.json`). From `E:\kugiri\analysis\tie_train.log` (4,000 training songs, 3,583 pairs, 0 errors): tied share 15.2%, older two-number rule wrong on **14.2%** (`0.1421`). Commit `e8a6f9c` reports **6%** wrong in cross-validation with the fitted model.
  - Letterless held-note syllables (`"~"`) are placed halfway to the next sung syllable (`mid_empty`).
  - Per-line confidence scores flag uncertain lines.
- **Stage B (current joint model, `src/kugiri/joint/`):** 9.3 M weights (`joint_v3_to_15000.log`), trained on **25.6 s chunks** (`CHUNK = 2560` frames at 10 ms) with audio and lyrics processed together (`model.py`, `data.py`):
  - Audio inputs: 10 ms uint8 log-mel (256 dims, two packed 5 ms 128-bin frames), 20 ms uint8 Stage A letter probabilities (29 classes), and 20 ms uint8 compressed Stage A speech-model hidden states (layers 6, 12, 18, 24 reduced to 128 dims each via PCA = 512 dims, `ssl.py`).
  - Text inputs: phonetic mora or English letter token IDs (up to 6 tokens per syllable with slot embeddings) plus 8 Stage A scalar features (duration, gap to previous/next syllable, confidence, flag, line-start, line-end, constant 1).
  - Backbone: 4 bidirectional cross-attention + Conformer-style depthwise conv blocks (`d = 256`, 4 heads, kernel 31, dropout 0.1, RoPE). No order constraint between lines.
  - Output: per-syllable start and end distributions over all chunk frames, combining `<text, audio>` similarity with a learned Laplace peak prior around Stage A's time plus a flat floor.
  - Loss: Gaussian cross-entropy (`sigma = 10 ms`, `reach = 4` frames), weighted `start_loss + 0.3 * end_loss`. Training perturbs Stage A inputs (`line_p = 0.08`, `line_ms = 1500`, `unit_p = 0.3`, `unit_ms = 50`) and randomly drops mel bands, emissions (10%), hidden states (10%), confidence (10%), and tokens (2%).
  - Review marks (`infer.py`): uses the model's own calibrated probability that a start is more than 200 ms off (`p_off`). Comment in `infer.py` notes that on 200 validation songs (`93%` predicted vs `92%` actual), marking lines above `0.1` (`LINE_CHECK`) flags **14%** of lines while catching **77%** of lines with an error over 200 ms (vs Stage A flags: **30%** flagged for **82%** caught).
- **Stage C:** Rule-based Aegisub `.ass` writer (`src/kugiri/align/write_ass.py`, `src/kugiri/output/`).
- **Dataset and splits:** Training pool is **20,032 songs (840 h)** (packed in `E:\kugiri\manifest\full_run\pack.log`: `20032/20032 songs packed` at `341x real time`). Off-vocal versions (1,376) are excluded (`proposal.md` §6 Decision 11). `km_val` has 200 frozen songs (~57,800 syllables); `km_test` has 300 frozen songs, scored once on 22 Dec with the final model. No train/val/test overlap, and no held-out song has a related version in training.
- **Earlier metadata / window-model pool:** `E:\kugiri\manifest\full_run\meta.log` processed `21,423/21,523` songs (13,996,196 boundaries, 1,095.8 s). `E:\kugiri\manifest\full_run\train_seed_0.log` excluded 1,490 songs from that 21,423 pool, leaving **19,933** training songs for the older 0.99 M-parameter window model (`-480/+480 ms`, 193 bins, no gap hint). See **To check**.

---

## Final Test (`km_test`, 300 songs, 82,200 syllables)

Scored once, after all choices were made on `km_val` (`E:\kugiri\analysis\final_test.log`, `human_test.log`).

| Chain | Onset MAE (ms) | Capped at 500 ms | Median | Within 50 / 100 / 200 ms | > 500 ms | Line-end MAE (ms) |
|---|---:|---:|---:|---|---:|---:|
| Stage A, old rule | 84.4 | 54.2 | 28.0 | 70.7 / 88.1 / 95.3% | 2.01% | 185.8 |
| Previous default: old Stage A + `pilot_v2` | 74.4 | 44.7 | 20.1 | 78.5 / 90.7 / 96.2% | 1.91% | 182.7 |
| Old Stage A + `seed_0` | 70.7 | 41.9 | 18.8 | 79.9 / 91.4 / 96.6% | 1.72% | 175.4 |
| Stage A, new rule | 79.9 | 53.4 | 28.0 | 70.8 / 88.3 / 95.5% | 1.85% | 180.3 |
| **New default: new Stage A + `v3`** | **47.7** | **35.4** | **17.4** | **82.4 / 92.9 / 97.8%** | **0.76%** | **153.0** |

- Against the previous default: -26.7 ms (95% range -41.6 to -14.7), better on 88% of the songs.
- The median song is 25.6 ms off (before: 31.6); 18% of the songs are over 60 ms (before: 23%).
- These songs are harder than `km_val` (35.8 ms) for every model, so the two figures should not be mixed.
- 36 of the songs were also timed by a second person. With each song's constant shift removed, `v3` is 26.4 ms from the
  first timer and the second person 43.7; `v3` is closer on 89% of these songs. As above, this is not "better than human".
- 9.1% of the lines are marked `CHECK`. They include 64% of the lines with a start more than 200 ms off; 3.0% of the
  unmarked lines still have one.
- Three test songs run through `time_song` from audio and plain lyrics took 4-11 s each and gave 16, 28 and 47 ms.

## Validation Results (`km_val`, 200 songs, ~57,800 syllables)

All figures below are on the frozen 200-song `km_val` set unless noted otherwise.

### Onset and end error across models

| Model / Run | Notes | Onset MAE (ms) | clip500 (ms) | Median \|err\| (ms) | h50 | h100 | h200 | >500 ms | >1 s | Centred (ms) | Line end (ms) | Inner end (ms) | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stage A (old) | Before duplicate-line tree model | 66.8 | — | — | — | — | — | — | — | — | — | — | measured 21–22 Dec; commit `e8a6f9c` |
| Stage A v2 | After duplicate-line tree model | 62.7 | — | 26.0 | 0.727 | 0.891 | 0.965 | 827 (1.43%*) | 439 (0.76%*) | — | 150.2 | 168.4** | `val_a3.log`; measured 21–22 Dec |
| Old Stage B `pilot_v2` | Window model, app default until 22 Dec, on the old Stage A times | 56.6 | — | — | — | — | — | — | — | — | — | — | measured 21–22 Dec |
| Old Stage B `seed_0` | Window model, full run, on the old Stage A times | 53.3 | — | — | — | — | — | — | — | — | — | — | measured 21–22 Dec; commit `7ef12f7` |
| Joint `e1`, new Stage A | 1,483 songs, 2,500 steps | 40.8 | 33.9 | 16.5 | 0.824 | 0.931 | 0.982 | 0.68% | 0.36% | 35.5 | 139.4 | — | measured 21–22 Dec; `break_e1_line.txt`; commit `7ef12f7` |
| Joint `e1`, old Stage A | Same weights, scored on the Stage A times before the repeated-line rule | 44.4 | 34.2 | 16.5 | 0.824 | 0.930 | 0.982 | 0.76% | 0.42% | 39.0 | 144.8 | 104.4 | `joint_e1_ssl.log` |
| Joint `v3` @ 5,000 | All 20,032 songs | 38.4 | 32.4 | 16.0 | 0.831 | 0.934 | 0.985 | 0.58% | 0.30% | 33.1 | 127.9 | 84.7 | `joint_v3_to_15000.log`; `hist.json` |
| Joint `v3` @ 10,000 | All 20,032 songs | 36.9 | 31.7 | 15.8 | 0.833 | 0.936 | 0.986 | 0.52% | 0.28% | 31.4 | 121.9 | 77.3 | `joint_v3_to_15000.log`; `hist.json` |
| Joint `v3` @ 15,000 | All 20,032 songs (paused, `last_15000.pt`) | 35.8 | 31.6 | 15.7 | 0.833 | 0.935 | 0.986 | 0.50% | 0.26% | 30.1 | 117.2 | 80.0 | `joint_v3_to_15000.log`; `hist.json` |

\* Percentages derived from counts in `E:\kugiri\analysis\val_a3.log` divided by `n = 57,811` from `break_e1_line.txt`; exact count of `val_a3.log` syllables was not printed in the file.
\*\* `val_a3.log` reports `offset MAE gap-only (ms): 168.4` micro (`139.3` macro).

Additional `v3` metrics from `E:\kugiri\refine\joint\v3\hist.json` (line-end and inner-end details):

| Step | line_end (ms) | line_end_clip (ms) | line_end_med (ms) | inner_end (ms) | inner_end_clip (ms) |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 127.86 | 98.95 | 55.57 | 84.73 | 80.19 |
| 10,000 | 121.87 | 97.00 | 54.32 | 77.30 | 73.45 |
| 15,000 | 117.23 | 95.87 | 53.35 | 80.02 | 74.69 |

`v3` was planned for 93,000 steps and paused on request after the 15,000 checkpoint (`last_15000.pt`). It was resumed and finished on 22 Dec, see "The full 93,000 steps".

### Additional Stage A v2 metrics (`E:\kugiri\analysis\val_a3.log`, 200/200 songs)

| Metric | Micro | Macro |
|---|---:|---:|
| Onset P95 (ms) | 161.0 | 205.5 |
| Onset bias, + = late (ms) | −7.3 | −12.0 |
| Both-ends ≤ 50 / 100 / 200 ms (gap/line-end) | 30.3% / 56.5% / 79.5% | 31.2% / 57.6% / 80.8% |
| Both-ends ≤ 50 / 100 / 200 ms (all) | 56.0% / 81.0% / 93.4% | 52.1% / 78.5% / 92.9% |
| T1 window (−100/+45 ms) | 83.7% | 81.4% |
| T1 song pass rate | 12.5% | — |
| Onset > 200 ms (count) | 2,052 | 10.26 / song |
| Unflagged > 500 ms (count) | 19 | 0.10 / song |
| Flag recall (> 200 ms) / precision | 84.3% / 22.4% | 80.0% / 19.5% |
| Line-end P95 / bias (ms) | 484.9 / −52.9 | 417.6 / −51.7 |
| Needs fix (count; per min) | 11,040; 23.60 / min | 55.20 / song; 25.73 / min |

---

## Earlier Pilot Results (25 held-out songs, `proposal.md` §6)

These results are from the earlier 25-song pilot test set (8,022 onsets) and are **not** directly comparable to `km_val` (200 songs).

| Run | Onset h50 | Onset h100 | Onset h200 | Onset MAE (ms) | Line-end MAE (ms) | Source |
|---|---:|---:|---:|---:|---:|---|
| Stage A (NextFire v0) | 73.0% | 88.8% | 95.4% | 104 | 220 | `proposal.md` §6 Decision 10 |
| Stage A v0 + constant bias | 74.8% | 89.1% | 95.3% | 103 | — | `proposal.md` §6 Decision 10 |
| Stage A v0 + Stage B v0 | 82.2% | 91.3% | 95.6% | 95 | 216 | `proposal.md` §6 Decision 10 |
| Stage A v2 (`--mode robust`) | 73.9% | 89.9% | 96.4% | 104 | — | `proposal.md` §6 Decision 13 |
| Stage B v2 (3 seeds, no gap hint, on A v2) | 82.9% | 92.5% | 96.9% | 94.5 | 199 | `proposal.md` §6 Decision 16 |

Key pilot decisions from `proposal.md` §6:
- **No gap hint (Decision 14):** Hiding Karaoke Mugen gap syllables cost −0.4 ms onset MAE (95% CI −1.1 to +0.4 ms; 3-seed ensemble without hint vs 1 seed with hint), so plain-lyrics input became default.
- **No separate line-end head (Decision 15):** Did not beat the joint head on val.
- **Vocal separation (Decision 12):** Did not help either stage in the pilot, so the full catalogue was not separated.
- **Internal 25-song val during `seed_0` full training (`E:\kugiri\manifest\full_run\train_seed_0.log`):** 17,060 boundaries; Stage A baseline 61.2 ms onset / 139.8 ms end / 142.7 ms line end. After 30 epochs, `seed_0` reached 50.3 ms onset MAE (best epoch-end 50.0 ms at epoch 26) and **49.4 ms** after val decoding tuning (`median`, `iters=2`, `monotone=False`).

---

## Human Agreement (Ceiling Reference)

| Comparison | Set | Onset MAE (ms) | h50 | h100 | h200 | Line-end MAE (ms) | Source |
|---|---|---:|---:|---:|---:|---:|---|
| Human vs human | 1,195 independent pairs | 40.2 (P95: 120) | 80.0% | 93.5% | 98.2% | ~200 | measured 21–22 Dec; `proposal.md` §6 Decisions 9, 15 |
| Second human (centred) | 26 `km_val` songs, 4,469 syllables | 33.0 | — | — | — | — | measured 21–22 Dec |
| Stage A (centred) | Same 26 songs | 33.3 | — | — | — | — | measured 21–22 Dec |
| Joint `e1` (centred) | Same 26 songs | 20.8 | — | — | — | — | measured 21–22 Dec |

`e1` was closer than the second human on all 26 songs. **Caveats:** those 26 songs are easier than average, and human-vs-human error contains the timing noise of both people, so this result does **not** establish "better than human."

---

## Whole-Chain Comparison (20 harder `km_val` songs)

On 20 harder-than-average validation songs (measured 21–22 Dec):

| Chain | Onset MAE (ms) | Difference vs `e1` (95% range) |
|---|---:|---|
| Stage A (old) | 74.3 | — |
| Old Stage B `pilot_v2` | 64.8 | `e1 − pilot_v2`: **−9.3 ms** (−15.9 to −1.5) |
| Old Stage B `seed_0` | 56.5 | `e1 − seed_0`: **−1.0 ms** (−6.6 to +6.4) |
| Joint `e1` | 55.5 | — |

`e1` clearly beats `pilot_v2` on these songs. `e1` and `seed_0` are not distinguishable on only 20 songs.

---

## Why the Old Window Model Hit a Wall & Error Breakdown of `e1`

The older Stage B model inspected a short 1 s window (`±480 ms`) around each Stage A time independently. Mean onset error is dominated by roughly **1%** of syllables that are off by seconds, overlapping singers, and constant per-song shifts from human label noise.

From `E:\kugiri\analysis\break_e1_line.txt` (`n = 57,811`, MAE **40.8 ms**, clip500 **33.9 ms**, bias **−1.6 ms**, |med| **16.5 ms**, p90 **79 ms**, p95 **117 ms**, p99 **333 ms**, h50 **0.824**, h100 **0.931**, h200 **0.982**, >500 **0.68%**, >1 s **0.36%**):

### Error distribution by magnitude

| Error bucket (ms) | Share of syllables | Share of total error |
|---|---:|---:|
| (0, 50] | 82.41% | 32% |
| (50, 100] | 10.65% | 18% |
| (100, 200] | 5.16% | 17% |
| (200, 500] | 1.11% | 8% |
| (500, 1000] | 0.31% | 6% |
| > 1000 | 0.36% | 20% |

Roughly **0.67%** of syllables (> 500 ms) produce **26%** of the total onset error (`0.36%` > 1 s alone produce **20%**).

### Error breakdown by line type

| Line type | Share of units | Share of error | MAE (ms) | > 500 ms (count) | Lines | `bad` (count)* |
|---|---:|---:|---:|---:|---:|---:|
| `plain` | 83.5% | 62% | 30.5 | 81 | 4,667 | 43 |
| `overlap` | 6.5% | 15% | 94.5 | 125 | 448 | 50 |
| `dup+overlap` | 1.9% | 8% | 170.8 | 105 | 137 | 30 |
| `dup+plain` | 3.0% | 7% | 92.9 | 38 | 271 | 18 |
| `english` | 4.2% | 6% | 62.5 | 33 | 418 | 19 |
| `dup+english` | 0.9% | 1% | 66.3 | 9 | 142 | 3 |

\* `bad`: lines with at least one start more than 500 ms off.

Sum of `>500 ms` counts across the six categories is `391` (`391 / 57,811 = 0.68%`). In several of the largest examples, the hand reference timing itself appears shifted by **3–4 s** — for instance, song `a2944cf0` (`Wow oh Wow oh oh`, lines 0–2 in `dup+plain`) has Stage A errors of roughly +2.5 to +3.6 s and joint `e1` errors tightly clustered around +3.53 to +3.65 s on the shown syllables. **This is only a suspicion; nobody has listened to those songs.**

---

## Decoding Fixes and Rejected Ideas

### Adopted decoding fix (commit `3bef42a`)

Reading each line off inside a single chunk (`LINE_MARGIN = 100` frames = 1 s on each side when possible, `src/kugiri/joint/data.py`) plus clamping every end so it cannot pass the next start (`src/kugiri/joint/decode.py`, `src/kugiri/joint/train.py`):
- Cases of an end after the next start: **156 → 0**.
- Inner-end MAE: **99.8 → 97.2 ms**.
- Onset MAE: unchanged.

### Chunk-averaging and two-model test (`E:\kugiri\analysis\tta.log`, 200 songs, 177 s)

| Variant | Onset MAE | clip500 | med | h50 / h100 / h200 | >500 / >1s | Centred | Line end | Inner end | vs `base` (95% range) |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| `base` (`v3@5000`) | 38.4 | 32.4 | 16.0 | .831 / .934 / .985 | 0.58% / 0.30% | 33.1 | 127.9 | 84.7 | +0.00..+0.00 |
| `avg hop1280` | 38.0 | 32.4 | 16.0 | .831 / .934 / .985 | 0.57% / 0.29% | 32.7 | 132.4 | 85.7 | −0.80..−0.02 |
| `geo hop1280` | 38.3 | 32.4 | 16.0 | .830 / .934 / .985 | 0.58% / 0.30% | 33.0 | 137.1 | 86.4 | −0.96..+0.71 |
| `avg hop640` | 38.0 | 32.4 | 16.0 | .831 / .934 / .985 | 0.57% / 0.29% | 32.7 | 131.1 | 85.2 | −0.76..−0.02 |
| `best hop640` | 38.8 | 32.5 | 16.0 | .830 / .934 / .985 | 0.59% / 0.31% | 33.5 | 126.8 | 85.3 | +0.02..+1.01 |
| `two models` (`v3@5000` + `e1`) | 37.8 | 32.5 | 16.1 | .831 / .934 / .984 | 0.56% / 0.30% | 32.5 | 130.0 | 84.6 | −1.70..+0.37 |
| `two models avg640` | 37.8 | 32.5 | 16.1 | .831 / .934 / .985 | 0.56% / 0.30% | 32.5 | 133.8 | 85.0 | −1.64..+0.33 |

### Other tried and rejected ideas

- **Second pass** refinement (`passes > 1`), **isotonic step**, **choosing Stage A variant by certainty**, **re-placing free lines**, **60 s extraction pieces**, and **other decoding variants** — all rejected.
- **`torch.compile`** (`E:\kugiri\analysis\bench_compile.log`): eager baseline measured **70 chunks/s**, peak **4.34 GB** (shapes `[96, 128, 160]`, pass 0 took 7 s; warning: `Not enough SMs to use max_autotune_gemm mode`). Loss matched on one batch, but compiling did not finish one batch shape in over 4 minutes on this PC; compiled speed was never measured.
- **GTX 1070 Ti**: considered and rejected (no support in the CUDA 13 build of PyTorch, no `bfloat16`).

---

## Speed, Operations, and App Status

- **Training throughput (`E:\kugiri\manifest\old_runs\joint_v3_to_15000.log`):**
  - Before step 5,000 (no GPU memory cap, no wait logging): started at 76–77 chunks/s, dropped to 33–34 chunks/s around steps 2,719–2,968 while a `torch.compile` check used the same GPU, and ended near 46–48 chunks/s (step 4,973: 46 chunks/s).
  - After resuming at step 5,000 with `torch.cuda.set_per_process_memory_fraction(0.8)` (`src/kugiri/joint/train.py`, commit `9745693`): wait time for data readers was **0–2%** (mostly **1%**, after the initial 71% warm-up read), confirming data loading is not the bottleneck. GPU memory peaked briefly at **6.2 GB** (steps 5,215–5,257) and settled at **5.3 GB** reserved from step 9,966 onward. Throughput dipped to 35–39 chunks/s during steps 5,925–6,312 while the chunk-averaging test used the same GPU and otherwise ran steadily at **75–76 chunks/s**.
  - A full GPU pushing allocations into system RAM on Windows is the **likely, unproven** cause of the earlier slowdown.
  - Any other concurrent GPU job halves training speed.
- **Operational lessons:**
  - On 22 Dec, the PC slept from **02:05 to 06:48** (4 h 43 min lost) because no process held it awake between two jobs. Fixed with `python -m kugiri.keepawake --pid` (commit `b5acf8d`).
  - A restarted run re-read the same training songs until the shard-reader seed was tied to the step (`seed = a.seed + step`, commit `0811118`).
- **Hidden-state extraction / packing:** `E:\kugiri\manifest\full_run\pack.log` completed `20,032/20,032` songs at **341x real time**. `E:\kugiri\manifest\full_run\ssl_sub.log` shows **248x real time** at 1,706/2,725 songs (no final line).
- **Desktop app:** A fresh-install test as a new user succeeded (17 lines, 1 marked `CHECK`, 13 min while competing with another GPU job). The default was `pilot_v2` then; `joint_v3` followed, and `joint_v3_avg` since the evening of 22 Dec.

---

## Small tests of new ideas

Each idea gets one short training run (3,000 steps of 16 clips, about 11 minutes) from scratch, changed in one point
against the same baseline. Scored on 456 songs kept out of these runs: `km_val` (200) and 256 songs from the training
set (`dev`), 143,045 syllables. The range is a 95% bootstrap over songs. `nll` is the cross-entropy at the hand times:
it moves less by chance than the MAE. The baseline scores 38.8 ms on `km_val` alone; the `dev` songs are harder.

| Idea | nll change | Onset MAE (ms) | MAE change | Verdict |
|---|---:|---:|---:|---|
| Baseline | 2.6791 | 46.6 | | |
| Practise torn and squashed lines (15% of lines) | +0.003 (0 to +0.006) | 46.5 | -0.1 (-0.9 to +0.8) | no gain |
| No dropout | -0.002 (-0.005 to 0) | 47.1 | +0.5 (-0.4 to +1.4) | no gain |
| Half of the text-to-audio heads without positions | 0.000 (-0.003 to +0.003) | 46.9 | +0.3 (-0.3 to +1.0) | no gain |
| "Sharp" bundle: Muon, CRPS term, per-clip offset removed from the targets, line-end weight 0.6 | +0.033 (+0.023 to +0.044) | 47.3 | +0.7 (-0.7 to +2.1) | worse |
| "Find" bundle: larger line moves, clips around real Stage A mistakes, lines without a useful place, two refinement heads, extra weight on misplaced syllables | -0.010 (-0.017 to -0.005) | 46.3 | -0.3 (-1.4 to +0.9) | small gain in nll only |

For scale: `v3` at step 15,000, the same model trained five times longer, has -0.033 nll and -4.7 ms on these songs (it
was trained on the `dev` ones, which flatters it). On `km_val` alone it is 35.8 against 38.8 ms.

### Has `v3` levelled off?

`v3` was paused at 96% of its full learning rate, so 4,000 more steps were run with the rate falling to zero, once plain
and once with the "Find" bundle. `km_val` only, changes against `v3` at step 15,000:

| Model | nll | nll change | Onset MAE (ms) | MAE change | Error capped at 500 ms | Within 50 ms |
|---|---:|---:|---:|---:|---:|---:|
| `v3` at step 15,000 | 2.7139 | | 35.8 | | 31.6 | 83.3% |
| + cool-down | 2.6936 | -0.020 (-0.039 to -0.005) | 36.5 | +0.6 (-0.4 to +1.8) | 31.7 | 83.5% |
| + cool-down with "Find" | 2.6856 | -0.028 (-0.052 to -0.009) | 36.3 | +0.5 (-1.0 to +1.9) | 31.5 | 83.2% |

The model gets surer of the right times, but the times themselves do not get closer. A long run with the same data and
features is therefore not expected to gain much.

### Averaging models (no training, `ens.py`)

Averaging three small models gives 38.6 ms on `km_val` against 38.8 for the baseline. Averaging `v3` with its cooled-down
"Find" version gives 35.8 ms, the same as `v3` alone, at twice the computing time.

### The typical song

The average is driven by few songs: about one song in five is over 60 ms and those hold about half of the error. The
median song is 28.8 ms off on `km_val` for the baseline and 26.0 for `v3` at step 15,000. Comparisons now show the
median song as well as the average.

### Repeated lines (no training, `E:\kugiri\analysis\repeat.py`, `repeat2.py`)

24% of the syllables are in a line that the song repeats word for word. The hand timings of the copies share their
rhythm to a median of 5 ms (53% within 5 ms), so many are pasted.

- Averaging the copies' rhythm gains at most 0.1-0.2 ms: the model makes the same small error in every copy.
- For lines placed far off, another copy of the passage often shows the right place. With perfect judgement that is worth
  4.2 ms of the baseline's 46.6 ms. Believing the copies blindly costs about 3 ms, because sometimes the copy is the wrong one.

### A second look at doubtful lines (no training, `cand2.py`, `judge.py`)

Each doubtful line was tried in up to 18 other places (fixed shifts up to 12 s) and where other copies of the passage put
it. Always choosing the best place would bring the baseline from 46.6 to about 36.5 ms, but choosing is the hard part:

- Best sound match, rule set on `dev`: fixed shifts make it worse (+4.2 `dev`, +1.5 `km_val`); copies help a little (-0.6, -0.1).
- A small trained judge (boosted trees, songs never judged by a model that saw them): -0.7 `dev`, -0.3 `km_val`.
- Running the whole model again on its own answer: worse (+0.7, +0.5).
- 20 of the 456 songs hold two thirds of the possible gain, mostly shouts ("WOW OH") and two singers at once.

### Attacking the big mistakes at their source (Stage A, `E:\kugiri\analysis\listen`)

Most of the large errors start in Stage A, so these tests change what the joint model is given. "Final" is the error after
the joint model: `v3` on `km_val`, the 3,000-step baseline on `dev` (it never saw those songs). None is in the app.

| Idea | Stage A alone (ms) | Final `km_val` (`v3`) | Final `dev` (baseline) | Verdict |
|---|---|---:|---:|---|
| As shipped | `km_val` 62.7, `dev` 71.9 | 35.8 | 51.9 | |
| Count the speech model's word separator as silence | 57.9, 67.2 | 37.2 | 54.6 | worse |
| Same, with half the penalty on pauses inside a line | 55.5, 68.5 | 36.7 | not kept | no gain |
| A small letter network trained on songs, mixed with the old one (4,000 steps) | 54.8, 66.1 | 36.5 | 50.8 (change -16.8 to +9.3) | no gain |

**A better Stage A does not give a better final result.** Up to 8 ms less error there disappeared after the joint model,
which probably repairs the same mistakes itself.

**Lines sung over each other.** Each line was taken out and placed freely between its neighbours. Over 8,000 training songs
that makes 271,900 proposals, of which 1.6% help and 95% harm.

- A trained judge gains 1.9 ms on Stage A in cross-validation (66.7 to 64.6; always choosing right would give 58.8).
- Final result: +0.5 ms on `km_val` (-0.1 to +1.4), -6.5 on `dev` (-20.7 to +1.2). The `dev` gain is one song: without the
  best and the worst song it is -0.3.
- The joint model as judge (its certainty before and after each of 9,165 proposals) loses at every threshold. Both judges
  together: 40.5 to 42.7 against 41.0 on `km_val`, 54.4 to 55.9 against 54.6 on `dev`.

### Is a data bug behind the songs that are shifted as a whole?

No. Over 7,961 training songs the shift against Stage A is -22 / -6.5 / +1 / +6 / +23 ms (5th, 25th, 50th, 75th, 95th
percentile), and 2.7% are more than 40 ms off. Container format, upload year, timer and song year all have medians within
5 ms of each other. Songs added in 2020 stand out: 7.5% are over 40 ms late, against about 1% in other years.

### Which syllables are missed

143,045 syllables, errors capped at 300 ms, average 30.1 ms (`v3` on `km_val`, the baseline on `dev`):

| Kind | Share of syllables | Average error (ms) |
|---|---:|---:|
| English | 7.4% | 45.3 |
| Starts with a stop (k, t, g, ...) | 34.7% | 25.2 |
| Starts with a fricative (s, sh, h, ...) | 12.7% | 35.4 |
| First in its line | 10.5% | 36.6 |
| After a pause over 200 ms inside a line | 1.0% | 46.3 |
| Repeats the vowel before it | 1.3% | 43.2 |
| No letters (`~`) | 0.4% | 86.3 |

No kind holds a large part of the error, and nearly all have a bias close to 0, so there is nothing to correct by a rule.

### Last round of small tests

Same baseline and songs as the first table (456 songs, 46.6 ms):

| Idea | nll change | Onset MAE (ms) | MAE change | Verdict |
|---|---|---:|---:|---|
| Extra input: what gets louder, at 5 ms steps | 0.000 (-0.003 to +0.004) | 46.9 | +0.2 (-0.3 to +0.8) | no gain |
| Each song's constant shift removed from the training targets | +0.026 (+0.015 to +0.037) | 47.3 | +0.7 (-0.1 to +1.7) | no gain, worse nll |
| Loosely timed songs used five times less often | +0.011 (+0.003 to +0.019) | 46.7 | 0.0 (-0.7 to +0.8) | no gain |

- **More weight on English syllables** (2,000 steps from `v3`): 36.7 ms on `km_val` against 35.8 for `v3` and 36.5 for the plain
  cool-down. No gain. Its `dev` figure is not comparable, because `v3` was trained on those songs.
- **Reading times off the model:** 11 other settings of the decoder (smoothing, median window, smallest gap, temperature)
  change the MAE by -0.1 to +0.4 ms. The shipped setting stays.
- **Overlaps hold the big misses.** Lines that overlap another one by more than 300 ms are 7% of the syllables on `km_val` and
  about 11% on `dev`, and average 85 and about 220 ms. All other lines average 32 and 31 ms.

### A rough hint from the user (simulated, `hint2.py`)

What if the user gives a rough start for the wrong lines and the model times them again? Simulated for lines marked CHECK that
were over 500 ms off on average, with a hint about 200 or 500 ms off (standard deviation):

| Songs | Lines hinted | No hint (ms) | Hint +-200 ms | Hint +-500 ms |
|---|---:|---:|---:|---:|
| `km_val` (`v3`) | 45 in 27 songs | 35.8 | 35.2 (-2.6 to +1.6 on the change) | 35.0 (-2.5 to +0.7) |
| `dev` (baseline) | 167 in 56 songs | 51.9 | 41.2 (-26.3 to -1.9) | 41.9 (-25.7 to -1.3) |

- A hint that is half a second off is about as good as one that is 0.2 s off.
- CHECK marks nearly all of these lines: 45 of 48 on `km_val`, 167 of 178 on `dev`.
- Hints on lines that are already right do harm (`km_val` +1.7 to +5.9 ms), so only wrong lines should be hinted.
- Tried in the app on one real song (`fix_e2e.py`): six lines moved 6 s away and hinted 0 to 2.3 s off. Five came back to within
  0.13 s of the first timing (line average). The sixth, a single "ta", had been wrong before and moved to where the hand-timed
  file has it. No other line moved. One fix takes about 0.5 s on the graphics card.
- The gain on `km_val` is within chance, but a line that is seconds off is a real nuisance. In the app as "Fix lines…" since 22 Dec
  (`src/kugiri/output/retime.py`, `src/kugiri/app/fixlines.py`): the user picks the lines, so good lines are not touched.

---

## Open Decisions

- Closed on 23 Dec: training the listening model further is not worth a bigger run. A trial made its first pass more precise, but
  the finished timing did not improve and big misses did not drop (see "Training the listening model further"). Its training
  notebook (`NextFire/ml-playground`, `mms/finetune.ipynb`) shows that only 1,000 songs were held out, so it has very likely seen
  most of `km_val` and `km_test`: all our figures may be a little too good for brand-new songs.
- Closed on 22 Dec: the code is MIT, the model weights CC BY-NC-SA 4.0. They are published at `boonyakorn-tan/kugiri` on Hugging Face.
- Closed on 22 Dec: the app uses the average of three checkpoints. It is about 3% better on songs it has never seen, at the
  same size and speed (see "Averaging the weights of three checkpoints").
- Closed on 22 Dec: the app has a second try with separated vocals for doubtful songs, as an option that is off at first because
  it needs another large download (see "Separated vocals for doubtful songs").
- Closed on 23 Dec: that option is now on at first if the PC has an NVIDIA card with 6 GB or more (compute capability 7.5 or
  newer), because the download shrank from 870 to 141 MB. Without such a card it stays off: it would take about four times
  the length of the song.
- Closed on 23 Dec: the app downloads the small model files, and removes the models of earlier versions afterwards.
- Closed on 22 Dec: the `CHECK p=` marks are no longer written to the file or shown in the app, because they were of no
  use when timing. The scores behind them are still computed; the second try uses them. The other marks stay
  (`CHECK no length`, `CHECK stage A failed`, `CHECK song mismatch`).

---

## The full 93,000 steps (22 Dec)

`v3` was continued from step 15,000 to 93,000 on all 20,032 songs (`E:\kugiri\refine\joint\v3_full`, 15:50 to 20:36, no crashes).
**It did not get clearly better.** All figures are on `km_val`, in ms.

| Step | Start MAE | Capped at 500 | Median | Within 50 ms | Over 500 ms | Line end MAE | Line end capped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15,000 | 35.8 | 31.6 | 15.7 | 83.3% | 0.50% | 117.2 | 95.9 |
| 20,000 | 36.4 | 31.5 | 15.7 | 83.5% | 0.52% | 117.1 | 95.7 |
| 25,000 | 36.0 | 31.2 | 15.3 | 83.6% | 0.51% | 117.7 | 96.1 |
| 30,000 | 35.8 | 31.1 | 15.8 | 83.6% | 0.47% | 115.9 | 93.9 |
| 35,000 | 34.8 | 31.1 | 15.7 | 83.8% | 0.43% | 114.2 | 92.8 |
| 40,000 | 35.6 | 31.2 | 15.6 | 83.6% | 0.46% | 115.1 | 93.6 |
| 45,000 | 34.9 | 30.9 | 15.6 | 83.9% | 0.45% | 113.5 | 92.8 |
| 50,000 | 35.1 | 30.9 | 15.7 | 83.6% | 0.46% | 113.7 | 94.4 |
| 55,000 | 35.3 | 31.0 | 15.7 | 83.6% | 0.45% | 110.9 | 92.1 |
| 60,000 | 35.7 | 31.0 | 15.8 | 83.7% | 0.44% | 114.6 | 93.5 |
| 65,000 | 35.7 | 31.5 | 16.0 | 83.4% | 0.46% | 114.8 | 95.2 |
| 70,000 | 35.2 | 31.3 | 16.0 | 83.3% | 0.45% | 114.4 | 94.3 |
| 75,000 | 35.1 | 31.3 | 15.9 | 83.4% | 0.46% | 116.5 | 95.9 |
| 80,000 | 35.3 | 31.5 | 16.1 | 83.2% | 0.44% | 117.2 | 97.3 |
| 85,000 | 35.6 | 31.4 | 16.0 | 83.3% | 0.44% | 116.4 | 96.3 |
| 90,000 | 35.3 | 31.4 | 16.1 | 83.2% | 0.43% | 116.6 | 96.8 |
| 93,000 | 35.4 | 31.5 | 16.1 | 83.2% | 0.43% | 117.5 | 97.4 |

Song by song against step 15,000 (`listen/vs.py`, `vs_best.py`; 95% range from resampling songs):

| Change against step 15,000 | Step 93,000 (the planned end) | Step 35,000 (lowest start MAE) |
|---|---:|---:|
| Start MAE | -0.5 (-2.2 to +1.2) | -1.1 (-2.6 to +0.3) |
| Start, capped at 500 | -0.1 (-0.9 to +0.6) | -0.5 (-1.2 to +0.0) |
| Starts within 50 ms (points) | -0.1 (-0.8 to +0.8) | +0.5 (-0.0 to +1.3) |
| Starts over 500 ms off (points) | -0.07 (-0.15 to +0.00) | -0.07 (-0.14 to -0.02) |
| Line end MAE | +0.2 (-4.5 to +4.8) | -3.0 (-7.1 to +1.1) |
| Line end, capped at 500 | +1.6 (-1.2 to +4.1) | -3.1 (-4.9 to -1.3) |
| Songs better / worse | 97 / 103 | 114 / 86 |

- The planned end is level with step 15,000. Median and line ends were best around steps 25,000 to 55,000 and then drifted
  back a little, which looks like mild overfitting.
- Step 35,000 looks slightly better, but it was picked as the best of 16 later checkpoints on these same songs, so its
  figures and ranges are too favourable. On other songs (next section) it is not better than step 15,000.
- More steps with the same model and data are not worth another run. Most of the big mistakes come from Stage A (next section).
- Files: `model.pt` (step 93,000) and `model_best.pt` (step 35,000). Both are part of the average the app uses.

### Averaging the weights of three checkpoints: a small, confirmed gain

One model whose weights are the mean of steps 15,000, 35,000 and 93,000 (`listen/avg.py`, `avg2.py`). It has the same size and
speed as a single model. On `km_val`, in ms:

| Model | Start MAE | Change against step 15,000 | Capped at 500 | Line end MAE |
|---|---:|---:|---:|---:|
| Step 15,000 (in the app) | 35.8 | | 31.6 | 117.2 |
| 15,000 + 35,000 + 93,000 | 34.7 | -1.1 (-2.1 to -0.1) | 30.9 | 111.2 |
| 35,000 + 93,000 | 34.7 | | | |
| 15,000 + 35,000 | 35.0 | | | |
| 15,000 + 93,000 | 35.3 | | | |

Several mixes were tried on `km_val`, so the winner was checked on songs no model had seen. These are 378 songs (110,781
syllables) that were left out of training only because their hand timing is shifted as a whole by more than 60 ms. None is
related to a training, validation or test song. Each song's middle error is taken out before scoring, and the comparison
was fixed before looking (`listen/fresh.py`, `fresh_cmp.py`):

| On the 378 new songs | Step 15,000 | Average of three | Change |
|---|---:|---:|---:|
| Start MAE | 118.9 | 115.2 | -3.6 (-5.9 to -1.8) |
| Start, capped at 500 | 44.7 | 43.5 | -1.2 (-1.5 to -1.0) |
| Within 50 ms (points) | | | +0.54 (+0.34 to +0.75) |
| Over 500 ms off (points) | | | -0.08 (-0.14 to -0.03) |
| Line end MAE | | | -2.2 (-8.1 to +3.7) |
| Songs better / worse | | | 258 / 120 |

- The errors are larger here than on `km_val` because these songs are harder and less well timed. Only the change matters.
- On the same songs step 35,000 alone gains almost nothing (capped -0.2, -0.6 to +0.3) and step 93,000 alone a little
  (-0.6, -1.1 to -0.0). The average beats both.
- Adding older test models to the average gave nothing more.
- Files: `E:\kugiri\refine\joint\v3_avg\model.pt`, and `data/refine/joint_v3_avg/model.pt` in the app's format. This is the
  app's model since 22 Dec (Hugging Face revision `bb8ea738`).

### Separated vocals for doubtful songs: helps, an option in the app

The 150 songs the averaged model doubts most (36 from `km_val`, 114 of the new songs; picked by the model's own doubt, not by
their error). Stage A listened to the separated vocals (MelBand-RoFormer) as well, the joint model still to the full
mix. Then the answer the model is surer of was kept (`listen/voc.py`, `voc2.py`). This first
test is too favourable: its "full mix only" row did not use the pause penalty the app uses (see below). Change of the final start error in ms:

| Which answer | All 150: MAE | All 150: capped at 500 | `km_val` part, capped | New songs, capped | Over 500 ms off (points) |
|---|---:|---:|---:|---:|---:|
| Full mix only (as now) | 255.0 | 61.6 | 46.5 | 65.9 | 4.9% |
| Always the vocals | -7.2 (-58.4 to +44.7) | -1.4 (-4.0 to +1.2) | | | -0.32 (-0.94 to +0.25) |
| Surer of the two, per song | -40.0 (-81.2 to -3.4) | -2.8 (-5.2 to -0.7) | -1.2 (-2.6 to -0.1) | -3.3 (-6.2 to -0.4) | -0.59 (-1.14 to -0.08) |
| Surest of mix, half and half, vocals, per line | -40.7 (-74.1 to -14.5) | -3.1 (-5.0 to -1.6) | -1.9 (-3.0 to -0.9) | -3.5 (-5.8 to -1.4) | -0.64 (-1.13 to -0.26) |
| Perfect choice per song (cannot be reached) | -61.7 | -3.8 | -2.2 | -4.3 | -0.87 |

- This is the first idea that reduces the big mistakes. The gain is not only a few songs: without the three best and three worst
  songs the per-line choice still gains 22.7 ms, and 72 songs get better against 34 worse.
- The per-line rule was picked after seeing several rules on these songs, so its figures are slightly favourable.
- Always using the vocals is no clear gain. The choice by certainty is what makes it work.

**In the app** (`src/kugiri/output/second_try.py`, setting "Try harder on difficult songs", `--try-harder`). Against the app's
real first answer the gain is smaller but still clear (`listen/voc3.py`, `voc4.py`, the same 150 songs):

| Which answer | MAE | Capped at 500 | Over 500 ms off (points) | Songs better / worse |
|---|---:|---:|---:|---:|
| First answer of the app | 203.2 | 59.1 | 4.45% | |
| Surest of three, per line (mean doubt of the line) | -20.7 (-37.4 to -6.7) | -3.5 (-5.5 to -1.9) | -0.91 (-1.8 to -0.3) | 66 / 34 |
| As built: worst doubt of the line, only lines doubted 5% or more | -20.7 (-40.5 to -2.3) | -3.1 (-5.1 to -1.5) | -0.78 (-1.7 to -0.2) | 63 / 38 |

- It runs if at least 4.5% of the lines have a doubt over 30%, about a quarter of the songs. It changes 26% of the lines of those
  songs. Songs with 15 to 30% doubtful lines gain most (capped -6.4 ms).
- The rules were chosen on these same songs, so the figures are slightly favourable. About one song in four of the doubtful ones gets worse.
- Changing the pause penalty alone, without the vocals, gives nothing.
- Check of the finished code on 12 `km_val` songs: the same result as the test (MAE 70.4 to 60.0, test 60.2).
- Cost on the RTX 3070 Ti: 5 s more for a 90 s song, 12 to 14 s for 280 s, 4.4 GB of graphics memory at most. On the processor one 11 s
  piece took 44 s, so about four times the length of the song. Download 141 MB (870 MB before
  23 Dec).
- The separator is written in plain torch in `src/kugiri/output/vocals.py`, so the app needs no separation package. Its output is
  the same as that of `audio-separator` except for the volume.

## Smaller model files (23 Dec)

All three models can be stored in 481 MB instead of 2,196 MB without a measurable loss of accuracy. The files are made by
`scripts/pack_models.py` and read by `kugiri.packed`. They are
published at `boonyakorn-tan/kugiri` and the app downloads them; it still reads the large files too. Speed and memory stay the same, because the weights are unpacked when a file is loaded.

| Model | Before | After | How |
|---|---:|---:|---|
| Listening model (Stage A) | 1,262 MB | 329 MB | 8 bits per weight |
| The same, smallest version | 1,262 MB | 197 MB | 4 bits, calibrated on 24 training songs (GPTQ) |
| Voice separator ("try harder") | 913 MB | 141 MB | 4 bits in the mask layers, 8 bits in the rest |
| Joint model (Stage B) | 20.8 MB | 10.5 MB | 8 bits |

Change against the large files, in ms, with 95% ranges over songs (`E:\kugiri\analysis\small`):

| Small file | Songs | Start MAE | Capped at 500 | Line end MAE |
|---|---|---:|---:|---:|
| Listening model, 8 bits | 200 `km_val` | +0.12 (-0.24 to +0.70) | -0.04 (-0.13 to +0.06) | +0.61 (-0.18 to +2.05) |
| Listening model, 8 bits | 150 new | +0.14 (-0.06 to +0.37) | +0.01 (-0.07 to +0.09) | -0.95 (-3.25 to +0.78) |
| Listening model, 4 bits | 200 `km_val` | -0.43 (-1.26 to +0.21) | -0.11 (-0.30 to +0.09) | -0.87 (-3.08 to +1.07) |
| Listening model, 4 bits | 150 new | +3.13 (-0.52 to +9.71) | +0.37 (-0.06 to +1.05) | +0.49 (-8.64 to +7.42) |
| Joint model alone | 200 `km_val` | -0.06 | -0.01 (-0.03 to +0.01) | +0.04 |
| Separator, in "try harder" | 60 most doubted | -0.72 (-2.94 to +0.57) | +0.14 (-0.02 to +0.32) | |

- "New" songs were never trained on; each song's middle error is taken out, as in "Averaging the weights of three checkpoints".
- 8 bits is the safe choice for the listening model. With 4 bits most songs do not change either, but three quarters of the
  loss on the new songs is one song (`c8652dbb`) that was already half wrong and got worse (101 to 127 of 226 syllables over
  500 ms off). A song on the edge can tip over.
- Plain rounding of the listening model to 4 bits is worse (capped +0.33, Stage A +0.76). The calibration is needed.
- 4 bits in the separator's transformer can be heard in the result, so it keeps 8.
- On those 60 doubted songs "try harder" gains 2.0 ms (0.9 to 3.4, capped) with the small separator. The first answer is 53.9 ms.
- Through the app's own code on the processor (two songs, 4 bits) the starts move by 0.5 and 2 ms in the middle, at most by 14 ms.
- The listening model is CC BY-NC-SA 4.0, so a small copy may be shared under the same licence, with credit to NextFire and
  Meta (`facebook/mms-300m`). The separator is MIT.

### Tried for accuracy on the same day

| Idea | Capped start error, change in ms | Verdict |
|---|---:|---|
| Listening also to the song without its bass (below 110 Hz removed), averaged | -0.10 (-0.29 to +0.09) | no clear gain for twice the listening |
| Same, shifted by half a frame | +0.06 | none |
| Same, 4% faster and 4% slower | +0.07 | none |
| All five versions together | 0.00 | none |
| "Try harder" without a separator (only the bass removed), 60 doubted songs | -0.27 (-0.81 to +0.26) | cannot replace the separator (-2.2) |
| 3,000 more steps from the averaged model with a new loss (CRPS 0.3, line ends 0.6), `km_val` / 378 new songs | +0.44 / +0.69 | worse |
| Same, averaged half and half with the shipped weights | +0.10 / 0.00 | none |
| 3,000 more steps with more misplaced lines in training (`line_p` 0.15) | +0.55 / +1.02 | worse |
| Same, averaged half and half | +0.15 / +0.07 | none |
| Shipped model and both runs, equal weights | +0.13 / +0.05 | none |

## Where the remaining error is (`v3` at step 15,000)

Checked on `km_val` and on 256 other songs (`dev`). `v3` was trained on the `dev` songs, so its figures there are flattering.

| | `km_val` | `dev` |
|---|---:|---:|
| Onset MAE (ms) | 35.8 | 46.1 |
| Share of the error in lines with a start > 500 ms off, where Stage A was also > 500 ms off | 19.5% | 44.5% |
| Same, but Stage A was right and the model moved it | 1.8% | 2.1% |
| Lines moved as one piece / broken up (share of the error) | 4.0% / 17.3% | 3.7% / 42.9% |

The big mistakes come from Stage A, and most are lines of which only a part was dragged away or squashed. Training
only practises whole lines moved and single syllables shaken, never torn lines. Practising torn lines did not help
in a small test, though (see "Small tests of new ideas").

## Notes and open checks

- Nobody has listened to the songs whose hand timing looks shifted by 3–4 s (for example `a2944cf0`).
- The cause of the slow drop in training speed before step 5,000 is likely memory pressure, not proven.
- `e1` against `seed_0` on 20 songs is inconclusive (−1.0 ms, −6.6 to +6.4).
- Song counts differ by purpose: 19,933 (window model `seed_0`), 20,032 (joint model); commit `7ef12f7` says 21,000 in round terms, which is too high.

## Training the listening model further (23 Dec)

**Question:** do big misses drop on new songs if NextFire's model is trained further on what it has not practised?

**Trial** (`E:\kugiri\analysis\stagea`, `ft.py`): layers 13 to 24 and the letter output (151 M weights) learned for 6,000 steps
of 8 pieces of 20 s, from 19,763 songs, learning rate 1e-4. Same letter targets and loss as the original, plus louder backing
music (126 songs with separated vocals), speed and tone changes, and both letters accepted where two lines overlap.
It fits the 8 GB card (6.4 GB) and took about 75 minutes. The loss stopped falling early (0.44 at step 600, 0.41 to 0.43 later).

**Test songs:** the original was uploaded on 29 May 2026, so songs added to Karaoke Mugen from June on are new to it.

- *Never seen:* 120 songs that Stage B was not trained on either. Many were left out of its training because their hand timing
  is shifted as a whole, so each song's middle error is removed.
- *New to Stage A only:* 146 songs. Stage B was trained on them, so their final figures are too good for both sides.

**Fair comparison:** Stage B has only ever read the original's signals. So the shipped Stage B got the same extra training
(3,000 steps, about 1,500 songs) twice, once with the signals of each listening model. Middle error removed, capped at 500 ms:

| | Original | Trained further | Change (95%) |
|---|---:|---:|---:|
| Never seen: first pass | 52.3 | 48.1 | -5.4 to -2.9 |
| Never seen: final | 33.6 | 34.1 | -0.5 to +1.6 |
| Never seen: final, share over 500 ms | 2.36% | 2.42% | -0.13 to +0.22 |
| New to Stage A only: first pass | 44.5 | 38.7 | -6.9 to -4.8 |
| New to Stage A only: final | 21.5 | 21.7 | -0.3 to +0.8 |
| New to Stage A only: final, share over 500 ms | 0.79% | 0.80% | -0.09 to +0.11 |
| `km_val` (100 songs): first pass | 41.4 | 37.0 | -7.1 to -2.2 |
| `km_val` (100 songs): final | 24.5 | 24.5 | -0.6 to +0.6 |

**Verdict: no gain.** The first pass gets 8 to 13% more precise, but Stage B already repairs exactly those small errors, as in the
earlier Stage A tests. The big misses stay. Without removing the middle error the never-seen songs even look worse
(MAE 103 to 156), nearly all of it from one song (Polka Omaru, "Po"). Not tested: a full run with all layers, or training
Stage A and Stage B together.

**A trap:** the test files first held the song length of the karaoke file, which is rounded to whole seconds. Stage A spreads its
frames over that length, so every time was off by up to 0.9 s. All figures here were measured again with the real audio length.

## One hand-corrected song, and what it changed in the file writer (23 Dec)

A finished song was compared with the raw file the app had made for it. 43 of 66 lines were
untouched and 618 of 643 matched starts were unchanged; 6 moved by more than 50 ms. All four CHECK marks were real problems.
Four causes were tested on `km_val` (200 songs, middle error removed; scripts in `E:\kugiri\analysis\writer`) and on 150 newer
songs, whose hand timing is rougher.

**Kept: lines may overlap.** The writer forced all starts of the song into one rising order and cut every line at the next
line's start. Where two voices overlap, that spoiled times the model had right. Now only the starts within a line are put in
order, and a line's end is cut only if it runs into the next line by 200 ms or less. Errors in the written file:

| | Before | After | Change (95%) |
|---|---:|---:|---:|
| `km_val`: starts, MAE (ms) | 35.0 | 28.9 | -11.3 to -2.4 |
| `km_val`: starts, capped at 500 ms | 28.3 | 25.0 | -6.0 to -1.3 |
| `km_val`: starts over 500 ms off | 0.96% | 0.44% | -0.97 to -0.19 |
| `km_val`: line ends, MAE (ms) | 141.9 | 109.5 | -46.8 to -20.3 |
| Newer songs: starts, MAE (ms) | 77.7 | 73.3 | -9.0 to -0.7 |
| Newer songs: starts over 500 ms off | 1.33% | 0.97% | -0.73 to -0.07 |
| Newer songs: line ends, MAE (ms) | 248.9 | 228.4 | -41.2 to +0.8 |

28 songs of `km_val` get better and 5 worse; most have no overlaps and stay the same. The earlier figures in this file were
measured on the model's times, before the writer, so they never showed this loss. The 200 ms hardly matters (0, 100 and 300
give the same within 1 ms), but cutting always costs 14 ms per line end.

**Kept: a word that begins with a doubled consonant** ("tte") is one syllable, not "t" + "te". About 91% of such words in 3,500
Karaoke Mugen scripts are written so. The lone "t" was placed 170 to 560 ms early; the three lines of the song that begin with
"tte" now start exactly where the hand-corrected file has them.

**Not kept: writing shorter pauses** (between words from 240 ms on instead of 300). In songs whose timers write pauses the
syllable ends change by -0.4 ms (-0.9 to +0.05), in the newer ones by -0.4 (-1.4 to +0.4), and over all songs they get worse by 1.1 and 1.9 ms, because
most timers write no pauses. At 240 to 260 ms it is a coin toss even for those who do (51%). It is a matter of taste:
`--gap-min-ms 240` does it on the command line.

**Not kept: splitting a long "mou" into "mo" + "u".** Scripts do split long vowels more often (6,000 scripts, "ou": 27% at 0.3 to 0.4 s,
about 70% at 0.7 to 0.9 s), but timers differ too much. A split from 600 ms on would be right 144 times and wrong 113 on `km_val`
(net +31, -25 to +82), and 95 to 69 on the newer songs. It would also need a second pass of the model: the "u" is then about 30 ms
off, against about 100 ms or more when the syllable is just halved.

**Not kept: joining quick "ai", "ei" and "ii".** The app always splits them, while the 6,000 scripts keep over 80% of those shorter than
0.3 s whole. Tested as the app would do it (`quick.py`): split, time, then join the pairs that turn out short.

| Joined if shorter than | `km_val`: right / wrong | Net (95%) | Newer songs: right / wrong | Net (95%) |
|---|---:|---:|---:|---:|
| 0.25 s | 232 / 77 | +155 (+59 to +272) | 39 / 30 | +9 (-32 to +45) |
| 0.3 s | 311 / 122 | +189 (+69 to +323) | 68 / 57 | +11 (-38 to +54) |
| 0.4 s | 612 / 369 | +243 (+69 to +430) | 187 / 254 | -67 (-141 to +10) |

It helps on `km_val` but not on newer songs. The choice belongs to the timer, not to the length: of 27 `km_val` songs with at least five
quick pairs, 13 always keep them whole and 7 always split them. In the hand-corrected song, the 0.3 s limit would have joined
1 pair the timer joined and 7 they left split; "hanarenaide" is split at the start of the song and whole at the end. A wrong join also
costs more to repair than a wrong split, since the time of the second vowel is gone. If it is ever wanted, it should be a setting.
