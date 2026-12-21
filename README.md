# Kugiri (区切り)

Coarse-to-fine mora alignment for Japanese karaoke. Design and plan: [proposal.md](proposal.md).

## Setup

```sh
uv sync
uv run pytest -q
```

Data lives in `./data` (git-ignored). Set `KUGIRI_DATA` to put it elsewhere, or make `./data` a
junction/symlink (this machine: `./data` → `E:\kugiri`).

## Phase 1 data pipeline

```sh
# 1. Karaoke Mugen base (metadata + .ass, public git)
git clone --depth 1 https://gitlab.com/karaokemugen/bases/karaokebase.git "$KUGIRI_DATA/karaokebase"

# 2. Catalogue of Japanese karas -> manifest/catalogue.parquet
uv run python -m kugiri.data.kmbase --out data/manifest/catalogue.parquet

# 3. List of Japanese kara.json files used by the fetcher
(cd data/karaokebase && grep -l '"4dcf9614-7914-42aa-99f4-dbce2e059133"' karaokes/*.kara.json) > data/ja.txt

# 4. Download audio and extract mono FLAC (resumable; state in manifest/fetch_state.sqlite).
#    MP4s fetch only their audio track (multi-range requests); --full-media downloads whole files.
uv run python -m kugiri.data.fetch --list data/ja.txt --sample 200 --seed 0 --workers 4
uv run python -m kugiri.data.fetch --status

# 5. Vocal separation (needs `uv sync --extra sep` and ffmpeg on PATH). Resumable: existing
#    data/vocals/<kid>.flac are skipped; per-song status/seconds in manifest/separate_state.sqlite.
#    Output: mono FLAC at the input sample rate (~8 MB per 4-min song).
#    Model weights (913 MB) are cached in data/models/audio-separator/, outside git.
uv run python -m kugiri.data.separate --kids-file data/manifest/pilot_kids.txt [--limit N] [--device cuda|cpu]
uv run python -m kugiri.data.separate --status
#    --model vocals_mel_band_roformer.ckpt (default) | model_bs_roformer_ep_317_sdr_12.9755.ckpt | ...
#    --save-instrumental also writes data/instrumental/<kid>.flac (off by default, ~17 MB per song)
#    --autocast fp16 on CUDA (faster / less VRAM, unvalidated)

# Stage A baseline run (writes hypotheses + emissions to data/runs/<name>/; ~1 h for 200 songs)
uv run python -m kugiri.eval.run --run-name pilot_global_mix --audio-source mix --mode global --save-emissions

# Stage B pilot: 5 ms boundary refiner on top of that run (see src/kugiri/refine/)
# (quiet fans: prefix with `uv run python scripts/cool.py --duty 0.6 --`)
uv run python -m kugiri.refine.train --run-name pilot_global_mix --out data/refine/pilot_v0
uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_refined_mix \
    --model data/refine/pilot_v0/model.pt --split test,val,train
uv run python -m kugiri.refine.infer --run-name pilot_global_mix --out-run pilot_bias_mix \
    --method bias --bias data/refine/pilot_v0/bias.json --split test,val,train
uv run python -m kugiri.refine.report --runs pilot_global_mix pilot_bias_mix pilot_refined_mix \
    --labels "Stage A" "Stage A + bias" "Stage B" --splits test,val,train --out data/runs/pilot_refined_mix/summary.md

# Surveys
uv run python scripts/ass_survey.py
uv run python scripts/mora_survey.py
```

## Layout

| Path | What |
|---|---|
| `src/kugiri/types.py` | Shared data model (Line, Syllable, MoraGroup, KaraMeta) |
| `src/kugiri/data/ass.py` | `.ass` karaoke parser (`Comment … karaoke` lines are ground truth) |
| `src/kugiri/data/kmbase.py` | Karaoke Mugen catalogue |
| `src/kugiri/data/mora.py` | Romaji/kana → phonetic mora (115 tokens) |
| `src/kugiri/data/fetch.py` | Resumable downloader + FLAC extraction |
| `src/kugiri/data/separate.py` | Batch vocal separation (audio-separator, MelBand-RoFormer) |
| `src/kugiri/data/mp4audio.py` | Fetch only an MP4's audio track via HTTP Range |
| `src/kugiri/eval/metrics.py` | Boundary metrics (T1/T2/T3 from proposal §1a) |
| `src/kugiri/refine/` | Stage B: 5 ms log-mel features, window dataset, CNN refiner, train / infer / report CLIs |

## Licence

Code: TBD. Model weights (later): CC BY-NC-SA 4.0. The Karaoke Mugen database is ODbL and its
lyrics/timing CC BY-SA 4.0; media and raw karas are never redistributed.
