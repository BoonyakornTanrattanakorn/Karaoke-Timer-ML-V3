# Kugiri (区切り)

Coarse-to-fine mora alignment for Japanese karaoke. Design and plan: [proposal.md](proposal.md).

## Make a karaoke file (for users)

You need a Windows PC, a song (any audio or video file) and its lyrics. Nothing else has to be installed.

1. Get this folder onto your PC and **double-click `Kugiri.cmd`**.
2. The first time, it installs `uv` (a small tool, for your Windows account only, no administrator rights) and then
   the program's parts. This is a **big download, about 2.3 GB** (mostly PyTorch, the AI library), plus a few dozen MB
   for `uv` and Python. A black window shows the progress; leave it open. It closes by itself when Kugiri opens.
3. Kugiri's window then downloads its models **once, about 1.4 GB more**: the listening model (1.26 GB), ffmpeg
   (109 MB, skipped if you already have it) and the fine-timing model (20 MB).
   Progress is shown; Cancel keeps what was downloaded, and the next start continues from there.
   After that, Kugiri works without internet. In total plan on about **3.7 GB of downloads** and roughly 10 GB of free
   disk space (an estimate: the installed size could not be measured here).
4. Choose the song, paste the lyrics (or open a `.txt`), check where the file will be saved, press **Make karaoke**.
   It takes a few minutes per song on an ordinary processor; an NVIDIA graphics card makes it faster
   (the same program runs on both, the setting "Run on" chooses).
5. Open the `.ass` file in [Aegisub](https://aegisub.org/). Lines Kugiri is unsure about are marked **CHECK** in the
   Actor column: look at those first.

**Lyrics.** One sung line per text line. Romaji and English are used as they are. Ordinary Japanese lyrics (kanji and
kana) are turned into romaji for you, and the result is shown **before** anything is timed, because readings of kanji in
songs are often not the dictionary readings: please read it and fix what is wrong. Section tags such as `[Chorus]`,
time stamps such as `[01:23.45]`, music symbols and blank lines are removed, and the preview shows what was removed.

**Your files** are in `%LOCALAPPDATA%\Kugiri` (set `KUGIRI_APP_HOME` to use another folder; delete the folder to remove
everything it downloaded). If something goes wrong the window says what, and details are in `kugiri-app.log` there.

Without a window (for testing): `python -m kugiri.app --song S --lyrics L --out O.ass [--device cpu]`.
For developers: `uv sync` still gives the full environment below; the app uses the `app` extra.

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

# Time a song: audio + romaji lyrics (one line per lyric line) -> Aegisub .ass
# Lines that are probably wrong get "CHECK p=0.xx" in the Actor column.
uv run python -m kugiri.output.time_song --audio song.flac --lyrics lyrics.txt --out song.ass

# Stage A run (writes hypotheses + emissions to data/runs/<name>/); --mode global is the plain baseline
uv run python -m kugiri.eval.run --run-name pilot_global_v2 --audio-source mix --mode robust --save-emissions

# Stage B, current model (src/kugiri/joint/): reads 25 s of audio together with the lyrics.
# 1. Hidden states of the Stage A model for the validation songs (about 270x real time on a 3070 Ti)
uv run python -m kugiri.joint.ssl --kids-file val.txt
# 2. Pack all training songs: about 8.5 MB per song. Two --out folders on two disks make reading faster. Resumable.
uv run python -m kugiri.joint.pack --kids-file train.txt --out data/refine/pack/v1 /other/disk/pack/v1
# 3. Train (one pass over 840 h takes about 26 min; --resume goes on after a stop)
uv run python -m kugiri.joint.train --shards data/refine/pack/v1 /other/disk/pack/v1 --val-kids val.txt \
    --ssl-dir data/refine/ssl/v1 --out data/refine/joint/v3 --steps 90000 --eval-every 5000 --resume
# 4. Use it on a finished Stage A run, or write one small file (about 20 MB) for time_song and the app
uv run python -m kugiri.joint.infer --run-name full_global_v2 --out-run joint_v3 --kids-file val.txt \
    --model data/refine/joint/v3/model.pt
uv run python -m kugiri.joint.infer --model data/refine/joint/v3/model.pt --export data/refine/joint_v3/model.pt

# Stage B, older model (src/kugiri/refine/): a small network that looks at 1 s around each boundary on its own
uv run python -m kugiri.refine.features --kids-file kids.txt --workers 4
uv run python -m kugiri.refine.train --run-name pilot_global_v2 --half-ms 480 --epochs 25 --amp --seed 0 --out data/refine/pilot_v2/seed_0
uv run python -m kugiri.refine.infer --run-name pilot_global_v2 --out-run pilot_refined_v2 --model data/refine/pilot_v2/model.pt
uv run python -m kugiri.refine.report --runs pilot_global_v2 pilot_refined_v2 --labels "Stage A" "Stage B" \
    --splits test,val --compare-to 0 --extra-stats

# Live progress bars for every running job: any log in data/manifest/full_run (read-only, --all shows finished ones)
uv run --no-sync python -m kugiri.progress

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
| `src/kugiri/joint/` | Stage B: model that reads audio and lyrics together; hidden-state features, packing, train / infer CLIs |
| `src/kugiri/refine/` | Older Stage B: 5 ms log-mel features, CNN on 1 s windows, train / infer / report CLIs |
| `src/kugiri/app/` | Window for users: first-run downloads, lyrics clean-up, runs the pipeline |
| `src/kugiri/align/` | Stage A: NextFire CTC alignment, robust mode, review flags |
| `src/kugiri/output/` | Stage C: syllabifier, `.ass` writer, `time_song` command |

## Licence

Code: MIT ([LICENSE](LICENSE)). Model weights: CC BY-NC-SA 4.0, at [boonyakorn-tan/kugiri](https://huggingface.co/boonyakorn-tan/kugiri). The Karaoke Mugen database is ODbL and its
lyrics/timing CC BY-SA 4.0; media and raw karas are never redistributed.
