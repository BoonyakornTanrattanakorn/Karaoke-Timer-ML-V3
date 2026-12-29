# Uika

An app for Windows, Linux and macOS that times Japanese karaoke: give it a song and its lyrics, and it writes an `.ass` file timed syllable by
syllable. How it works: [proposal.md](proposal.md), results: [docs/findings.md](docs/findings.md).

## Download and use the app

You need a song (any audio or video file), its lyrics, and one of these computers. Nothing else has to be installed.

| | Works on | Processor or graphics card |
|---|---|---|
| **Windows** | Windows 10 or 11, 64-bit | both; NVIDIA cards are used by themselves |
| **Linux** | 64-bit Intel/AMD PC with a desktop, glibc 2.28 or newer (Ubuntu 20.04, Debian 11, Fedora 29 or newer) | both; NVIDIA cards are used by themselves |
| **macOS** | macOS 14 or newer on Apple Silicon (M1 or newer); not on Intel Macs | processor only |

**Shortest way:** get the installer from the [latest release](https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/releases/latest).
It downloads Uika, adds it to your applications and starts it; run a newer installer to update.
Up to version 0.2.1 the app was called Kugiri. The newer installer replaces it, and your downloaded models and settings are
kept.

- **Windows:** download **`Uika-Setup.exe`** and double-click it. It asks which version you want (see below), where to put
  the program, and where to keep the models and caches, and shows the disk space each of them needs. Windows may say
  "Windows protected your PC", because the file is not signed: choose **More info**, then **Run anyway**. Uninstall it like any
  other program, in Windows' **Settings → Apps**.
- **Linux, macOS:** open a terminal and paste
  `curl -LsSf https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/releases/latest/download/install.sh | sh`

**Graphics card or processor?** On Windows and Linux there are two versions. Both give the same quality; the processor
version is much smaller. Without an NVIDIA card that Uika can use (RTX 20 / GTX 16 series or newer) take the processor version;
the setup has already selected the one that fits your PC.

| | To download | Disk space | A 4-minute song takes |
|---|---|---|---|
| **NVIDIA graphics card** | 2.9 GB (Linux: 3.8 GB) | 4.5 GB (Linux: 7 GB) | about 20 seconds |
| **Processor only** | 0.8 GB (Linux: 0.9 GB) | 1.7 GB (Linux: 2 GB) | 1 to 2 minutes on a recent processor, longer on an old one |

The numbers include the models. To change your mind later, run `Uika-Setup.exe` again; without it, delete the file
`uika-build.txt` in the program's folder and start Uika.

Or without the installer (steps 2 to 4 are the same for both):

1. **Download** the source code ZIP of the
   [latest release](https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/releases/latest) and extract it. Then start
   Uika, the same way every time:
   - **Windows:** right-click the ZIP, choose **Extract All…**, open the extracted folder and **double-click `Uika.cmd`**.
     If Windows asks whether to run it, allow it.
   - **Linux:** open a terminal in the extracted folder and type `sh uika.sh`.
   - **macOS:** open **Terminal**, type `sh` and a space, drag the file `uika.sh` from the extracted folder into the Terminal
     window and press Enter. (Double-clicking `Uika.command` does the same, but macOS blocks downloaded files of
     this kind until you allow them in System Settings → Privacy & Security.)
2. The first time, it installs `uv` (a small tool, for your account only, no administrator rights) and then
   the program's parts, mostly PyTorch, the AI library (0.3 GB on a Mac, see the table above for the others). A text window shows the progress; leave it open. On Windows it closes by itself when Uika opens; on Linux and macOS it
   stays open while you use Uika.
3. Uika's window then downloads its models **once, about 350 MB more** (first pick a **Models folder** if you do not
   want them in the usual place, then press **Download**): the listening model (329 MB) and the
   fine-timing model (20 MB); with a fast NVIDIA graphics card also the voice separator (141 MB, see "Difficult songs"); on Windows also ffmpeg (109 MB), skipped if you already have it.
   Progress is shown; Cancel keeps what was downloaded, and the next start continues from there.
   After that, Uika works without internet. While it is being installed it can need up to twice the disk space of the table.
4. Choose the song, paste the lyrics (or open a `.txt`), check where the file will be saved, press **Make karaoke**.
   With the graphics card version, **Settings…** has "Run on" to use the processor for a song.
5. The `.ass` file **plays directly** in mpv, VLC and other players that show subtitles (load it next to the video:
   each line appears a little early, fades in and the words fill with colour as they are sung), and opens in
   [Aegisub](https://aegisub.org/) for checking.

**Drag and drop.** Every input takes files dropped on it: the song box (audio or video), the lyrics box (a `.txt` or
`.lrc` file; text dragged from elsewhere is added too), the Save as box (a folder, or an `.ass` file name) and, in
Settings, the fine-timing model box (`.pt`). Dropped anywhere else in the window, the file type decides: audio or
video becomes the song, `.txt`/`.lrc` the lyrics, `.pt` the model, and a song and a lyrics file dropped together set
both. A file of the wrong type, or two songs at once, gets a plain message instead of being guessed at. Lyrics dropped
over text you typed can be taken back with Ctrl+Z. Drops are ignored while a song is being timed. If drag and drop
cannot start on a PC, the window says nothing and works with the buttons as before (one line in `uika-app.log`).

**File info.** *Title* (filled in from the song's file name; type your own and it stays) and *Timing by* are on the
main page; **Script properties…** has all of Aegisub's fields (Original script, Translation, Editing, Synch point,
Updated by, Update details). They are written at the top of the file, empty ones are left out. Everything but the title
is remembered for the next time; *Timing by* starts empty, Uika never fills in a name for you.

**Show details** opens a log under the buttons: the chosen device and model files, the length of the song, every step
with the seconds it took, warnings, where the file was saved and, if something goes
wrong, the full error. It can be switched on at any time, also in the middle of a song, and shows what was logged so far;
**Copy** puts it on the clipboard. The progress bar follows the real work of the models where that is known (the second
step shows nothing in between for a song under 8 minutes, the speech model then runs in one go).

**Lyrics.** One sung line per text line. Romaji and English are used as they are, apart from the spelling rules below. Ordinary Japanese lyrics (kanji and
kana) are turned into romaji for you, and the result is shown **before** anything is timed, because readings of kanji in
songs are often not the dictionary readings: please read it and fix what is wrong. Section tags such as `[Chorus]`,
time stamps such as `[01:23.45]`, symbols, emoji, text faces, invisible filler characters and blank lines are removed,
and the preview shows what was removed. (Some symbols count as letters, and the timing model could not read a syllable next to one.)

**Karaoke Mugen guidelines.** Lyrics and file follow Karaoke Mugen's guide ([basics](https://docs.karaokes.moe/contrib-guide/create-karaoke/karaoke/index.html),
[advanced](https://docs.karaokes.moe/contrib-guide/create-karaoke/advanced-timing/index.html)); switch it off in "Settings…" or with `--no-km-rules`.

- Done for you: particles are written `wo` and `he`, Japanese in lower case and English in CAPITALS, English words cut into
  syllables (`CHO|CO|LA|TE`), pauses timed, syllables of 1.2 s or more filled gradually (`\kf`), lines split at pauses over 0.5 s.
- Suggested in the preview, because only a person can be sure: English written the Japanese way (`beddo` → `BED`; it is
  still timed the way it is sung),
  `konya` → `kon'ya`, long lines, and parts in `[ ]` that may not be sung.
  To split a line in the preview, click where the second line should start and press Enter.
- Not checked, please listen: background voices and duets (styles Choir / Duo), spoken parts, repeated vowels, and
  whether a word is sung with more or fewer syllables than written.

**Fix lines.** When a song is done, **Fix lines…** lists the lines of the song. Pick a line that is timed
wrong, press Play, and press Space when the line starts (or type the time, such as `1:23.4`). (Play is missing on a Linux without PipeWire, PulseAudio or ALSA tools.) Half a second off is good enough.
Uika then times only those lines again, in a few seconds on a graphics card, and saves the file. Leave lines that are right alone:
they can only get worse. If you changed the file in Aegisub in the meantime, Uika asks before it replaces it. The list is there until you
time another song or close the window.

**Difficult songs.** Loud instruments are the most common reason for lines that end up in the wrong place. With "Try harder on
difficult songs" in "Settings…" (or `--try-harder`), if Uika is unsure about many lines (about one song in four), it takes
the instruments out, listens again to the voice alone, and gives each doubtful line the time it is surest of. It needs one more
download (141 MB) and 5 to 15 seconds more for such a song on a graphics card; without one, about four times the length of the
song. It is on at first if your PC has an NVIDIA card with 6 GB or more (GTX 16 / RTX 20 series or newer), and off otherwise. It repairs some lines, not all.

**Your files** are in `%LOCALAPPDATA%\Uika` on Windows (or the folder you chose in the setup) and `~/.local/share/uika` on Linux and macOS (set `UIKA_APP_HOME` to use another folder; delete the folder to remove
everything it downloaded). The models can be in another folder, for example on a bigger drive: **Change…** next to **Models folder**, on the first
start or later in **Settings…**, which moves what is already downloaded. Delete that folder too when you remove the app. The program's parts stay
where they are. If something goes wrong the window says what, and details are in `uika-app.log` there.

Without a window (for testing): `python -m uika.app --song S --lyrics L --out O.ass [--device cpu] [--try-harder] [--verbose]
[--title T] [--timing-by NAME] [--original-script ...] [--synch-point ...] [--updated-by ...] [--update-details ...]`;
`--verbose` prints the same details as "Show details".
For developers: `uv sync` still gives the full environment below; the app uses the `app` extra with `cpu` or `cuda`. The Windows
setup is `installer/uika.iss`, built with [Inno Setup](https://jrsoftware.org/isinfo.php); publishing a release builds it and
attaches it (`.github/workflows/installer.yml`).

## Setup

```sh
uv sync
uv run pytest -q
```

Data lives in `./data` (git-ignored). Set `UIKA_DATA` to put it elsewhere, or make `./data` a
junction/symlink (this machine: `./data` → `E:\kugiri`).

## Phase 1 data pipeline

```sh
# 1. Karaoke Mugen base (metadata + .ass, public git)
git clone --depth 1 https://gitlab.com/karaokemugen/bases/karaokebase.git "$UIKA_DATA/karaokebase"

# 2. Catalogue of Japanese karas -> manifest/catalogue.parquet
uv run python -m uika.data.kmbase --out data/manifest/catalogue.parquet

# 3. List of Japanese kara.json files used by the fetcher
(cd data/karaokebase && grep -l '"4dcf9614-7914-42aa-99f4-dbce2e059133"' karaokes/*.kara.json) > data/ja.txt

# 4. Download audio and extract mono FLAC (resumable; state in manifest/fetch_state.sqlite).
#    MP4s fetch only their audio track (multi-range requests); --full-media downloads whole files.
uv run python -m uika.data.fetch --list data/ja.txt --sample 200 --seed 0 --workers 4
uv run python -m uika.data.fetch --status

# 5. Vocal separation (needs `uv sync --extra sep` and ffmpeg on PATH). Resumable: existing
#    data/vocals/<kid>.flac are skipped; per-song status/seconds in manifest/separate_state.sqlite.
#    Output: mono FLAC at the input sample rate (~8 MB per 4-min song).
#    Model weights (913 MB) are cached in data/models/audio-separator/, outside git.
uv run python -m uika.data.separate --kids-file data/manifest/pilot_kids.txt [--limit N] [--device cuda|cpu]
uv run python -m uika.data.separate --status
#    --model vocals_mel_band_roformer.ckpt (default) | model_bs_roformer_ep_317_sdr_12.9755.ckpt | ...
#    --save-instrumental also writes data/instrumental/<kid>.flac (off by default, ~17 MB per song)
#    --autocast fp16 on CUDA (faster / less VRAM, unvalidated)

# Time a song: audio + romaji lyrics (one line per lyric line) -> Aegisub .ass
# The file has the Karaoke Mugen layout with
# the karaoke template applied (the "Comment ... karaoke" lines to edit, plus the "Dialogue ... fx" lines a player shows);
# --line-kind comment writes the karaoke comments only, --title / --timing-by / ... fill the script properties.
uv run python -m uika.output.time_song --audio song.flac --lyrics lyrics.txt --out song.ass

# Stage A run (writes hypotheses + emissions to data/runs/<name>/); --mode global is the plain baseline
uv run python -m uika.eval.run --run-name pilot_global_v2 --audio-source mix --mode robust --save-emissions

# Stage B, current model (src/uika/joint/): reads 25 s (and again 51 s) of audio together with the lyrics.
# 1. Hidden states of the Stage A model for the validation songs (about 270x real time)
uv run python -m uika.joint.ssl --kids-file val.txt
# 2. Pack all training songs: about 8.5 MB per song. Two --out folders on two disks make reading faster. Resumable.
uv run python -m uika.joint.pack --kids-file train.txt --out data/refine/pack/v1 /other/disk/pack/v1
# 3. Train (one pass over 840 h takes about 26 min; --resume goes on after a stop)
uv run python -m uika.joint.train --shards data/refine/pack/v1 /other/disk/pack/v1 --val-kids val.txt \
    --ssl-dir data/refine/ssl/v1 --out data/refine/joint/v3 --steps 90000 --eval-every 5000 --resume
# 4. Use it on a finished Stage A run, or write one small file (about 20 MB) for time_song and the app
uv run python -m uika.joint.infer --run-name full_global_v2 --out-run joint_v3 --kids-file val.txt \
    --model data/refine/joint/v3/model.pt
uv run python -m uika.joint.infer --model data/refine/joint/v3/model.pt --export data/refine/joint_v3/model.pt

# Stage B, older model (src/uika/refine/): a small network that looks at 1 s around each boundary on its own
uv run python -m uika.refine.features --kids-file kids.txt --workers 4
uv run python -m uika.refine.train --run-name pilot_global_v2 --half-ms 480 --epochs 25 --amp --seed 0 --out data/refine/pilot_v2/seed_0
uv run python -m uika.refine.infer --run-name pilot_global_v2 --out-run pilot_refined_v2 --model data/refine/pilot_v2/model.pt
uv run python -m uika.refine.report --runs pilot_global_v2 pilot_refined_v2 --labels "Stage A" "Stage B" \
    --splits test,val --compare-to 0 --extra-stats

# Live progress bars for every running job: any log in data/manifest/full_run (read-only, --all shows finished ones)
uv run --no-sync python -m uika.progress

# Surveys
uv run python scripts/ass_survey.py
uv run python scripts/mora_survey.py
```

## Layout

| Path | What |
|---|---|
| `src/uika/types.py` | Shared data model (Line, Syllable, MoraGroup, KaraMeta) |
| `src/uika/data/ass.py` | `.ass` karaoke parser (`Comment … karaoke` lines are ground truth) |
| `src/uika/data/kmbase.py` | Karaoke Mugen catalogue |
| `src/uika/data/mora.py` | Romaji/kana → phonetic mora (115 tokens) |
| `src/uika/data/fetch.py` | Resumable downloader + FLAC extraction |
| `src/uika/data/separate.py` | Batch vocal separation (audio-separator, MelBand-RoFormer) |
| `src/uika/data/mp4audio.py` | Fetch only an MP4's audio track via HTTP Range |
| `src/uika/eval/metrics.py` | Boundary metrics (T1/T2/T3 from proposal §1a) |
| `src/uika/joint/` | Stage B: model that reads audio and lyrics together; hidden-state features, packing, train / infer CLIs |
| `src/uika/refine/` | Older Stage B: 5 ms log-mel features, CNN on 1 s windows, train / infer / report CLIs |
| `src/uika/app/` | Window for users: first-run downloads, lyrics clean-up, runs the pipeline; `guidelines.py` holds the spelling rules, `dropping.py` decides what dropped files do |
| `src/uika/align/` | Stage A: NextFire CTC alignment, robust mode, review flags |
| `src/uika/output/` | Stage C: syllabifier (English cuts from `km_words.tsv`), `.ass` writer (karaoke comments + the fx lines a player shows), `time_song` command; `vocals.py` + `second_try.py`: listen again to the voice alone |

## Licence

Code: MIT ([LICENSE](LICENSE)). Model weights: CC BY-NC-SA 4.0, at [boonyakorn-tan/kugiri](https://huggingface.co/boonyakorn-tan/kugiri). The listening model is a
smaller copy of [NextFire's](https://huggingface.co/NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn) (CC BY-NC-SA 4.0), which builds on
Meta's [mms-300m](https://huggingface.co/facebook/mms-300m) (CC BY-NC 4.0). The voice separator is a smaller copy of
[Kimberley Jensen's MelBand-RoFormer](https://huggingface.co/KimberleyJSN/melbandroformer) (MIT); `src/uika/output/vocals.py` follows
the MIT code of [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer). The Karaoke Mugen database is ODbL and its
lyrics/timing CC BY-SA 4.0; media and raw karas are never redistributed.
`src/uika/output/km_words.tsv` (counts and usual cuts of single words, no lyrics) is derived from those lyrics and is CC BY-SA 4.0 too, © the Karaoke Mugen contributors.
