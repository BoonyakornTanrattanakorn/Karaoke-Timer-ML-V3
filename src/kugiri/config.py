"""Paths. Data lives outside git; set KUGIRI_DATA to put it on another drive."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("KUGIRI_DATA", REPO_ROOT / "data"))

KMBASE_DIR = DATA_DIR / "karaokebase"  # shallow clone of gitlab.com/karaokemugen/bases/karaokebase
MEDIA_DIR = DATA_DIR / "media"  # downloaded videos (deleted after audio extraction by default)
AUDIO_DIR = DATA_DIR / "audio"  # mono FLAC at source sample rate
VOCALS_DIR = DATA_DIR / "vocals"  # separated vocals
MANIFEST_DIR = DATA_DIR / "manifest"

KARA_MOE_DOWNLOADS = "https://kara.moe/downloads"
LANG_JPN = "4dcf9614-7914-42aa-99f4-dbce2e059133"
