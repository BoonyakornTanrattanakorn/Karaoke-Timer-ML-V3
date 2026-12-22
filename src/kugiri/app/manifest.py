"""``models.json``: what the app may download. Parsed and checked here, so a typo fails at start-up with one
clear message instead of halfway through a 1 GB download."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_MANIFEST = "KUGIRI_MANIFEST"  # a different models.json (tests, forks)
DEFAULT_PATH = Path(__file__).with_name("models.json")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class FileSpec:
    name: str
    url: str | None = None
    sha256: str | None = None
    size: int | None = None
    required: bool = True

    @property
    def downloadable(self) -> bool:
        return bool(self.url)


@dataclass(frozen=True)
class AlignerSpec:
    repo: str
    revision: str
    files: tuple[FileSpec, ...]

    @property
    def total_bytes(self) -> int:
        return sum(f.size or 0 for f in self.files)


@dataclass(frozen=True)
class FfmpegSpec:
    version: str
    url: str
    sha256: str
    size: int
    platform: str = "win32"
    license: str = ""


@dataclass(frozen=True)
class RefinerSpec:
    name: str
    files: tuple[FileSpec, ...]
    local_dir: str = ""  # below the repo's data folder, the last place to look

    @property
    def model(self) -> FileSpec | None:
        return next((f for f in self.files if f.name == "model.pt"), None)

    @property
    def downloadable(self) -> bool:
        m = self.model
        return bool(m and m.url and m.sha256)

    @property
    def key(self) -> str:
        """Folder name of the downloaded copy: changes whenever model.pt changes, so a new model never mixes
        with files of the old one."""
        m = self.model
        return (m.sha256 or "")[:16] if m else ""

    @property
    def total_bytes(self) -> int:
        return sum(f.size or 0 for f in self.files if f.downloadable)


@dataclass(frozen=True)
class VocalsSpec:
    """The model that takes the singing out of a song: optional, only for "try harder" (kugiri.output.second_try)."""

    name: str
    file: FileSpec
    local_path: str = ""  # below the repo's data folder, the last place to look


@dataclass(frozen=True)
class Manifest:
    aligner: AlignerSpec
    ffmpeg: FfmpegSpec
    refiner: RefinerSpec
    extra: dict[str, Any] = field(default_factory=dict)
    vocals: VocalsSpec | None = None


def _file(d: dict[str, Any], what: str, *, need_hash: bool) -> FileSpec:
    name = d.get("name")
    if not isinstance(name, str) or not _SAFE_NAME.match(name):
        raise ManifestError(f"{what}: bad file name {name!r}")
    url, sha, size = d.get("url"), d.get("sha256"), d.get("size")
    if url is not None and (not isinstance(url, str) or not url.startswith("https://")):
        raise ManifestError(f"{what}/{name}: the url must start with https://")
    if sha is not None and not (isinstance(sha, str) and _HEX64.match(sha.lower())):
        raise ManifestError(f"{what}/{name}: sha256 must be 64 hex digits")
    if size is not None and (not isinstance(size, int) or size <= 0):
        raise ManifestError(f"{what}/{name}: size must be a positive number of bytes")
    if (url or need_hash) and not sha:
        raise ManifestError(f"{what}/{name}: a file with a url needs a sha256 (nothing is downloaded unchecked)")
    return FileSpec(name, url, sha.lower() if sha else None, size, bool(d.get("required", True)))


def parse_manifest(data: dict[str, Any]) -> Manifest:
    try:
        if data.get("schema") != 1:
            raise ManifestError(f"unknown manifest schema {data.get('schema')!r}")
        a, f, r = data["aligner"], data["ffmpeg"], data["refiner"]
        template = a["url_template"]
        if not str(template).startswith("https://"):
            raise ManifestError("aligner url_template must start with https://")
        if not re.fullmatch(r"[0-9a-f]{40}", a["revision"]):
            raise ManifestError("the aligner must be pinned to a full 40-digit commit hash")
        files = []
        for e in a["files"]:
            e = dict(e)
            e["url"] = template.format(repo=a["repo"], revision=a["revision"], name=e["name"])
            if not e.get("size"):
                raise ManifestError(f"aligner/{e['name']}: size is required")
            files.append(_file(e, "aligner", need_hash=True))
        aligner = AlignerSpec(a["repo"], a["revision"], tuple(files))
        if not f["url"].startswith("https://") or not _HEX64.match(f["sha256"]):
            raise ManifestError("ffmpeg needs an https url and a sha256")
        ffmpeg = FfmpegSpec(str(f["version"]), f["url"], f["sha256"].lower(), int(f["size"]),
                            f.get("platform", "win32"), f.get("license", ""))
        if not _SAFE_NAME.match(ffmpeg.version):
            raise ManifestError("ffmpeg version is not a safe folder name")
        refiner = RefinerSpec(str(r["name"]), tuple(_file(e, "refiner", need_hash=False) for e in r["files"]),
                              r.get("local_dir", ""))
        if refiner.model is None:
            raise ManifestError("refiner: model.pt must be listed")
        v = data.get("vocals")
        vocals = None
        if v is not None:
            vocals = VocalsSpec(str(v["name"]), _file(v["file"], "vocals", need_hash=True), v.get("local_path", ""))
            if not vocals.file.url or not vocals.file.size:
                raise ManifestError("vocals: the file needs a url and a size")
        return Manifest(aligner, ffmpeg, refiner, {"note": data.get("note", "")}, vocals)
    except (KeyError, TypeError, AttributeError) as e:
        raise ManifestError(f"models.json is incomplete or malformed ({type(e).__name__}: {e})") from e


def load_manifest(path: str | Path | None = None) -> Manifest:
    p = Path(path or os.environ.get(ENV_MANIFEST) or DEFAULT_PATH)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ManifestError(f"cannot read {p}: {e}") from e
    return parse_manifest(data)
