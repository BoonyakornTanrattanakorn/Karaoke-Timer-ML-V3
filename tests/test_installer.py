"""The one-file installers: they install the version they were released with."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = (ROOT / "installer/uika.iss").read_text(encoding="ascii")


def test_installers_have_the_program_version():
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert '#define Version ReadIni(AddBackslash(SourcePath) + "..\\pyproject.toml"' in SETUP
    assert f"VERSION={version}\n" in (ROOT / "installer/install.sh").read_text(encoding="ascii")


def test_setup_holds_every_file_the_launcher_needs():
    files = re.findall(r'^Source: "(.+?)"', SETUP, re.M)
    assert set(files) == {"Uika.cmd", "pyproject.toml", "uv.lock", ".python-version", "README.md", "LICENSE", "src\\*"}
    assert all((ROOT / f).exists() for f in files if "*" not in f)


def test_both_pytorch_builds_are_locked_for_windows_and_linux():
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    for build in ("cpu", "cu132"):
        for system in ("win_amd64", "manylinux_2_28_x86_64"):
            assert re.search(rf"whl/{build}/torch-[\d.]+%2B{build}-cp311-cp311-{system}\.whl", lock), (build, system)
            if build == "cpu":  # the one from PyPI needs the NVIDIA libraries on Linux
                assert re.search(rf"whl/cpu/torchaudio-[\d.]+%2Bcpu-py3-none-{system}\.whl", lock), system


def test_uika_started_by_the_setup_may_use_folder_links():
    """uv makes one for Python. With Inno Setup's default the first start failed with "untrusted mount point"."""
    assert "\nRedirectionGuard=no\n" in SETUP
