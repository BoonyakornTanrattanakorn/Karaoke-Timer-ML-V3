"""The one-file installers: they install the version they were released with."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_installers_have_the_program_version():
    version = re.search(r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert f"$version = '{version}'" in (ROOT / "installer/install.ps1").read_text(encoding="ascii")
    assert f"VERSION={version}\n" in (ROOT / "installer/install.sh").read_text(encoding="ascii")
