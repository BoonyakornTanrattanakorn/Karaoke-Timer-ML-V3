"""kugiri.sh (Linux and macOS), run for real with a fake ``uv`` in a scratch copy of the repository."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
unix = pytest.mark.skipif(sys.platform == "win32", reason="shell script")


def test_scripts_ask_for_no_admin_rights_and_use_the_lock_file():
    text = (REPO / "kugiri.sh").read_text(encoding="ascii")
    assert "sync --frozen --inexact --no-dev --extra app" in text
    assert not any(line.strip().startswith("sudo") for line in text.splitlines())
    assert "kugiri.sh" in (REPO / "Kugiri.command").read_text(encoding="ascii")


@pytest.fixture
def box(tmp_path):
    repo = tmp_path / "repo with space"
    repo.mkdir()
    for n in ("kugiri.sh", "Kugiri.command"):
        shutil.copy(REPO / n, repo / n)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("KUGIRI_APP_HOME", "XDG_DATA_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path / "home"), LOG=str(tmp_path / "calls.log"))
    env["PATH"] = f"{fake}:/usr/bin:/bin:/usr/sbin:/sbin"
    (tmp_path / "home").mkdir()
    return type("Box", (), dict(repo=repo, fake=fake, home=tmp_path / "home", log=tmp_path / "calls.log", env=env))


def script(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


def fake_uv(path: Path, rc: int = 0) -> None:
    """Logs its arguments and 'syncs' by making a .venv whose python logs its arguments."""
    script(path, f'echo "uv $* $UV_PYTHON_PREFERENCE" >> "$LOG"\n[ {rc} = 0 ] || exit {rc}\nmkdir -p .venv/bin\n'
                 'printf \'#!/bin/sh\\necho "python $*" >> "$LOG"\\n\' > .venv/bin/python\nchmod +x .venv/bin/python\n')


def run(box, *args, name="kugiri.sh"):
    return subprocess.run(["sh", str(box.repo / name), *args], cwd="/", env=box.env, capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)


@unix
@pytest.mark.parametrize("name", ["kugiri.sh", "Kugiri.command"])
def test_uv_on_path_syncs_and_starts_the_app(box, name):
    fake_uv(box.fake / "uv")
    r = run(box, name=name)
    assert r.returncode == 0, r.stdout + r.stderr
    assert box.log.read_text().splitlines() == ["uv sync --frozen --inexact --no-dev --extra app only-managed",
                                                "python -m kugiri.app"]


@unix
def test_options_go_to_the_app(box):
    fake_uv(box.fake / "uv")
    assert run(box, "--song", "a b.mp3").returncode == 0
    assert box.log.read_text().splitlines()[-1] == "python -m kugiri.app --song a b.mp3"


@unix
def test_missing_uv_is_installed_into_kugiris_own_folder(box, tmp_path):
    if shutil.which("uv", path=box.env["PATH"]):
        pytest.skip("uv is installed system-wide")
    fake_uv(tmp_path / "uvstub")
    # a fake curl plays the official installer: curl -LsSf URL -o FILE
    script(box.fake / "curl", f'echo "curl $2" >> "$LOG"\ncat > "$4" <<E\necho "path=\\$UV_NO_MODIFY_PATH" >> "$LOG"\n'
                              f'mkdir -p "\\$UV_INSTALL_DIR"\ncp "{tmp_path / "uvstub"}" "\\$UV_INSTALL_DIR/uv"\nE\n')
    r = run(box)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (box.home / ".local" / "share" / "kugiri" / "uv" / "uv").exists()
    lines = box.log.read_text().splitlines()
    assert lines[:2] == ["curl https://astral.sh/uv/install.sh", "path=1"] and lines[-1] == "python -m kugiri.app"


@unix
def test_failures_are_explained(box):
    fake_uv(box.fake / "uv", rc=1)
    r = run(box)
    assert r.returncode == 1 and "Could not install the program's parts" in r.stdout and "Step 3" not in r.stdout


@unix
def test_offline_start_uses_what_is_already_installed(box):
    fake_uv(box.fake / "uv")
    assert run(box).returncode == 0
    fake_uv(box.fake / "uv", rc=2)
    r = run(box)
    assert r.returncode == 0 and "Starting what is already installed" in r.stdout
    assert box.log.read_text().splitlines()[-1] == "python -m kugiri.app"
