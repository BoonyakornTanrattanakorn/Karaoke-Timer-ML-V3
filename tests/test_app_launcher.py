"""Kugiri.cmd, run for real with a fake ``uv`` and a fake ``pythonw`` in a scratch copy of the repository.

Covers the control flow of the launcher (find / install uv, sync with the frozen, non-dev options, start the app
without a console, keep errors on screen). It cannot test the real uv installer or a real sync."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "Kugiri.cmd"
pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows batch file")


def test_launcher_has_windows_line_endings_and_no_admin_steps():
    raw = LAUNCHER.read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") > 50
    text = raw.decode("ascii")  # plain ASCII: runs in any console code page
    assert "--frozen" in text and "--inexact" in text and "--no-dev" in text and "--extra app" in text
    assert "runas" not in text.lower() and "-Verb" not in text


@pytest.fixture
def box(tmp_path):
    repo = tmp_path / "repo with space"
    repo.mkdir()
    shutil.copy(LAUNCHER, repo / "Kugiri.cmd")
    fake = tmp_path / "fakebin"
    fake.mkdir()
    prof = tmp_path / "profile"
    (prof / "AppData" / "Local").mkdir(parents=True)
    log = tmp_path / "calls.log"
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("KUGIRI_APP_HOME", "PYTHONPATH")}
    env.update(USERPROFILE=str(prof), LOCALAPPDATA=str(prof / "AppData" / "Local"), FAKE_LOG=str(log))
    # a PATH with the system directories (cmd, where, timeout) but no uv
    sysdir = os.environ.get("SystemRoot", "C:\\Windows")
    env["PATH"] = f"{fake};{sysdir}\\System32;{sysdir}"
    return type("Box", (), dict(repo=repo, fake=fake, prof=prof, log=log, env=env, tmp=tmp_path))


def run(box, timeout=60):
    return subprocess.run(["cmd", "/c", str(box.repo / "Kugiri.cmd")], cwd=str(box.repo), env=box.env, capture_output=True,
                          text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def fake_uv(path: Path, *, sync_rc=0, make_venv=True):
    """uv.cmd: logs its arguments, and 'syncs' by creating .venv\\Scripts\\pythonw.exe (a copy of this python)."""
    venv_py = Path(sys.prefix) / "Scripts" / "python.exe"
    body = [
        "@echo off",
        'echo uv %*>> "%FAKE_LOG%"',
    ]
    if make_venv:
        body += [
            "if not exist .venv\\Scripts mkdir .venv\\Scripts",
            f'copy /y "{venv_py}" .venv\\Scripts\\pythonw.exe >nul',
            f'copy /y "{Path(sys.prefix) / "pyvenv.cfg"}" .venv\\pyvenv.cfg >nul',
        ]
    body.append(f"exit /b {sync_rc}")
    path.write_text("\r\n".join(body) + "\r\n", encoding="ascii")


@pytest.fixture
def started(box):
    """A fake kugiri.app package that records that it was started (PYTHONPATH wins over the real install)."""
    pkg = box.tmp / "fakepkg" / "kugiri" / "app"
    pkg.mkdir(parents=True)
    (pkg.parent / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    marker = box.tmp / "started.txt"
    (pkg / "__main__.py").write_text(f"import sys\nopen(r'{marker}', 'w').write(' '.join(sys.argv) + ' ' + str(sys.stdout is None))\n")
    box.env["PYTHONPATH"] = str(box.tmp / "fakepkg")
    return marker


@pytest.mark.skipif(sys.prefix == sys.base_prefix, reason="needs a virtual environment to copy")
def test_uv_on_path_syncs_frozen_and_starts_the_app(box, started):
    fake_uv(box.fake / "uv.cmd")
    r = run(box)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = box.log.read_text().splitlines()
    assert calls == ["uv sync --frozen --inexact --no-dev --extra app"]
    assert "Step 1 of 3: uv found" in r.stdout and "Step 3 of 3" in r.stdout
    import time

    for _ in range(100):  # the app is started detached ("start"): give it a moment
        if started.exists():
            break
        time.sleep(0.1)
    assert started.exists() and started.read_text().startswith("-c") is False
    assert (box.repo / ".venv" / "kugiri-sync-ok").exists()


def test_missing_uv_is_installed_for_the_user_and_then_used(box):
    # a fake 'powershell' plays the official installer: it drops uv.cmd where the launcher looks
    target = box.prof / "AppData" / "Local" / "Kugiri" / "uv"
    (box.fake / "powershell.cmd").write_text(
        "@echo off\r\n" 'echo powershell %*>> "%FAKE_LOG%"\r\n'
        f'echo UV_INSTALL_DIR=%UV_INSTALL_DIR% UV_NO_MODIFY_PATH=%UV_NO_MODIFY_PATH% >> "%FAKE_LOG%"\r\n'
        f'if not exist "{target}" mkdir "{target}"\r\n'
        f'copy /y "{box.tmp / "uvstub.exe"}" "{target}\\uv.exe" >nul\r\n', encoding="ascii")
    # uv.exe cannot be faked by a script (the launcher looks for uv.exe), so this test stops at the call to it
    (box.tmp / "uvstub.exe").write_bytes((Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32" / "whoami.exe").read_bytes())
    r = run(box)
    log = box.log.read_text()
    assert "powershell" in log and "irm https://astral.sh/uv/install.ps1 | iex" in log
    assert f"UV_INSTALL_DIR={target}" in log and "UV_NO_MODIFY_PATH=1" in log  # per-user folder, PATH untouched
    assert "Step 1 of 3: installing uv" in r.stdout and "Step 2 of 3" in r.stdout
    assert (target / "uv.exe").exists()


def test_installer_failure_stays_on_screen(box):
    (box.fake / "powershell.cmd").write_text("@echo off\r\nexit /b 1\r\n", encoding="ascii")
    r = run(box)
    assert r.returncode == 1 and "Could not install uv" in r.stdout and "Press any key" in r.stdout


def test_sync_failure_is_explained_and_waits(box):
    fake_uv(box.fake / "uv.cmd", sync_rc=1, make_venv=False)
    r = run(box)
    assert r.returncode == 1
    assert "Could not install the program's parts" in r.stdout and "Press any key" in r.stdout
    assert "Step 3 of 3" not in r.stdout


@pytest.mark.skipif(sys.prefix == sys.base_prefix, reason="needs a virtual environment to copy")
def test_offline_start_uses_what_is_already_installed(box, started):
    fake_uv(box.fake / "uv.cmd")
    assert run(box).returncode == 0  # first run installs
    box.log.unlink()
    fake_uv(box.fake / "uv.cmd", sync_rc=2, make_venv=False)  # now uv fails (no internet)
    r = run(box)
    assert r.returncode == 0 and "Starting what is already installed" in r.stdout and "Step 3 of 3" in r.stdout
