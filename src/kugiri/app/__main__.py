"""Entry point: ``python -m kugiri.app`` opens the window; with --song/--lyrics/--out it runs without one."""

from __future__ import annotations

import os
import sys


def _fix_streams() -> None:
    """Under pythonw.exe sys.stdout / stderr are None, and some libraries write to them: point them at the log."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    from kugiri.app import store

    try:
        p = store.log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        f = open(p, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        f = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = f
    if sys.stderr is None:
        sys.stderr = f


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    _fix_streams()
    # models are loaded from the app folder; after setup nothing here needs the network
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    headless_flags = ("--song", "--lyrics", "--out", "--setup-only", "--check-only", "-h", "--help")
    if any(a.split("=")[0] in headless_flags for a in args):
        from kugiri.app.headless import main as headless_main

        return headless_main(args)
    from kugiri.app.gui import run_gui

    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
