"""``python -m uika.app --song S --lyrics L --out O``: the same setup and pipeline as the window, no window.

Meant for testing and scripting. Missing downloads are fetched first (with progress on stderr), kanji lyrics are
converted (the converted lines are printed, since there is nobody to check them), then the song is timed.
Exit code: 0 ok, 1 the job failed, 2 setup failed, 130 cancelled.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from uika.app import guidelines as GL
from uika.app import lyrics as LY
from uika.app import provision as PV
from uika.app import refiner as RF
from uika.app import store
from uika.app.download import human_bytes
from uika.app.errors import Cancelled, UserError
from uika.app.manifest import ManifestError, load_manifest
from uika.app.worker import Engine, Job, Msg, log_line
from uika.output.ass_writer import add_prop_arguments, props_from_args


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m uika.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--song", type=Path, help="audio or video file (anything ffmpeg reads)")
    ap.add_argument("--lyrics", type=Path, help="text file, one lyric line per line (romaji, kana or kanji)")
    ap.add_argument("--out", type=Path, help="the .ass file to write")
    ap.add_argument("--device", choices=("auto", "gpu", "cpu"), default=None, help="default: from the settings file")
    ap.add_argument("--refiner", default=None, help="Stage B model.pt (default: automatic)")
    ap.add_argument("--try-harder", action=argparse.BooleanOptionalAction, default=None,
                    help="listen again to the voice alone if many lines are doubtful; needs one more download "
                         "(141 MB) and more time (default: from the settings file; if not chosen there, on "
                         "with a graphics card that is fast enough)")
    ap.add_argument("--overwrite", action="store_true", help="replace --out if it exists")
    ap.add_argument("--setup-only", action="store_true", help="download what is missing and stop")
    ap.add_argument("--check-only", action="store_true", help="say what is missing (no download) and stop")
    ap.add_argument("--verbose", action="store_true",
                    help="also print the details the window shows with 'Show details': device, models, time per step, "
                         "progress, log records of the program's parts")
    ap.add_argument("--no-km-rules", action="store_true",
                    help="do not follow the Karaoke Mugen guide (spelling of the lyrics, layout of the file)")
    ap.add_argument("--accept-suggestions", action="store_true",
                    help="also take the spelling changes the guide only suggests")
    add_prop_arguments(ap)  # --title, --timing-by, ...: the script properties written to the .ass file
    return ap


class _Printer:
    def __init__(self, stream=None, verbose: bool = False):
        self.s = stream or sys.stderr
        self.verbose = verbose
        self.last: dict[str, int] = {}
        self.pct = -1

    def progress(self, key: str, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 0
        step = 1 if self.s and self.s.isatty() else 10
        if pct // step != self.last.get(key, -1) // step or done == total:
            self.last[key] = pct
            end = "\r" if self.s.isatty() and done != total else "\n"
            print(f"  {PV.LABELS.get(key, key)}: {pct}% ({human_bytes(done)} of {human_bytes(total)})",
                  end=end, file=self.s, flush=True)

    def post(self, m: Msg) -> None:
        if m.kind == "stage":
            print(f"[{m['index']}/{m['total']}] {m['text']}", file=self.s, flush=True)
        elif m.kind == "log" and not m.get("step") and (self.verbose or not m.get("verbose")):
            if self.verbose:
                print(f"    {log_line(m.get('t') or time.time(), m.get('level', 'info'), m['text'])}", file=self.s, flush=True)
            else:
                print(f"    {m['text']}", file=self.s, flush=True)
        elif m.kind == "bar" and self.verbose:
            pct = int(100 * m["value"])
            if pct // 10 != self.pct // 10 or pct == 100:  # every tenth of the bar
                self.pct = pct
                print(f"    progress {pct}%", file=self.s, flush=True)


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if st is not None and hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    home = store.app_home()
    store.adopt_old_home(home)
    try:
        manifest = load_manifest()
    except ManifestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    settings = store.load_settings(home)
    explicit = RF.explicit_setting(settings.refiner_path, a.refiner)
    harder = settings.wants_harder(a.device) if a.try_harder is None else a.try_harder
    pr = _Printer(verbose=a.verbose)
    cancel = threading.Event()
    try:
        status = PV.check_setup(home, manifest, explicit, vocals=harder)
        if a.check_only:
            for it in status.items.values():
                print(f"{it.label}: {'ready' if it.ready else 'missing'} - {it.detail}")
            print(PV.summary_line(status))
            return 0 if status.ready else 2
        if status.missing:
            print(PV.summary_line(status), file=sys.stderr)
            res = PV.run_setup(home, manifest, explicit_refiner=explicit, progress=pr.progress, cancel=cancel,
                               vocals=harder)
            for key, err in res.errors.items():
                print(f"error: {PV.LABELS[key]}: {err}", file=sys.stderr)
            if not res.ok:
                return 2
            status = PV.check_setup(home, manifest, explicit, vocals=harder)
        if a.setup_only or not (a.song or a.lyrics or a.out):
            print("Setup is complete." if status.ready else "Setup is not complete.")
            return 0 if status.ready else 2
        if not (a.song and a.lyrics and a.out):
            print("error: --song, --lyrics and --out are all needed", file=sys.stderr)
            return 1
        if a.out.exists() and not a.overwrite:
            print(f"error: {a.out} exists (use --overwrite)", file=sys.stderr)
            return 1
        prepared = LY.prepare_lyrics(LY.read_text_file(a.lyrics))
        sung_as: dict[str, str] = {}
        if not a.no_km_rules:
            prepared = GL.apply_guidelines(prepared)
            if a.accept_suggestions:
                sung_as = GL.readings([s for ln in prepared.lines for s in ln.suggestions])
                prepared = GL.accept_all(prepared)
        for ln in prepared.lines:
            if ln.changed:
                print(f"  {ln.note}: {ln.original!r} -> {ln.text!r}" if ln.text else f"  {ln.note}", file=sys.stderr)
            if not a.accept_suggestions:
                for s in ln.suggestions:
                    print(f"  suggestion: {s.old} -> {s.new} ({s.why})", file=sys.stderr)
            if ln.warn:
                print(f"  warning: {ln.text!r}: {ln.warn}", file=sys.stderr)
        from uika.app.provision import aligner_ready_dir
        from uika.app.ffmpeg import find_ffmpeg

        ff = find_ffmpeg(home, manifest.ffmpeg)
        al = aligner_ready_dir(home, manifest)
        if ff is None or al is None:
            print("error: ffmpeg or the aligner model is missing", file=sys.stderr)
            return 2
        job = Job(a.song, prepared.sung, a.out, ff, al, a.device or settings.device, status.refiner.path,
                  status.refiner.note, props_from_args(a), km_rules=not a.no_km_rules, readings=sung_as,
                  vocals=status.vocals)
        result = Engine().run(job, post=pr.post, cancel=cancel)
    except Cancelled:
        print("cancelled", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        cancel.set()
        print("cancelled", file=sys.stderr)
        return 130
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        if e.detail:
            print(e.detail[-600:], file=sys.stderr)
        return 1
    print(f"wrote {result.out}")
    print(result.summary() + f" Fine timing: {'used' if result.refined else 'not used'}. Device: {result.device}.")
    for n in result.notes:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
