#!/bin/sh
# Uika launcher for Linux and macOS: run  sh uika.sh
#   1. finds uv (installs it into Uika's own folder if missing; no administrator rights)
#   2. installs the program's parts from the lock file (uv sync --frozen, no dev tools). PyTorch comes in two builds,
#      for NVIDIA cards (cuda) or for the processor only (cpu); the choice is kept in uika-build.txt.
#   3. opens the Uika window; options (--song, --lyrics, --out, ...) run it without a window
cd "$(dirname "$0")" || exit 1

say() { printf '  %s\n' "$@"; }
fail() { echo; say "$@"; exit 1; }

echo; say "Uika" "----"; echo

if [ "$(uname -s)" = Darwin ]; then
  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != 1 ]; then
    fail "Uika needs a Mac with Apple Silicon (M1 or newer): PyTorch, the AI library it" \
         "uses, is no longer made for Macs with an Intel processor."
  fi
  if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    fail "Uika needs macOS 14 or newer."
  fi
fi

# ---------------------------------------------------------------- 1. uv
KHOME="${UIKA_APP_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/uika}"
find_uv() {
  UV=""
  for u in "$(command -v uv 2>/dev/null)" "$KHOME/uv/uv" "$HOME/.local/bin/uv"; do
    if [ -n "$u" ] && [ -x "$u" ]; then UV="$u"; return 0; fi
  done
  return 1
}
if find_uv; then
  say "Step 1 of 3: uv found."
else
  say "Step 1 of 3: installing uv, the tool that sets up Python for Uika." \
      "This happens once, for your account only (no administrator rights)."
  echo
  INSTALLER="$(mktemp)" || exit 1
  URL=https://astral.sh/uv/install.sh
  if command -v curl >/dev/null 2>&1; then curl -LsSf "$URL" -o "$INSTALLER"
  elif command -v wget >/dev/null 2>&1; then wget -qO "$INSTALLER" "$URL"
  else rm -f "$INSTALLER"; fail "Please install curl first (for example: sudo apt install curl) and run this again."
  fi && UV_INSTALL_DIR="$KHOME/uv" UV_NO_MODIFY_PATH=1 sh "$INSTALLER"
  rm -f "$INSTALLER"
  find_uv || fail "Could not install uv. Please check your internet connection and try again." \
                  "If it keeps failing, install uv yourself from https://docs.astral.sh/uv/ and run this again."
fi

# ---------------------------------------------------------------- 2. packages
# An NVIDIA card this PyTorch can use: RTX 20 / GTX 16 series or newer, as in gpu.py
has_card() {
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
    awk -F. '/^[0-9]+\.[0-9]/ && $1 * 10 + $2 >= 75 { found = 1 } END { exit !found }'
}
BUILD="$(cat uika-build.txt 2>/dev/null)"
ASKED=""
if [ "$BUILD" != cpu ] && [ "$BUILD" != cuda ]; then
  BUILD=cpu
  if [ "$(uname -s)" != Darwin ] && has_card; then
    BUILD=cuda
    # the terminal, not stdin: with "curl ... | sh" that is the installer itself
    if [ $# = 0 ] && (: < /dev/tty) 2>/dev/null; then
      echo
      say "This PC has an NVIDIA graphics card. Which version of Uika do you want?" "" \
          "  1 = Graphics card    about 3.8 GB to download, 7 GB on disk, about 20 seconds per song" \
          "  2 = Processor only   about 0.9 GB to download, 2 GB on disk, 1 to 2 minutes or more per song" ""
      while :; do
        printf '  Type 1 or 2 and press Enter (only Enter = 1): '
        read -r ANSWER < /dev/tty || ANSWER=1
        case "$ANSWER" in
          1 | "") break ;;
          2) BUILD=cpu; break ;;
        esac
      done
      ASKED=1
      echo
    fi
  fi
fi
case "$(uname -s) $BUILD" in
  Darwin*) SIZE="0.3 GB" ;;
  *cuda) SIZE="3.2 GB" ;;
  *) SIZE="0.5 GB" ;;
esac
say "Step 2 of 3: checking the program's parts." \
    "The first time this downloads about $SIZE (mostly PyTorch) and can take a while." \
    "Later starts take a few seconds."
echo
# only-managed: a Python from the Linux distribution often comes without the window toolkit (tkinter)
# --inexact: only add what is missing, so a developer's checkout keeps its other tools
if UV_PYTHON_PREFERENCE=only-managed "$UV" sync --frozen --inexact --no-dev --extra app --extra "$BUILD"; then
  echo ok > .venv/uika-sync-ok
  if [ -n "$ASKED" ]; then echo "$BUILD" > uika-build.txt; fi
  # Changed to the processor version: --inexact leaves the NVIDIA libraries, several GB
  if [ "$BUILD" = cpu ] && [ -d .venv/lib/python3.11/site-packages/nvidia ]; then
    "$UV" pip list --python .venv/bin/python --format freeze 2>/dev/null | sed 's/==.*//' | grep -E '^(nvidia-|cuda-|triton$)' |
      xargs "$UV" pip uninstall --python .venv/bin/python
  fi
elif [ -f .venv/uika-sync-ok ] && [ -x .venv/bin/python ]; then
  # No internet is fine when everything was installed by an earlier run.
  echo; say "Could not check for updates (no internet?). Starting what is already installed."
else
  fail "Could not install the program's parts. The messages above say why. Common causes:" \
       "  - no internet connection, or a firewall blocking downloads" \
       "  - not enough free disk space (15 GB free is a safe amount)" \
       "Fix that and run this again; it continues where it stopped."
fi

# ---------------------------------------------------------------- 3. window
echo; say "Step 3 of 3: opening Uika. Keep this window open while you use it."
exec .venv/bin/python -m uika.app "$@"
