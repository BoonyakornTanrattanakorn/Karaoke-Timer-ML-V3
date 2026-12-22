#!/bin/sh
# Kugiri launcher for Linux and macOS: run  sh kugiri.sh
#   1. finds uv (installs it into Kugiri's own folder if missing; no administrator rights)
#   2. installs the program's parts from the lock file (uv sync --frozen, no dev tools)
#   3. opens the Kugiri window; options (--song, --lyrics, --out, ...) run it without a window
cd "$(dirname "$0")" || exit 1

say() { printf '  %s\n' "$@"; }
fail() { echo; say "$@"; exit 1; }

echo; say "Kugiri" "------"; echo

if [ "$(uname -s)" = Darwin ]; then
  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != 1 ]; then
    fail "Kugiri needs a Mac with Apple Silicon (M1 or newer): PyTorch, the AI library it" \
         "uses, is no longer made for Macs with an Intel processor."
  fi
  if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    fail "Kugiri needs macOS 14 or newer."
  fi
fi

# ---------------------------------------------------------------- 1. uv
KHOME="${KUGIRI_APP_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/kugiri}"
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
  say "Step 1 of 3: installing uv, the tool that sets up Python for Kugiri." \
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
say "Step 2 of 3: checking the program's parts." \
    "The first time this is a big download (mostly PyTorch) and can take a while." \
    "Later starts take a few seconds."
echo
# only-managed: a Python from the Linux distribution often comes without the window toolkit (tkinter)
# --inexact: only add what is missing, so a developer's checkout keeps its other tools
if UV_PYTHON_PREFERENCE=only-managed "$UV" sync --frozen --inexact --no-dev --extra app; then
  echo ok > .venv/kugiri-sync-ok
elif [ -f .venv/kugiri-sync-ok ] && [ -x .venv/bin/python ]; then
  # No internet is fine when everything was installed by an earlier run.
  echo; say "Could not check for updates (no internet?). Starting what is already installed."
else
  fail "Could not install the program's parts. The messages above say why. Common causes:" \
       "  - no internet connection, or a firewall blocking downloads" \
       "  - not enough free disk space (15 GB free is a safe amount)" \
       "Fix that and run this again; it continues where it stopped."
fi

# ---------------------------------------------------------------- 3. window
echo; say "Step 3 of 3: opening Kugiri. Keep this window open while you use it."
exec .venv/bin/python -m kugiri.app "$@"
