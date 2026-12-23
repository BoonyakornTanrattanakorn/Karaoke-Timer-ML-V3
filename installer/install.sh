#!/bin/sh
# Kugiri installer for Linux and macOS (no administrator rights). Type  sh install.sh  or:
#   curl -LsSf https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/releases/latest/download/install.sh | sh
# It downloads Kugiri into ~/.local/share/kugiri/app, adds it to the applications, and starts it.
# Run a newer one to update. Options are passed on to kugiri.sh (--setup-only: install everything, open no window).
VERSION=0.2.0
URL="https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/archive/refs/tags/v$VERSION.tar.gz"

fail() { printf '\n  %s\n' "$@"; exit 1; }

main() {
  APP="${KUGIRI_APP_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/kugiri}/app"
  printf '\n  Installing Kugiri %s into %s\n' "$VERSION" "$APP"
  TEMP="$(mktemp -d)" || exit 1
  trap 'rm -rf "$TEMP"' EXIT
  if command -v curl >/dev/null 2>&1; then curl -LsSf "$URL" -o "$TEMP/kugiri.tar.gz"
  elif command -v wget >/dev/null 2>&1; then wget -qO "$TEMP/kugiri.tar.gz" "$URL"
  else fail "Please install curl first (for example: sudo apt install curl) and run this again."
  fi || fail "Could not download Kugiri. Please check your internet connection and try again."
  mkdir "$TEMP/files" && tar -xzf "$TEMP/kugiri.tar.gz" -C "$TEMP/files" --strip-components=1 &&
    [ -f "$TEMP/files/kugiri.sh" ] || fail "The download is damaged. Please try again."
  # An update replaces the program's own files and keeps .venv, so only what changed is downloaded
  mkdir -p "$APP" && rm -rf "$APP/src" && cp -R "$TEMP/files/." "$APP/" || fail "Could not write to $APP"
  rm -rf "$TEMP"

  if [ "$(uname -s)" = Darwin ]; then
    LINK="$HOME/Applications/Kugiri.command"
    mkdir -p "$HOME/Applications" && printf '#!/bin/sh\nexec sh "%s/kugiri.sh"\n' "$APP" > "$LINK" && chmod +x "$LINK" &&
      printf '  From now on start Kugiri with %s\n' "$LINK"
  else
    MENU="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$MENU" && printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=Kugiri' \
      'Comment=Time Japanese karaoke' "Exec=sh \"$APP/kugiri.sh\"" 'Terminal=true' 'Categories=AudioVideo;' \
      > "$MENU/kugiri.desktop" &&
      printf '  From now on start Kugiri from the applications menu, or with: sh "%s/kugiri.sh"\n' "$APP"
  fi
  exec sh "$APP/kugiri.sh" "$@"
}
main "$@"
