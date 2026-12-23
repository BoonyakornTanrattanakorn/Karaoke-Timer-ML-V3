#!/bin/sh
# Uika installer for Linux and macOS (no administrator rights). Type  sh install.sh  or:
#   curl -LsSf https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/releases/latest/download/install.sh | sh
# It downloads Uika into ~/.local/share/uika/app, adds it to the applications, and starts it.
# Run a newer one to update. Options are passed on to uika.sh (--setup-only: install everything, open no window).
VERSION=0.3.0
URL="https://github.com/BoonyakornTanrattanakorn/Karaoke-Timer-ML-V3/archive/refs/tags/v$VERSION.tar.gz"

fail() { printf '\n  %s\n' "$@"; exit 1; }

main() {
  APP="${UIKA_APP_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/uika}/app"
  printf '\n  Installing Uika %s into %s\n' "$VERSION" "$APP"
  TEMP="$(mktemp -d)" || exit 1
  trap 'rm -rf "$TEMP"' EXIT
  if command -v curl >/dev/null 2>&1; then curl -LsSf "$URL" -o "$TEMP/uika.tar.gz"
  elif command -v wget >/dev/null 2>&1; then wget -qO "$TEMP/uika.tar.gz" "$URL"
  else fail "Please install curl first (for example: sudo apt install curl) and run this again."
  fi || fail "Could not download Uika. Please check your internet connection and try again."
  mkdir "$TEMP/files" && tar -xzf "$TEMP/uika.tar.gz" -C "$TEMP/files" --strip-components=1 &&
    [ -f "$TEMP/files/uika.sh" ] || fail "The download is damaged. Please try again."
  # An update replaces the program's own files and keeps .venv, so only what changed is downloaded
  mkdir -p "$APP" && rm -rf "$APP/src" && cp -R "$TEMP/files/." "$APP/" || fail "Could not write to $APP"
  rm -rf "$TEMP"

  # Up to 0.2.1 the app was called Kugiri: remove that program and its shortcut. Uika takes over the models.
  OLD="${XDG_DATA_HOME:-$HOME/.local/share}/kugiri/app"
  if [ -z "${UIKA_APP_HOME:-}" ] && [ -d "$OLD" ]; then
    rm -rf "$OLD" "$HOME/Applications/Kugiri.command" "${XDG_DATA_HOME:-$HOME/.local/share}/applications/kugiri.desktop"
  fi

  if [ "$(uname -s)" = Darwin ]; then
    LINK="$HOME/Applications/Uika.command"
    mkdir -p "$HOME/Applications" && printf '#!/bin/sh\nexec sh "%s/uika.sh"\n' "$APP" > "$LINK" && chmod +x "$LINK" &&
      printf '  From now on start Uika with %s\n' "$LINK"
  else
    MENU="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$MENU" && printf '%s\n' '[Desktop Entry]' 'Type=Application' 'Name=Uika' \
      'Comment=Time Japanese karaoke' "Exec=sh \"$APP/uika.sh\"" 'Terminal=true' 'Categories=AudioVideo;' \
      > "$MENU/uika.desktop" &&
      printf '  From now on start Uika from the applications menu, or with: sh "%s/uika.sh"\n' "$APP"
  fi
  exec sh "$APP/uika.sh" "$@"
}
main "$@"
