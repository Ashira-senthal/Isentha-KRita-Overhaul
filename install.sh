#!/usr/bin/env bash
# Install (or reinstall) the Krita Overhaul 3D Mannequin docker into Krita.
#
# Symlinks the plugin into Krita's user pykrita folder and switches it on in
# kritarc. Safe to re-run. Run ./setup.sh first if you have not.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYKRITA="${XDG_DATA_HOME:-$HOME/.local/share}/krita/pykrita"
PLUGIN_NAME="mannequin3d"
KRITARC="${XDG_CONFIG_HOME:-$HOME/.config}/kritarc"

say() { printf '%s\n' "$*"; }

say "Project root : $PROJECT_ROOT"
say "pykrita dir  : $PYKRITA"
say ""

if [ ! -f "$PROJECT_ROOT/config/settings.json" ]; then
    say "ERROR: config/settings.json is missing — run this from the project checkout."
    exit 1
fi

if [ ! -x "$PROJECT_ROOT/.venv-helper/bin/python" ]; then
    say "Helper venv missing (.venv-helper). Running ./setup.sh first..."
    "$PROJECT_ROOT/setup.sh"
fi

mkdir -p "$PYKRITA"
rm -rf "$PYKRITA/$PLUGIN_NAME" "$PYKRITA/$PLUGIN_NAME.desktop"
ln -sfn "$PROJECT_ROOT/krita_plugin/$PLUGIN_NAME" "$PYKRITA/$PLUGIN_NAME"
ln -sfn "$PROJECT_ROOT/krita_plugin/$PLUGIN_NAME.desktop" "$PYKRITA/$PLUGIN_NAME.desktop"
# marker used when someone copies the folder instead of symlinking it
printf '%s\n' "$PROJECT_ROOT" > "$PROJECT_ROOT/krita_plugin/$PLUGIN_NAME/project_root.txt"
say "Linked plugin into $PYKRITA"

if pgrep -x krita >/dev/null 2>&1; then
    say ""
    say "NOTE: Krita is running. It rewrites kritarc when it closes, which would undo the"
    say "      enable flag, so the flag was NOT written. Close Krita and re-run ./install.sh,"
    say "      or enable it by hand: Settings > Configure Krita > Python Plugin Manager."
else
    mkdir -p "$(dirname "$KRITARC")"
    touch "$KRITARC"
    key="enable_${PLUGIN_NAME}"
    tmp="$(mktemp)"
    if grep -q "^\[python\]" "$KRITARC"; then
        if grep -q "^${key}=" "$KRITARC"; then
            sed "s/^${key}=.*/${key}=true/" "$KRITARC" > "$tmp"
        else
            sed "/^\[python\]/a\\
${key}=true" "$KRITARC" > "$tmp"
        fi
    else
        cp "$KRITARC" "$tmp"
        printf '\n[python]\n%s=true\n' "$key" >> "$tmp"
    fi
    mv "$tmp" "$KRITARC"
    say "Enabled ${key} in $KRITARC"
fi

cat <<EOF

Done. To use it:
  1. Start Krita.
  2. Settings > Dockers > 3D Mannequin   (or Settings > Configure Krita > Python Plugin Manager
     to check that "3D Mannequin" is ticked).
  3. The docker starts the helper process by itself; the first frame takes a few seconds.

Uninstall:
  rm -rf "$PYKRITA/$PLUGIN_NAME" "$PYKRITA/$PLUGIN_NAME.desktop"
EOF
