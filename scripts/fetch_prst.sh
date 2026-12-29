#!/usr/bin/env bash
# Fetch and unpack PRST v14.0 (static Linux x86-64 binary, GWnum 31.6)
# Usage: bash scripts/fetch_prst.sh [DEST_DIR]
set -euo pipefail
DEST="${1:-.}"
mkdir -p "$DEST"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -sSL -o "$TMP/prst-14.0-linux64.7z" https://github.com/patnashev/prst/releases/download/v14.0/prst-14.0-linux64.7z
if command -v 7z >/dev/null; then
  7z x -y -o"$TMP" "$TMP/prst-14.0-linux64.7z" >/dev/null
elif command -v 7zz >/dev/null; then
  7zz x -y -o"$TMP" "$TMP/prst-14.0-linux64.7z" >/dev/null
else
  echo "Install p7zip-full (7z) or 7zz to extract prst-14.0-linux64.7z" >&2
  exit 1
fi
BIN=$(find "$TMP" -maxdepth 1 -type f -name 'prst_*' | head -n 1)
cp "$BIN" "$DEST/prst"
chmod +x "$DEST/prst"
"$DEST/prst" -v
echo "Installed PRST to $DEST/prst"
