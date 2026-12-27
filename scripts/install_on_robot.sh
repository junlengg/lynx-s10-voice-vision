#!/usr/bin/env bash
# Run ON THE ROBOT.
# Expects all tarballs + models/ to be staged next to this script (see deploy.sh).
set -uo pipefail

PREFIX=${PREFIX:-/var/opt/robot/data/voice-ctl}
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$PREFIX/models"

for tarball in "$SRC"/*.tar.bz2; do
  [ -e "$tarball" ] || continue
  base=$(basename "$tarball")
  echo "extracting $base"
  case "$base" in
    sherpa-onnx-v*)        dest="$PREFIX" ;;          # runtime -> <prefix>/sherpa-onnx-vX
    espeak-ng-data.tar.bz2|vits-*|sherpa-onnx-streaming-*|sherpa-onnx-offline-*)
                           dest="$PREFIX/models" ;;    # acoustic/TTS models -> <prefix>/models
    *)                     dest="$PREFIX" ;;
  esac
  tar -xjf "$tarball" -C "$dest" --no-same-owner 2>/dev/null \
    || tar -xjf "$tarball" -C "$dest" --no-same-owner \
    || { echo "FAILED: $tarball" >&2; exit 1; }
done

if [ -d "$SRC/models" ]; then
  echo "copying model trees"
  cp -a "$SRC/models/." "$PREFIX/models/"
fi

echo
echo "=== runtimes ==="
ls -1d "$PREFIX"/sherpa-onnx-v* 2>/dev/null
echo "=== models ==="
ls -1 "$PREFIX/models"
echo
du -sh "$PREFIX"
echo
echo "next: run ./rundown_test.sh to verify"
