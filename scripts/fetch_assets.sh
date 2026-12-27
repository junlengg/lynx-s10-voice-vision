#!/usr/bin/env bash
# Run on the LAPTOP, not the robot (the robot has no internet).
# Downloads the sherpa-onnx aarch64 runtime plus the zh/en model set into dist/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
SHERPA_VER="2.0.1"
SHERPA_VER_TTS="1.13.2"
API="https://api.github.com/repos/k2-fsa/sherpa-onnx/releases"

mkdir -p "$DIST"

die() { echo "ERROR: $*" >&2; exit 1; }

fetch() { # $1 = url, $2 = output filename ; resumable
  local out="$DIST/$2" rc
  echo "-> $2"
  curl -fL -C - --retry 5 --retry-delay 3 --retry-all-errors -m 3600 -o "$out" "$1"
  rc=$?
  [ $rc -eq 0 ] && return 0
  if [ $rc -eq 33 ] && [ -s "$out" ]; then
    echo "   (already complete)"
    return 0
  fi
  die "download failed (curl rc=$rc): $1"
}

asset_url() { # $1 = release tag, $2 = name substring
  local tag="$1" pat="$2" page url
  for page in 1 2 3 4 5; do
    url=$(curl -fsL "$API/tags/$tag?per_page=100&page=$page" \
      | python3 -c '
import sys, json
pat = sys.argv[1].lower()
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for a in d.get("assets", []):
    if pat in a["name"].lower():
        print(a["browser_download_url"])
        break
' "$pat")
    if [ -n "$url" ]; then
      echo "$url"
      return 0
    fi
  done
  return 1
}

echo "=== runtime A (ASR): sherpa-onnx $SHERPA_VER, aarch64, CPU ==="
fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VER}/sherpa-onnx-v${SHERPA_VER}-linux-aarch64-shared-cpu.tar.bz2" \
      "sherpa-onnx-v${SHERPA_VER}-linux-aarch64-shared-cpu.tar.bz2"

# v2.x dropped the espeak frontend that Piper voices need, so TTS runs on the
# last 1.x build. Two runtimes, two processes later on.
echo "=== runtime B (TTS): sherpa-onnx $SHERPA_VER_TTS, aarch64, CPU ==="
fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VER_TTS}/sherpa-onnx-v${SHERPA_VER_TTS}-linux-aarch64-shared-cpu.tar.bz2" \
      "sherpa-onnx-v${SHERPA_VER_TTS}-linux-aarch64-shared-cpu.tar.bz2"

echo "=== espeak-ng phonemiser data (must match the runtime, not the distro) ==="
fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/espeak-ng-data.tar.bz2" \
      "espeak-ng-data.tar.bz2"

echo "=== ASR: streaming bilingual zh-en zipformer ==="
ASR=$(asset_url asr-models "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2") \
  || die "no bilingual zh-en streaming zipformer found in release tag asr-models"
fetch "$ASR" "$(basename "$ASR")"

echo "=== TTS: zh ==="
ZH=$(asset_url tts-models "vits-piper-zh_CN-huayan-medium.tar.bz2") \
  || die "zh voice not found in release tag tts-models"
fetch "$ZH" "$(basename "$ZH")"

echo "=== TTS: en ==="
EN=$(asset_url tts-models "vits-piper-en_US-lessac-medium.tar.bz2") \
  || die "en voice not found in release tag tts-models"
fetch "$EN" "$(basename "$EN")"

echo "=== VAD ==="
fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" "silero_vad.onnx"

echo
echo "=== staged in $DIST ==="
ls -lh "$DIST"
echo
echo "next: ./scripts/deploy.sh user@<robot-host>"
