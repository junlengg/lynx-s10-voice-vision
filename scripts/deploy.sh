#!/usr/bin/env bash
# Run on the LAPTOP. Copies staged artefacts to the robot and extracts them.
set -euo pipefail

ROBOT="${1:?usage: deploy.sh user@<robot-host>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE=/tmp/voice-ctl-dist

[ -n "$(ls -A "$ROOT/dist" 2>/dev/null)" ] || { echo "dist/ is empty - run fetch_assets.sh first" >&2; exit 1; }

echo "=== staging to $ROBOT:$STAGE ==="
ssh "$ROBOT" "rm -rf $STAGE && mkdir -p $STAGE"
scp -q -r "$ROOT/dist/." "$ROBOT:$STAGE/"
scp -q "$ROOT/scripts/install_on_robot.sh" "$ROOT/scripts/rundown_test.sh" "$ROBOT:$STAGE/"

echo "=== extracting on robot ==="
ssh "$ROBOT" "bash $STAGE/install_on_robot.sh"
