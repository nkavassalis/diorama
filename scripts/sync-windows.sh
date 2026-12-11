#!/usr/bin/env bash
# Dev helper: copies the source to a Windows test machine over SSH and runs a command there.
#   WIN_HOST=user@host WIN_KEY=~/.ssh/key scripts/sync-windows.sh [powershell script to run after]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WIN_HOST:?set WIN_HOST=user@host}"
KEY=(-o BatchMode=yes)
[ -n "${WIN_KEY:-}" ] && KEY+=(-i "$WIN_KEY")
DEST=${WIN_DIR:-C:/Users/${WIN_HOST%@*}/src/diorama}
tar -czf /tmp/diorama-src.tgz --exclude=./target --exclude=./.git --exclude='*.onnx*' --exclude='./out*' .
scp -q "${KEY[@]}" /tmp/diorama-src.tgz "$WIN_HOST:$DEST/src.tgz"
ssh "${KEY[@]}" "$WIN_HOST" "cd $DEST; tar -xzf src.tgz; if (\$?) { del src.tgz } else { exit 1 }"
if [ $# -gt 0 ]; then
  scp -q "${KEY[@]}" "$1" "$WIN_HOST:$DEST/run.ps1"
  ssh "${KEY[@]}" "$WIN_HOST" "cd $DEST; powershell -NoProfile -ExecutionPolicy Bypass -File run.ps1"
fi
