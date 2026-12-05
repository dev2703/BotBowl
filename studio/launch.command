#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
rig="${BOTBOWL_RIG:-$HOME/b601 RS}"
export BOTBOWL_RIG="$rig"
export DYLD_FALLBACK_LIBRARY_PATH="$HOME/.local/lib:$HOME/lib:/usr/local/lib:/opt/homebrew/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
python="${BOTBOWL_PYTHON:-$rig/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "Set BOTBOWL_PYTHON to a Python environment with aiohttp, NumPy, Pinocchio and MotorBridge." >&2
  exit 1
fi
mkdir -p build/studio
if ! PYTHONPATH="$PWD/build/studio/packages" "$python" -c 'import mcap.writer' 2>/dev/null; then
  uv pip install --python "$python" --target build/studio/packages 'mcap==1.4.0'
fi
if [[ ! -x build/studio/camera || studio/camera.swift -nt build/studio/camera ]]; then
  swiftc -O -module-cache-path build/studio/module-cache studio/camera.swift -o build/studio/camera
fi
exec "$python" -u studio/app.py "$@"
