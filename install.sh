#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

"$PYTHON_BIN" -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install --upgrade pip

echo "Installing PyTorch from $TORCH_INDEX_URL (override via TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 or .../cpu)..."
pip install torch torchaudio --index-url "$TORCH_INDEX_URL"

echo "Installing XTTS-WebUI dependencies..."
pip install -r requirements.txt

echo "Install complete. Run ./start_xtts_webui.sh to launch."
