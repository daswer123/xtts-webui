#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
INSTALL_PLUGINS="${INSTALL_PLUGINS:-0}"

"$PYTHON_BIN" -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install --upgrade pip

echo "Installing PyTorch from $TORCH_INDEX_URL (override via TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 or .../cpu)..."
pip install torch torchaudio --index-url "$TORCH_INDEX_URL"

echo "Installing XTTS-WebUI v2.0.0 core dependencies (FastAPI + xtts-core, no Node.js required)..."
pip install -r requirements.txt

if [ "$INSTALL_PLUGINS" = "1" ]; then
  echo "Installing optional plugins (RVC, OpenVoice, Audio Translate, Denoise)..."
  pip install -r requirements-plugins.txt
fi

echo "Install complete. Run ./start_xtts_webui.sh to launch http://127.0.0.1:8010"
