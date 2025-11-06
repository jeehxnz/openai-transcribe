#!/usr/bin/env bash
set -euo pipefail

# Resolve script directory (project root)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[whisper-mac-transcriber] Starting setup..."

# Ensure Homebrew is installed
if ! command -v brew >/dev/null 2>&1; then
  echo "Error: Homebrew is not installed. Please install Homebrew from https://brew.sh and re-run this script." >&2
  exit 1
fi

echo "[1/4] Installing ffmpeg via Homebrew (requires sudo if prompted)..."
brew install ffmpeg || true

echo "[2/4] Creating Python virtual environment (.venv) ..."
PYTHON_BIN=${PYTHON_BIN:-python3}
"$PYTHON_BIN" -m venv .venv

echo "[3/4] Activating venv and installing Python packages..."
source .venv/bin/activate
python -m pip install --upgrade pip

# Install PyTorch, torchvision, torchaudio, and OpenAI Whisper
# Default PyTorch wheels for macOS (arm64) include MPS support.
pip install torch torchvision torchaudio
pip install openai-whisper

echo "[4/4] Enabling PyTorch MPS fallback in venv activation..."
ACTIVATE_FILE=".venv/bin/activate"
if ! grep -q "PYTORCH_ENABLE_MPS_FALLBACK" "$ACTIVATE_FILE"; then
  {
    echo ""
    echo "# Enable MPS fallback to CPU for unsupported ops"
    echo "export PYTORCH_ENABLE_MPS_FALLBACK=1"
  } >> "$ACTIVATE_FILE"
fi

echo "\n✅ Setup complete. Usage:"
cat <<'USAGE'

1) Activate the environment (optional; scripts auto-activate):
   source .venv/bin/activate

2) Transcribe an audio file:
   ./transcribe.sh /path/to/audio.mp3 600 small mps

Arguments:
  <audio_path> [chunk_sec=600] [model=small] [device=mps]

USAGE


