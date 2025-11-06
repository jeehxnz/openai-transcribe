
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <audio_path> [chunk_sec=600] [model=small] [device=mps]" >&2
  exit 1
fi

AUDIO_PATH="$1"
CHUNK_SEC="${2:-600}"
MODEL_NAME="${3:-small}"
DEVICE_NAME="${4:-mps}"

if [[ ! -f "$AUDIO_PATH" ]]; then
  echo "Error: audio file not found: $AUDIO_PATH" >&2
  exit 1
fi

# Ensure venv exists
if [[ ! -d .venv ]]; then
  echo "Error: .venv not found. Run ./setup.sh first." >&2
  exit 1
fi

source .venv/bin/activate

set +e
python -c "import whisper, torch; print('ok')" >/dev/null 2>&1
PY_DEPS_STATUS=$?
set -e
if [[ $PY_DEPS_STATUS -ne 0 ]]; then
  echo "Error: Required Python packages not found in venv. Re-run ./setup.sh" >&2
  exit 1
fi

BASENAME="$(basename -- "$AUDIO_PATH")"
NAME_NO_EXT="${BASENAME%.*}"
RUN_DIR="runs/$NAME_NO_EXT"
CHUNKS_DIR="$RUN_DIR/chunks"
OUT_DIR="$RUN_DIR"
mkdir -p "$CHUNKS_DIR" "$OUT_DIR"

final_out="$OUT_DIR/$NAME_NO_EXT.txt"
rm -f "$final_out"

echo "[whisper] Input: $AUDIO_PATH"
echo "[whisper] chunk_sec=$CHUNK_SEC model=$MODEL_NAME device=$DEVICE_NAME"
echo "[whisper] Note: Using CPU for Whisper due to MPS sparse tensor limitations"

if [[ "$CHUNK_SEC" -gt 0 ]]; then
  echo "[ffmpeg] Splitting into $CHUNK_SEC-second chunks (16kHz mono WAV)..."
  rm -f "$CHUNKS_DIR/${NAME_NO_EXT}_chunk_*.{mp3,wav,m4a,aac,flac,ogg}" 2>/dev/null || true
  ffmpeg -hide_banner -loglevel error -i "$AUDIO_PATH" -f segment -segment_time "$CHUNK_SEC" -ar 16000 -ac 1 -c:a pcm_s16le "$CHUNKS_DIR/${NAME_NO_EXT}_chunk_%03d.wav"
  # macOS default bash (3.2) lacks 'mapfile'; use portable approach
  echo "DEBUG: Looking for chunks in $CHUNKS_DIR with pattern ${NAME_NO_EXT}_chunk_*.wav"
  echo "DEBUG: About to run ls command..."
  CHUNK_FILES=( $(ls -1 $CHUNKS_DIR/${NAME_NO_EXT}_chunk_*.wav 2>/dev/null | sort) )
  echo "DEBUG: ls command completed, exit code: $?"
  echo "DEBUG: Found ${#CHUNK_FILES[@]} chunk files: ${CHUNK_FILES[*]}"
  if [[ ${#CHUNK_FILES[@]} -eq 0 ]]; then
    echo "Error: No chunks produced. Check ffmpeg and input file." >&2
    exit 1
  fi
else
  # Single chunk: transcode to a normalized WAV to unify flow
  CHUNK_FILES=("$CHUNKS_DIR/${NAME_NO_EXT}_chunk_000.wav")
  ffmpeg -hide_banner -loglevel error -i "$AUDIO_PATH" -ar 16000 -ac 1 -c:a pcm_s16le "${CHUNK_FILES[0]}"
fi

echo "[whisper] Transcribing ${#CHUNK_FILES[@]} chunk(s)..."

INDEX=0
for CHUNK in "${CHUNK_FILES[@]}"; do
  printf -v IDX "%03d" "$INDEX"
  OUT_TXT="$OUT_DIR/${NAME_NO_EXT}_chunk_${IDX}.txt"
  echo "  - Chunk $IDX -> $OUT_TXT"
  python - "$CHUNK" "$OUT_TXT" "$MODEL_NAME" "$DEVICE_NAME" <<'PYCODE'
import sys
from pathlib import Path
import whisper
import torch

chunk_path = Path(sys.argv[1])
out_txt = Path(sys.argv[2])
model_name = sys.argv[3]
device_name = sys.argv[4]

device = device_name
if device_name == 'mps' and not torch.backends.mps.is_available():
    device = 'cpu'
elif device_name == 'mps':
    # Force CPU for Whisper due to MPS sparse tensor limitations
    print('[whisper] MPS detected but forcing CPU due to sparse tensor incompatibility')
    device = 'cpu'

# Try loading on desired device, fallback to CPU on SparseMPS errors
def load_model_with_fallback(name: str, device_preferred: str):
    try:
        return whisper.load_model(name, device=device_preferred)
    except (NotImplementedError, RuntimeError) as exc:
        message = str(exc)
        if device_preferred == 'mps' and ('SparseMPS' in message or 'NotImplementedError' in message or 'sparse' in message.lower()):
            print('[whisper] MPS unsupported op encountered; falling back to CPU for this chunk.')
            return whisper.load_model(name, device='cpu')
        raise

model = load_model_with_fallback(model_name, device)
result = model.transcribe(str(chunk_path), fp16=(device=='mps'))
text = result.get('text', '').strip()
out_txt.write_text(text + "\n", encoding='utf-8')
print(text)
PYCODE
  INDEX=$((INDEX + 1))
done

echo "[whisper] Concatenating chunks -> $final_out"
rm -f "$final_out"
for f in $(ls -1 "$OUT_DIR/${NAME_NO_EXT}_chunk_*.txt" | sort); do
  cat "$f" >> "$final_out"
done

echo "\n✅ Done. Transcript: $final_out"
