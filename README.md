# whisper-mac-transcriber

Simple macOS (Apple Silicon) wrapper to transcribe audio files using OpenAI Whisper with PyTorch MPS acceleration.

## Prerequisites
- macOS on Apple Silicon (M1/M2/M3/M4)
- Homebrew installed (`https://brew.sh`)

## Setup
```bash
cd whisper-mac-transcriber
./setup.sh
```
This will:
- Install `ffmpeg` via Homebrew
- Create `.venv` Python environment
- Install `torch`, `torchvision`, `torchaudio`, and `openai-whisper`
- Enable `PYTORCH_ENABLE_MPS_FALLBACK=1` in venv activation

## Usage
```bash
./transcribe.sh <audio_path> [chunk_sec=600] [model=small] [device=mps]
```
- Brackets indicate optional arguments. Do not type the brackets literally.
- **audio_path**: Path to the input audio (mp3/wav/m4a/etc.)
- **chunk_sec**: If > 0, split audio into chunks of this many seconds (default 600)
- **model**: Whisper model (tiny, base, small, medium, large, etc.). Default `small`
- **device**: `mps` (Apple GPU) or `cpu`. Default `mps`

Outputs are saved to `runs/<basename>/`. For example, `meeting.mp3` creates:
- Per-chunk transcripts: `runs/meeting/chunk_000.txt`, `chunk_001.txt`, ...
- Final concatenated transcript: `runs/meeting/meeting.txt`

## Examples
Transcribe a 45-minute MP3 with 10-minute chunks, small model, on MPS:
```bash
./transcribe.sh ~/Downloads/meeting.mp3 600 small mps
```
Single-shot transcription (no chunking):
```bash
./transcribe.sh ~/Downloads/clip.m4a 0 base mps
```
Force CPU (if MPS not available):
```bash
./transcribe.sh ~/Downloads/meeting.mp3 600 small cpu
```

## Notes
- On Apple Silicon, default PyTorch wheels include MPS support. The script falls back to CPU if MPS is unavailable.
- Large models require more RAM/VRAM; start with `small` or `base` if you see out-of-memory errors.

## OpenAI Audio API (alternative system)

This repo also includes a simple CLI using OpenAI's Audio API for higher-quality cloud transcription or English translation.

### 1) Create your .env

Copy the template and add your key:

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

### 2) Install requirements (in venv or system Python)

```bash
pip install -r requirements.txt
```

### 3) Transcribe

Transcribes in the source language by default.

```bash
python openai_transcribe.py transcribe /path/to/audio.mp3 \
  --model gpt-4o-transcribe \
  --format text \
  --prompt "Lecture about OpenAI and GPT-4.5" \
  -o runs/demo/transcript.txt
```
- **--model**: `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, or `whisper-1`
- **--format**: `json` or `text` for GPT-4o transcribe models; `whisper-1` also supports `srt`, `verbose_json`, `vtt`
- **--prompt**: Optional guidance to improve recognition
- **--stream**: Stream partial results (only for GPT-4o transcribe models)

### 4) Translate to English

```bash
python openai_transcribe.py translate /path/to/german.mp3 -o runs/demo/translation.txt
```
- Uses `whisper-1` under the hood, which only supports translation into English

Notes:
- File size limit is 25 MB for direct uploads. For larger files, split into chunks or use compressed formats as needed.
- Supported input types: mp3, mp4, mpeg, mpga, m4a, wav, webm.
