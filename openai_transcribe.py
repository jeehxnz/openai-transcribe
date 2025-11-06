#!/usr/bin/env python3
import argparse
import logging
import os
import subprocess
import sys
import json
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def resolve_env():
    logger.info("Loading environment variables...")
    load_dotenv(override=False)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is not set. Create .env from .env.example.")
        raise SystemExit("OPENAI_API_KEY is not set. Create .env from .env.example.")
    base_url = os.getenv("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    logger.info("OpenAI client initialized successfully")
    return client


def get_file_size_mb(file_path: Path) -> float:
    return file_path.stat().st_size / (1024 * 1024)


def get_audio_duration_seconds(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def setup_output_structure(audio_path: Path) -> tuple[Path, Path, Path]:
    logger.info(f"Setting up output structure for: {audio_path.name}")
    basename = audio_path.stem
    run_dir = Path("runs") / basename
    chunks_dir = run_dir / "chunks"
    out_dir = run_dir
    logger.info(f"Creating directories: {run_dir}, {chunks_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output structure created successfully")
    return run_dir, chunks_dir, out_dir


def chunk_audio_file(audio_path: Path, chunks_dir: Path, chunk_duration: int = 600) -> list[Path]:
    logger.info(f"Chunking audio file: {audio_path}")
    base_name = audio_path.stem
    chunk_pattern = chunks_dir / f"{base_name}_chunk_%03d.wav"

    # NOTE: added -y
    cmd = [
        "ffmpeg", "-y",
        "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path),
        "-f", "segment",
        "-segment_time", str(chunk_duration),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(chunk_pattern),
    ]

    logger.info(f"Running ffmpeg command: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info("ffmpeg chunking completed successfully")
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg failed with return code {e.returncode}")
        logger.error(f"stderr: {e.stderr}")
        raise RuntimeError(f"ffmpeg failed: {e.stderr}")

    chunks = sorted(chunks_dir.glob(f"{base_name}_chunk_*.wav"))
    logger.info(f"Found {len(chunks)} chunks: {[c.name for c in chunks]}")
    if not chunks:
        raise RuntimeError("No chunks were created")
    return chunks


def transcribe_single_file(
    client: OpenAI,
    audio_path: Path,
    model: str,
    response_format: str,
    prompt: Optional[str],
    stream: bool,
):
    logger.info(f"Transcribing single file: {audio_path.name} with model {model}")

    if stream:
        logger.info("Using streaming transcription...")
        stream_iter = client.audio.transcriptions.create(
            model=model,
            file=open(audio_path, "rb"),
            response_format=response_format,
            prompt=prompt or "",
            stream=True,
        )
        full_text = []
        for event in stream_iter:
            chunk = getattr(event, "text", None) or str(event)
            if chunk:
                print(chunk, end="", flush=True)
                full_text.append(chunk)
        print()
        logger.info("Streaming transcription completed")
        return "".join(full_text)
    else:
        logger.info("Using non-streaming transcription...")
        try:
            res = client.audio.transcriptions.create(
                model=model,
                file=open(audio_path, "rb"),
                response_format=response_format,
                prompt=prompt or None,
            )
            logger.info("Transcription API call completed successfully")
            text = getattr(res, "text", str(res))
            logger.info(f"Transcription result length: {len(text)} characters")
            return text
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise


def transcribe_file(
    client: OpenAI,
    audio_path: Path,
    model: str,
    response_format: str,
    prompt: Optional[str],
    stream: bool,
    output_dir: Optional[Path] = None,
):
    logger.info(f"Starting transcription of: {audio_path}")
    file_size_mb = get_file_size_mb(audio_path)
    logger.info(f"File size: {file_size_mb:.1f}MB")

    run_dir, chunks_dir, out_dir = setup_output_structure(audio_path)
    if output_dir:
        out_dir = output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    basename = audio_path.stem

    # convert to wav first so duration check is on the final audio we send
    if audio_path.suffix.lower() not in [".wav"]:
        logger.info(f"Converting {audio_path.suffix} to WAV format...")
        wav_path = chunks_dir / f"{basename}_chunk_000.wav"
        # NOTE: added -y here too
        cmd = [
            "ffmpeg", "-y",
            "-hide_banner", "-loglevel", "error",
            "-i", str(audio_path),
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
            str(wav_path),
        ]
        logger.info(f"Running ffmpeg conversion: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, capture_output=True)
        audio_path = wav_path
        logger.info("Audio conversion completed")

    # now check duration
    try:
        duration_sec = get_audio_duration_seconds(audio_path)
        logger.info(f"Audio duration: {duration_sec:.1f} seconds")
    except Exception as e:
        logger.warning(f"Could not probe duration, falling back to size-only check: {e}")
        duration_sec = None

    MAX_MODEL_SECONDS = 1400  # from API error
    CHUNK_SECONDS = 1200

    need_chunk_by_duration = duration_sec is not None and duration_sec > MAX_MODEL_SECONDS
    need_chunk_by_size = file_size_mb > 25

    if need_chunk_by_duration or need_chunk_by_size:
        if need_chunk_by_duration:
            logger.info(
                f"Audio duration {duration_sec:.1f}s exceeds {MAX_MODEL_SECONDS}s. Chunking..."
            )
        else:
            logger.info(f"File size ({file_size_mb:.1f}MB) exceeds 25MB. Chunking...")

        chunks = chunk_audio_file(audio_path, chunks_dir, chunk_duration=CHUNK_SECONDS)
        logger.info(f"Created {len(chunks)} chunks")

        all_text = []
        for i, chunk_path in enumerate(chunks):
            logger.info(f"Transcribing chunk {i+1}/{len(chunks)}: {chunk_path.name}")
            chunk_text = transcribe_single_file(
                client, chunk_path, model, response_format, prompt, stream
            )
            all_text.append(chunk_text)

            chunk_txt_path = out_dir / f"{basename}_chunk_{i:03d}.txt"
            chunk_txt_path.write_text(chunk_text, encoding="utf-8")
            logger.info(f"Saved chunk transcript: {chunk_txt_path}")

        final_text = "\n\n".join(all_text)
        final_txt_path = out_dir / f"{basename}.txt"
        final_txt_path.write_text(final_text, encoding="utf-8")
        logger.info(f"✅ Done. Combined transcript: {final_txt_path}")
        return final_text

    # else: short enough → single call
    logger.info("Starting transcription (single file)...")
    text = transcribe_single_file(client, audio_path, model, response_format, prompt, stream)
    final_txt_path = out_dir / f"{basename}.txt"
    final_txt_path.write_text(text, encoding="utf-8")
    logger.info(f"✅ Done. Transcript: {final_txt_path}")
    return text


def translate_file(client: OpenAI, audio_path: Path):
    res = client.audio.translations.create(
        model="whisper-1",
        file=open(audio_path, "rb"),
    )
    return getattr(res, "text", str(res))


def main():
    logger.info("Starting OpenAI transcription script")
    parser = argparse.ArgumentParser(description="Transcribe or translate audio with OpenAI Audio API")
    sub = parser.add_subparsers(dest="command", required=True)

    p_trans = sub.add_parser("transcribe", help="Transcribe audio in source language")
    p_trans.add_argument("audio", type=Path, help="Path to audio file (mp3/mp4/mpeg/mpga/m4a/wav/webm)")
    p_trans.add_argument(
        "--model",
        default="gpt-4o-transcribe",
        choices=["gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"],
        help="ASR model",
    )
    p_trans.add_argument(
        "--format",
        dest="response_format",
        default="json",
        choices=["json", "text", "srt", "verbose_json", "vtt"],
        help="Response format. Newer models support json/text; others for whisper-1 only.",
    )
    p_trans.add_argument("--prompt", default=None, help="Optional prompt to guide transcription")
    p_trans.add_argument("--stream", action="store_true", help="Stream transcription output (not supported on whisper-1)")
    p_trans.add_argument("-o", "--output", type=Path, default=None, help="Write transcript to file")

    p_transl = sub.add_parser("translate", help="Translate audio to English (whisper-1)")
    p_transl.add_argument("audio", type=Path, help="Path to audio file")
    p_transl.add_argument("-o", "--output", type=Path, default=None, help="Write transcript to file")

    args = parser.parse_args()
    logger.info(f"Command: {args.command}")
    logger.info(f"Audio file: {args.audio}")

    if args.command == "transcribe" and args.stream and args.model == "whisper-1":
        logger.error("Streaming is not supported with whisper-1. Remove --stream or use a GPT-4o transcribe model.")
        print("Streaming is not supported with whisper-1. Remove --stream or use a GPT-4o transcribe model.", file=sys.stderr)
        sys.exit(2)

    audio_path: Path = args.audio
    if not audio_path.exists():
        logger.error(f"Audio not found: {audio_path}")
        print(f"Audio not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    logger.info("Resolving environment and initializing client...")
    client = resolve_env()

    if args.command == "transcribe":
        text = transcribe_file(
            client=client,
            audio_path=audio_path,
            model=args.model,
            response_format=args.response_format,
            prompt=args.prompt,
            stream=args.stream,
            output_dir=args.output.parent if args.output else None,
        )
        if args.output and args.output != Path("runs") / audio_path.stem / f"{audio_path.stem}.txt":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Also saved to: {args.output}")
    else:
        text = translate_file(client=client, audio_path=audio_path)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved: {args.output}")
        else:
            print(text)


if __name__ == "__main__":
    main()
