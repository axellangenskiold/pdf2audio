#!/usr/bin/env python3

import sys
import tempfile
import textwrap
import urllib.request
from pathlib import Path

import fitz  # PyMuPDF
from pydub import AudioSegment
from TTS.api import TTS

# =========================
# CONFIG
# =========================

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

CHUNK_SIZE = 1800
PAUSE_MS = 250
TARGET_DBFS = -16.0

ASSETS_DIR = Path(__file__).parent / "assets"
VOICE_REF = ASSETS_DIR / "voice_ref.wav"

# Public-domain English voice (stable, Hugging Face hosted)
VOICE_URL = (
    "https://huggingface.co/datasets/openslr/openslr/resolve/main/"
    "SLR12/clean/84/121123/84-121123-0000.flac"
)

# =========================
# HELPERS
# =========================

def ensure_voice_ref():
    ASSETS_DIR.mkdir(exist_ok=True)

    if VOICE_REF.exists():
        return

    print("Downloading default voice reference...")

    tmp_flac = ASSETS_DIR / "voice_ref.flac"

    req = urllib.request.Request(
        VOICE_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urllib.request.urlopen(req) as r:
        tmp_flac.write_bytes(r.read())

    # Convert FLAC → WAV using pydub/ffmpeg
    audio = AudioSegment.from_file(tmp_flac)
    audio = audio.set_channels(1).set_frame_rate(22050)
    audio.export(VOICE_REF, format="wav")

    tmp_flac.unlink()

def extract_text(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    pages = [page.get_text() for page in doc]
    text = "\n".join(pages).strip()
    return text.replace("\u00ad", "")

def split_text(text: str, chunk_size: int):
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""

    for p in paragraphs:
        if len(current) + len(p) + 1 <= chunk_size:
            current = (current + " " + p).strip()
        else:
            if current:
                chunks.append(current)
            if len(p) <= chunk_size:
                current = p
            else:
                chunks.extend(textwrap.wrap(p, chunk_size))
                current = ""
    if current:
        chunks.append(current)

    return chunks

def normalize(audio: AudioSegment, target_dbfs: float) -> AudioSegment:
    if audio.dBFS == float("-inf"):
        return audio
    return audio.apply_gain(target_dbfs - audio.dBFS)

# =========================
# MAIN
# =========================

def main():
    if len(sys.argv) != 2:
        print("Usage: python pdf2audio.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1]).expanduser().resolve()
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    ensure_voice_ref()

    output_mp3 = pdf_path.with_suffix(".mp3")

    print(f"Extracting text from: {pdf_path.name}")
    text = extract_text(pdf_path)

    print("Splitting text into chunks...")
    chunks = split_text(text, CHUNK_SIZE)
    print(f"Chunks: {len(chunks)}")

    print("Loading XTTS v2 (CPU mode)...")
    tts = TTS(model_name=MODEL_NAME, progress_bar=False)

    try:
        tts.to("cpu")
    except Exception:
        pass

    combined = AudioSegment.silent(duration=0)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        for i, chunk in enumerate(chunks, start=1):
            wav_path = tmpdir / f"chunk_{i:04d}.wav"
            print(f"Generating audio chunk {i}/{len(chunks)}")

            tts.tts_to_file(
                text=chunk,
                file_path=str(wav_path),
                speaker_wav=str(VOICE_REF),
                language="en",
            )

            seg = AudioSegment.from_wav(wav_path)
            seg = normalize(seg, TARGET_DBFS)
            combined += seg + AudioSegment.silent(duration=PAUSE_MS)

    print(f"Exporting MP3: {output_mp3.name}")
    combined.export(output_mp3, format="mp3", bitrate="192k")

    print("Done.")

if __name__ == "__main__":
    main()