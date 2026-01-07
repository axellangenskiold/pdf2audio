#!/usr/bin/env python3

import sys
import fitz
import tempfile
import textwrap
from pathlib import Path
from pydub import AudioSegment
from TTS.api import TTS
import torch

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
CHUNK_SIZE = 2000

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text.strip()

def split_text(text, chunk_size):
    return textwrap.wrap(text, chunk_size)

def main():
    if len(sys.argv) != 2:
        print("Usage: python pdf2audio.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1]).expanduser().resolve()
    output_mp3 = pdf_path.with_suffix(".mp3")

    print(f"Extracting text from: {pdf_path.name}")
    text = extract_text(pdf_path)

    print("Splitting text into chunks...")
    chunks = split_text(text, CHUNK_SIZE)

    use_gpu = torch.backends.mps.is_available()
    print(f"Using GPU (MPS): {use_gpu}")

    print("Loading XTTS v2 model...")
    tts = TTS(
        model_name=MODEL_NAME,
        gpu=use_gpu
    )

    audio = AudioSegment.empty()

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, chunk in enumerate(chunks):
            wav_path = Path(tmpdir) / f"chunk_{i}.wav"
            print(f"Generating audio chunk {i+1}/{len(chunks)}")
            tts.tts_to_file(text=chunk, file_path=str(wav_path))
            audio += AudioSegment.from_wav(wav_path)

    print(f"Exporting MP3: {output_mp3.name}")
    audio.export(output_mp3, format="mp3", bitrate="192k")

    print("Done.")

if __name__ == "__main__":
    main()