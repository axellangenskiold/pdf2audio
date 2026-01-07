#!/usr/bin/env python3

import sys
import fitz
import tempfile
import textwrap
import wave
import json
from pathlib import Path
from pydub import AudioSegment
from piper import PiperVoice

VOICE_PATH = "voices/en_US-lessac-medium.onnx"
VOICE_CONFIG = "voices/en_US-lessac-medium.onnx.json"
CHUNK_SIZE = 2000

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text.strip()

def split_text(text, chunk_size):
    return textwrap.wrap(text, chunk_size)

def audiochunk_to_bytes(chunk):
    """
    Convert Piper AudioChunk to raw PCM bytes.
    Handles all known Piper versions.
    """
    # Most recent versions
    if hasattr(chunk, "pcm"):
        return chunk.pcm

    # Some versions expose numpy array
    if hasattr(chunk, "samples"):
        return chunk.samples.tobytes()

    # Some expose raw audio bytes
    if hasattr(chunk, "audio"):
        audio = chunk.audio
        return audio.tobytes() if hasattr(audio, "tobytes") else audio

    # Last resort: inspect __dict__
    for v in vars(chunk).values():
        if hasattr(v, "tobytes"):
            return v.tobytes()
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)

    raise RuntimeError(
        f"Unsupported Piper AudioChunk format: {chunk.__dict__}"
    )

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 pdf2audio.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1]).expanduser().resolve()
    output_mp3 = pdf_path.with_suffix(".mp3")

    print(f"Extracting text from: {pdf_path.name}")
    text = extract_text(pdf_path)

    print("Splitting text into chunks...")
    chunks = split_text(text, CHUNK_SIZE)

    print("Loading Piper voice (ONNX Runtime, macOS-native)...")
    voice = PiperVoice.load(VOICE_PATH)

    with open(VOICE_CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sample_rate = cfg["audio"]["sample_rate"]
    channels = 1
    sample_width = 2  # int16 PCM

    audio = AudioSegment.empty()

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, text_chunk in enumerate(chunks):
            wav_path = Path(tmpdir) / f"chunk_{i}.wav"
            print(f"Generating audio chunk {i+1}/{len(chunks)}")

            pcm_frames = []
            for chunk in voice.synthesize(text_chunk):
                pcm_frames.append(audiochunk_to_bytes(chunk))

            pcm_bytes = b"".join(pcm_frames)

            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(channels)
                wf.setsampwidth(sample_width)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)

            audio += AudioSegment.from_wav(wav_path)

    print(f"Exporting MP3: {output_mp3.name}")
    audio.export(output_mp3, format="mp3", bitrate="192k")

    print("Done.")

if __name__ == "__main__":
    main()