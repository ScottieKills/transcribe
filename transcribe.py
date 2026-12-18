#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.3", "faster-whisper==1.2.1"]
# ///
"""transcribe.py AUDIO [MODEL] [LANG]
Transcribe a file or URL supported by FFmpeg (including HLS) on the CPU.
MODEL defaults to medium. Omit LANG to detect it automatically, or use e.g. pt or en.
"""
import shutil
import subprocess
import sys
from contextlib import closing

import numpy as np

RATE = 16_000
CHUNK_SECONDS = 600


def audio_chunks(path):
    """Stream mono PCM into NumPy, bypassing PyAV's file decoder."""
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
        "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            pending = b""
            limit = CHUNK_SECONDS * RATE * 2
            while True:
                data = pending + process.stdout.read(limit + 2 - len(pending))
                pcm = np.frombuffer(data, dtype="<i2")
                if len(data) > limit:
                    # Prefer a quiet 100 ms interval in the last ten seconds.
                    window = RATE // 10
                    search_start = (CHUNK_SECONDS - 10) * RATE
                    tail = pcm[search_start:-1].reshape(-1, window)
                    quietest = np.abs(tail.astype(np.float32)).mean(axis=1).argmin()
                    cut = search_start + quietest * window + window // 2
                    pending = data[cut * 2:]
                    pcm = pcm[:cut]
                else:
                    pending = b""
                    if process.wait():
                        sys.exit("FFmpeg failed to decode the input.")
                if not data:
                    break
                yield pcm.astype(np.float32) / 32768.0
                if not pending:
                    break
        finally:
            if process.poll() is None:
                process.kill()


def main():
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        return
    if not 2 <= len(sys.argv) <= 4:
        sys.exit(__doc__)
    if not shutil.which("ffmpeg"):
        sys.exit("Install FFmpeg and make it available on PATH.")

    from faster_whisper import WhisperModel

    model_name = sys.argv[2] if len(sys.argv) > 2 else "medium"
    language = sys.argv[3] if len(sys.argv) > 3 else None
    model = None
    samples = 0
    first_speech = None
    with closing(audio_chunks(sys.argv[1])) as chunks:
        for audio in chunks:
            if model is None:
                model = WhisperModel(model_name, device="cpu", compute_type="int8")
            segments, info = model.transcribe(
                audio, language=language, task="transcribe", beam_size=5,
                vad_filter=True, condition_on_previous_text=False,
            )
            offset = samples / RATE
            for segment in segments:
                if first_speech is None:
                    first_speech = info
                    language = info.language
                start = offset + min(segment.start, info.duration)
                end = offset + min(segment.end, info.duration)
                print(f"[{start:6.2f}-{end:6.2f}] {segment.text.strip()}", flush=True)
            samples += len(audio)

    if not samples:
        sys.exit("No audio decoded.")
    summary = first_speech or info
    print(
        f"# model={model_name} lang={summary.language} "
        f"prob={summary.language_probability:.2f} dur={samples / RATE:.1f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
