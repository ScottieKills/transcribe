# transcribe

Transcribe speech from audio, video or a media URL supported by FFmpeg. Inference runs locally on the CPU using faster-whisper and INT8 quantization.

Install FFmpeg and uv, then run either command from this directory. The first run may download Python, dependencies and model weights.

```sh
uv run --script transcribe.py recording.wav
./transcribe.py video.mp4 medium pt > transcript.txt
```

The optional second argument selects the model (default `medium`). The third sets the language, such as `pt` or `en`. Omit it to detect the language from the first chunk that produces text.

The script prints timestamped text to stdout and a final summary to stderr. FFmpeg streams audio into memory in chunks of up to ten minutes. The script looks for quiet points near chunk boundaries, though continuous speech can split mid-word. Timestamps are relative to the start of the recording.
