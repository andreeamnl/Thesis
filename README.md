# meetdoc

Offline meeting recording → Romanian minutes / proces-verbal (DOCX).
Runs on a MacBook Air M1 (8 GB). Nothing leaves the machine once models are downloaded.

```
audio ─► Silero VAD ─► mlx-whisper large-v3-turbo (ro) ─► pyannote community-1 (speakers)
      ─► Ollama small LLM + JSON schema from a YAML template ─► python-docx
```

Each stage saves its result in `runs/<recording>/` and frees its model before the
next one loads, so it fits in 8 GB. Rerunning skips finished stages (`--force` redoes them).

## Setup (once)

```bash
uv sync                      # Python deps (Python 3.11)
ollama serve                 # in another tab, if Ollama isn't already running
ollama pull gemma3:4b        # or any small model
uvx hf auth login            # HF token, for speaker labels only
```

For speaker labels, accept the terms of
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) once.
Without that, the pipeline still runs and just skips speakers.

## Use

```bash
uv run meetdoc meeting.wav                          # minuta -> runs/meeting/meeting_minutes.docx
uv run meetdoc meeting.wav -t proces_verbal -o pv.docx
uv run meetdoc meeting.wav --speakers 3 --prompt "Consiliul local, buget, Chișinău"
uv run meetdoc meeting.wav --llm qwen3:4b --force
```

wav/flac/mp3/ogg work directly; m4a/mp4 need `ffmpeg`.

## Templates

`meetdoc/templates/*.yaml`. Each field is `text`, `list` or `table` (with columns).
The YAML becomes a JSON schema, so the LLM must return exactly those fields.
Add a new document type by copying a YAML file.

## Test data (no manual work)

```bash
uv run python scripts/make_fleurs_mix.py data/fleurs_ro --n 8   # multi-voice clip from FLEURS ro
uv run meetdoc data/test_mix.wav
uv run python scripts/score_asr.py runs/test_mix/transcript.json data/test_mix.ref.json
```

## First results (MacBook Air M1, 8 GB, 105 s FLEURS test mix)

| Stage | Time | Notes |
|---|---|---|
| VAD + Whisper turbo | ~40 s | WER 2.5%, CER 0.6% |
| pyannote (CPU) | ~150 s | `--device mps` crashes on this setup; CPU is slow (~1.4× real time) |
| gemma3 4B fill | ~200 s | valid JSON; invented 2 "tasks" not in the audio |

Peak memory about 1.6 GB for the Python process (Ollama runs separately and unloads after use).
