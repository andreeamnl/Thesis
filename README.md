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

wav/flac/mp3/ogg are read directly; m4a/mp4/aac/webm go through ffmpeg. If ffmpeg isn't
installed, the static binary from the `imageio-ffmpeg` package is used, so nothing extra is needed.

## Keeping the LLM honest

Small models like to invent tasks and decisions. Every list item and table row the LLM
writes must come with a verbatim quote from the transcript, and `meetdoc/grounding.py` then:

1. drops items whose quote can't be found in the transcript (fuzzy, diacritics-insensitive),
   and stamps the kept ones with their minute in the recording;
2. resets names, dates, owners and deadlines to "nespecificat" when they were never spoken
   (`literal` in the template);
3. asks the model once more, per task/decision, whether the quoted passage really states it
   (`verify` in the template; skip with `--no-verify`).

Everything removed is listed in `runs/<recording>/<template>.<llm>.grounding.json`.

## Templates

`meetdoc/templates/*.yaml`. Each field is `text`, `list` or `table` (with columns).
The YAML becomes a JSON schema, so the LLM must return exactly those fields.
Add a new document type by copying a YAML file.

## Test data (no manual work)

```bash
uv run python scripts/make_fleurs_mix.py data/fleurs_ro --n 8   # multi-voice clip from FLEURS ro
uv run meetdoc data/test_mix.wav
uv run python scripts/score_asr.py runs/test_mix/transcript.json data/test_mix.ref.json
uv run python scripts/asr_experiments.py --limit 20             # Whisper setups (drop --limit: hours)
uv run python scripts/diar_experiments.py make && uv run python scripts/diar_experiments.py run
uv run python -m pytest tests                                    # grounding checks, no models needed
```

## First results (MacBook Air M1, 8 GB, 105 s FLEURS test mix)

| Stage | Time | Notes |
|---|---|---|
| VAD + Whisper turbo | ~40 s | WER 2.5%, CER 0.6% |
| pyannote (CPU) | ~150 s | `--device mps` crashes on this setup; CPU is slow (~1.4× real time) |
| gemma3 4B fill | ~90-200 s | valid JSON; first version invented 2 "tasks", none after the grounding changes |

Full experiments: [`results/asr_fleurs_test.md`](results/asr_fleurs_test.md) (Whisper, 883 FLEURS
test clips: turbo + a diacritics prompt, now the default, gives 9.4% WER at 0.24× real time) and
[`results/diarization_vox.md`](results/diarization_vox.md) (pyannote on 12 VoxPopuli meetings:
5.9% DER with the speaker count given, 9.0% without).

Peak memory about 1.6 GB for the Python process (Ollama runs separately and unloads after use).
