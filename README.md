# meetdoc

Offline meeting recording → Romanian minuta / proces-verbal (DOCX), with a local web app.
Runs on a MacBook Air M1 (8 GB). Nothing leaves the machine once the models are on disk
(checked: 0 outgoing connections, [`results/offline_check.md`](results/offline_check.md)).

```
audio ─► Silero VAD ─► Whisper turbo, fine-tuned for Moldovan Romanian (mlx-whisper)
      ─► pyannote community-1 (who spoke when)
      ─► Gemma 3 4B in Ollama: template → JSON schema, ~600-word parts for long meetings
      ─► grounding check against the transcript ─► python-docx
```

Each stage saves its result in `runs/<recording>/` and frees its model before the
next one loads, so it fits in 8 GB. Rerunning skips finished stages (`--force` redoes them).

## Setup (once)

```bash
uv sync                      # Python deps (Python 3.11)
ollama serve                 # in another tab, if Ollama isn't already running
ollama pull gemma3:4b        # the default LLM
uvx hf auth login            # HF token, for speaker labels only
```

For speaker labels, accept the terms of
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) once.
Without that, the pipeline still runs and just skips speakers.

The Moldovan Whisper (optional, the default when present): download
[FraPiz/whisper-large-v3-turbo-moldovan-romanian](https://huggingface.co/FraPiz/whisper-large-v3-turbo-moldovan-romanian)
and convert it to MLX:

```bash
uv run python -c "from huggingface_hub import snapshot_download as d; print(d('FraPiz/whisper-large-v3-turbo-moldovan-romanian'))"
uv run python scripts/mlx_whisper_convert.py --torch-name-or-path <printed folder> --mlx-path models/whisper-turbo-moldovan-mlx
```

## Use

Web app (record or upload, rename speakers, edit the document, export Word):

```bash
uv run meetdoc-web           # http://127.0.0.1:8765, meetings in ~/meetdoc (MEETDOC_HOME)
```

Command line:

```bash
uv run meetdoc meeting.m4a                          # minuta -> runs/meeting/meeting_minutes.docx
uv run meetdoc meeting.wav -t proces_verbal -o pv.docx
uv run meetdoc meeting.wav --speakers 3 --prompt "Consiliul local, buget, Chișinău"
uv run meetdoc meeting.wav --whisper standard       # plain Whisper turbo instead of the Moldovan one
uv run meetdoc meeting.wav --llm qwen3:4b --force
```

wav/flac/mp3/ogg are read directly; m4a/mp4/aac/webm go through ffmpeg (the static binary
from `imageio-ffmpeg` if ffmpeg isn't installed).

Privacy: the server listens on 127.0.0.1 only; Hugging Face telemetry and pyannote's
usage telemetry (on by default in pyannote.audio 4) are switched off in code.

## Keeping the LLM honest

Small models like to invent tasks and decisions. Every list item and table row the LLM
writes must come with a verbatim quote from the transcript, and `meetdoc/grounding.py` then:

1. drops items whose quote can't be found in the transcript (fuzzy, diacritics-insensitive),
   and stamps the kept ones with their minute in the recording;
2. resets names, dates, owners and deadlines to "nespecificat" when they were never spoken
   (`literal` in the template; numbers may be digits or words);
3. asks the model once more, per task/decision, whether the quoted passage really states it
   (`verify` in the template; `--verify-llm` picks the checker, `--no-verify` skips it).

Everything removed is listed in `runs/<recording>/<template>.<llm>.grounding.json`.
Model output is capped and cut-off JSON is recovered field by field.

## Templates

`meetdoc/templates/*.yaml`. Each field is `text`, `list` or `table` (with columns).
The YAML becomes a JSON schema, so the LLM must return exactly those fields.
Add a new document type by copying a YAML file.

## Results (MacBook Air M1, 8 GB; no manual labelling anywhere)

| What | Data | Result | Details |
|---|---|---|---|
| Speech to text, standard Romanian | FLEURS test, 883 clips | 9.0% WER (turbo + diacritics prompt), 0.24× real time | [asr_fleurs_test](results/asr_fleurs_test.md) |
| Speech to text, Moldovan | Guguță corpus v2, 600 clips, unseen speakers | 40.4% → 21.6% WER with the fine-tuned model | [asr_moldovan_v2_sample600](results/asr_moldovan_v2_sample600.md) |
| Speaker labels | 12 VoxPopuli meetings, 2-4 speakers | 5.9% DER (speaker count given), 9.0% without | [diarization_vox](results/diarization_vox.md) |
| Document facts | 16 scripted meetings with answer keys | Gemma 3: 87% of tasks, 39% of decisions, 4 invented | [llm_comparison](results/llm_comparison.md), [documents_gemma3_latest](results/documents_gemma3_latest.md) |
| Prompt variants | same 16 meetings | clearer decision rules trade tasks for decisions | [prompt_ablation_gemma3](results/prompt_ablation_gemma3.md) |
| Long meetings | 15-90 min | one pass fails past 15 min; 600-word parts keep 53-93% of tasks | [long_meetings](results/long_meetings.md) |
| Offline | full run with a network log | 0 outgoing connections (1 before switching off pyannote telemetry) | [offline_check](results/offline_check.md) |

## Reproducing

```bash
uv run python -m pytest tests                                         # checks that need no models
uv run python scripts/asr_experiments.py                              # FLEURS (data/fleurs_ro), hours
uv run python scripts/asr_experiments.py --parquet data/moldovan_v2 --limit 600
uv run python scripts/diar_experiments.py make && uv run python scripts/diar_experiments.py run
uv run python scripts/make_synth_meetings.py                          # eval/meetings/*.json -> audio
uv run python scripts/run_synth_meetings.py --llm gemma3:latest       # then score_documents.py
uv run python scripts/reground.py --llm qwen3:4b --judge gemma3:latest
uv run python scripts/compare_llms.py gemma3:latest=runs/synth_run.log qwen3:4b=runs/synth_qwen3.log
uv run python scripts/make_long_meetings.py && uv run python scripts/long_experiments.py
uv run python scripts/offline_check.py data/synth/m01_scoala_consiliu.wav --speakers 3
```

Data used: FLEURS Romanian (Google, CC-BY 4.0), VoxPopuli Romanian (Meta, CC0), the Guguță
Moldovan corpora (FraPiz on Hugging Face; source rights reserved, research use only, not
redistributed here). The 16 scripted meetings in `eval/meetings/` are synthetic, read by
offline voices (macOS Ioana, Piper Mihai, Meta MMS).
