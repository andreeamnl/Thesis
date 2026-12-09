"""Speech-to-text with mlx-whisper on Apple Silicon, one VAD chunk at a time."""
import gc

from .audio import SR

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


def transcribe(audio, chunks, model=DEFAULT_MODEL, language="ro", initial_prompt=None):
    import mlx.core as mx
    import mlx_whisper

    segments = []
    for i, (start, end) in enumerate(chunks):
        piece = audio[int(start * SR):int(end * SR)]
        out = mlx_whisper.transcribe(
            piece, path_or_hf_repo=model, language=language, initial_prompt=initial_prompt,
            condition_on_previous_text=False, verbose=None,
        )
        for seg in out["segments"]:
            text = seg["text"].strip()
            if text:
                segments.append({"start": round(start + seg["start"], 2),
                                 "end": round(min(start + seg["end"], end), 2), "text": text})
        print(f"  ASR chunk {i + 1}/{len(chunks)}", flush=True)

    # Free the Whisper weights before the next stage (8 GB machines).
    from mlx_whisper.transcribe import ModelHolder
    ModelHolder.model = None
    gc.collect()
    mx.clear_cache()
    return segments
