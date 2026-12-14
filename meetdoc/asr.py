"""Speech-to-text with mlx-whisper on Apple Silicon, one VAD chunk at a time."""
import gc
from pathlib import Path

from .audio import SR

STANDARD = "mlx-community/whisper-large-v3-turbo"
# Whisper turbo fine-tuned on Moldovan Romanian by the Guguță project (FraPiz/whisper-large-v3-turbo-
# moldovan-romanian), converted to MLX with scripts/mlx_whisper_convert.py. On unseen Moldovan
# speakers it halves the error (40.4% -> 21.6% WER, results/asr_moldovan_v2_sample600.md); on
# standard Romanian (FLEURS) it is slightly worse (12.2% vs 9.0%).
MOLDOVAN = Path(__file__).resolve().parents[1] / "models" / "whisper-turbo-moldovan-mlx"
ALIASES = {"standard": STANDARD, "moldovan": str(MOLDOVAN)}
DEFAULT_MODEL = "moldovan" if (MOLDOVAN / "weights.safetensors").exists() else "standard"

# Asking for diacritics lowers WER for the standard model on FLEURS (10.5% -> 9.0%), but raises it
# on hard Moldovan audio (40% -> 50%) and does nothing for the fine-tuned model.
BASE_PROMPT = "Transcriere în limba română, cu diacritice corecte: ă, â, î, ș, ț."


def resolve(model: str) -> str:
    return ALIASES.get(model, model)


def capitalize(text: str) -> str:
    """Sentence-case for models that write everything in lower case (the Moldovan fine-tune)."""
    import re
    text = text[:1].upper() + text[1:]
    return re.sub(r"([.!?]\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), text)


def build_prompt(extra=None, language="ro", model=DEFAULT_MODEL):
    """Default prompt (standard model only), plus optional domain terms/names from the user."""
    base = BASE_PROMPT if language == "ro" and resolve(model) == STANDARD else ""
    return " ".join(p for p in (base, extra) if p) or None


def transcribe(audio, chunks, model=DEFAULT_MODEL, language="ro", initial_prompt=None):
    model = resolve(model)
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
            text = capitalize(seg["text"].strip())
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
