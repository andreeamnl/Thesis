"""Speaker labels with pyannote community-1 (needs HF token + accepted model terms once)."""
import gc
import os

import torch

# pyannote.audio 4 sends usage telemetry (model, duration, speaker counts; no audio) to an
# external server by default. Found by scripts/offline_check.py; switched off here.
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"

from .audio import SR

PIPELINE = "pyannote/speaker-diarization-community-1"


def load_pipeline(device="cpu"):
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(PIPELINE)
    pipe.to(torch.device(device))
    return pipe


def diarize(audio, num_speakers=None, device="cpu", pipe=None):
    """Speaker turns for a 16 kHz mono array. Pass `pipe` to reuse a loaded pipeline."""
    own = pipe is None
    if own:
        pipe = load_pipeline(device)
    out = pipe({"waveform": torch.from_numpy(audio)[None], "sample_rate": SR},
               num_speakers=num_speakers)
    ann = getattr(out, "exclusive_speaker_diarization", out)
    turns = [{"start": round(t.start, 2), "end": round(t.end, 2), "speaker": spk}
             for t, _, spk in ann.itertracks(yield_label=True)]
    del out
    if own:
        del pipe
        gc.collect()
    return turns


def assign_speakers(segments, turns):
    """Give each ASR segment the speaker that overlaps it most; rename to 'Vorbitor N'."""
    names = {}
    for seg in segments:
        best, best_ov = None, 0.0
        for t in turns:
            ov = min(seg["end"], t["end"]) - max(seg["start"], t["start"])
            if ov > best_ov:
                best, best_ov = t["speaker"], ov
        if best is not None:
            names.setdefault(best, f"Vorbitor {len(names) + 1}")
            seg["speaker"] = names[best]
        else:
            seg["speaker"] = "Necunoscut"
    return segments
