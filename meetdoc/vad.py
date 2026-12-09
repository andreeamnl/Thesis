"""Silero VAD: find speech regions and group them into <=30 s chunks for Whisper."""
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from .audio import SR


def speech_chunks(audio, max_chunk_s: float = 28.0, max_gap_s: float = 1.5):
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=SR,
                               return_seconds=True, max_speech_duration_s=max_chunk_s)
    chunks = []
    for t in ts:
        s, e = t["start"], t["end"]
        if chunks and s - chunks[-1][1] <= max_gap_s and e - chunks[-1][0] <= max_chunk_s:
            chunks[-1][1] = e
        else:
            chunks.append([s, e])
    del model
    return [(round(s, 2), round(e, 2)) for s, e in chunks]
