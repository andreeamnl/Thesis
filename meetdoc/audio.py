"""Load any audio file as 16 kHz mono float32 (no ffmpeg needed for wav/flac/ogg/mp3)."""
from math import gcd
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000


def load_audio(path: str) -> np.ndarray:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        data = data.mean(axis=1)
    except Exception:
        # Formats libsndfile can't read (m4a, mp4...) need ffmpeg.
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"Can't read {path}. Convert it to WAV, or install ffmpeg.")
        out = subprocess.run(
            ["ffmpeg", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
            capture_output=True, check=True,
        ).stdout
        return np.frombuffer(out, np.float32).copy()
    if sr != SR:
        g = gcd(sr, SR)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    return data
