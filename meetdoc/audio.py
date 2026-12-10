"""Load any audio file as 16 kHz mono float32.

wav/flac/ogg/mp3 are read by libsndfile. Everything else (m4a, mp4, aac, webm...)
goes through ffmpeg: the system one if installed, otherwise the static binary
shipped with the imageio-ffmpeg package, so nothing extra has to be installed.
"""
from math import gcd
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000

# Container formats libsndfile can't open; skip straight to ffmpeg for these.
FFMPEG_EXTS = {".m4a", ".mp4", ".aac", ".mov", ".webm", ".wma", ".3gp", ".amr", ".opus"}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError("No ffmpeg found. Run `uv sync` (installs imageio-ffmpeg) "
                           "or convert the file to WAV.") from e


def _load_ffmpeg(path: str) -> np.ndarray:
    proc = subprocess.run(
        [ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path,
         "-vn", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        msg = proc.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg couldn't decode {path}: {msg[-1] if msg else 'unknown error'}")
    data = np.frombuffer(proc.stdout, np.float32).copy()
    if data.size == 0:
        raise RuntimeError(f"{path} has no audio track.")
    return data


def load_audio(path: str) -> np.ndarray:
    from pathlib import Path

    if Path(path).suffix.lower() in FFMPEG_EXTS:
        return _load_ffmpeg(path)
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return _load_ffmpeg(path)
    data = data.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    return data
