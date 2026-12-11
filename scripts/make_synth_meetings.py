"""Render the scripted test meetings in eval/meetings/*.json to audio with local Romanian TTS.

Each script lists speakers (with a voice), the turns, and the facts the meeting
really contains (participants, decisions, tasks, ...). The audio plus a
who-spoke-when reference go to data/synth/<name>.wav / .ref.json, so the same
meetings score ASR (WER), speaker labels (DER) and the generated documents.

Voices (all offline):
  ioana, ioana_low   macOS `say -v Ioana` (female), the second one pitched down
  mihai, mihai_high  Piper ro_RO-mihai-medium (male), the second one pitched up
  mms                Meta MMS-TTS Romanian (facebook/mms-tts-ron)

  uv run python scripts/make_synth_meetings.py            # all scripts
  uv run python scripts/make_synth_meetings.py m01 m02    # some
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from meetdoc.audio import SR, ffmpeg_exe, load_audio

SCRIPTS = Path("eval/meetings")
OUT = Path("data/synth")
PIPER_MODEL = Path("data/tts_voices/ro_RO-mihai-medium.onnx")
PITCH = {"ioana_low": 0.90, "mihai_high": 1.10}  # pitch factor for the variant voices

_mms = None


def tts_say(text, path):
    subprocess.run(["say", "-v", "Ioana", "-o", str(path), "--data-format=LEI16@16000", text], check=True)


def tts_piper(text, path):
    if not PIPER_MODEL.exists():
        raise SystemExit(f"Missing {PIPER_MODEL}: download ro_RO-mihai-medium.onnx (+ .json) "
                         "from huggingface.co/rhasspy/piper-voices")
    piper = Path(sys.executable).parent / "piper"
    subprocess.run([str(piper), "-m", str(PIPER_MODEL), "-f", str(path)], input=text.encode(),
                   check=True, capture_output=True)


def spell_numbers(text):
    """MMS skips digits, so read them out: 15 -> cincisprezece, 120.000 -> o sută douăzeci de mii."""
    import re

    from num2words import num2words
    return re.sub(r"\d+(?:\.\d{3})*", lambda m: num2words(int(m.group().replace(".", "")), lang="ro"), text)


def tts_mms(text, path):
    global _mms
    import torch
    text = spell_numbers(text)
    if _mms is None:
        from transformers import AutoTokenizer, VitsModel
        _mms = (VitsModel.from_pretrained("facebook/mms-tts-ron"),
                AutoTokenizer.from_pretrained("facebook/mms-tts-ron"))
    model, tok = _mms
    torch.manual_seed(0)
    with torch.no_grad():
        w = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
    sf.write(path, w, model.config.sampling_rate)


def pitch(path, factor):
    out = path.with_name(path.stem + "_p.wav")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path), "-af",
                    f"asetrate={SR}*{factor},aresample={SR},atempo={1 / factor:.4f}", str(out)], check=True)
    return out


def speak(text, voice, tmp: Path) -> np.ndarray:
    path = tmp / "turn.wav"
    base = voice.split("_")[0]
    {"ioana": tts_say, "mihai": tts_piper, "mms": tts_mms}[base](text, path)
    if voice in PITCH:
        path = pitch(path, PITCH[voice])
    a = load_audio(str(path))
    return a / max(1e-3, float(np.abs(a).max())) * 0.8  # even loudness across voices


def render(script: Path):
    s = json.loads(script.read_text(encoding="utf-8"))
    voices = {sp["name"]: sp["voice"] for sp in s["speakers"]}
    rng = random.Random(script.stem)
    parts, ref, t = [], [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for turn in s["turns"]:
            a = speak(turn["text"], voices[turn["speaker"]], Path(tmp))
            ref.append({"start": round(t, 2), "end": round(t + len(a) / SR, 2),
                        "speaker": turn["speaker"], "text": turn["text"]})
            gap = rng.uniform(0.3, 0.9)
            parts += [a, np.zeros(int(gap * SR), np.float32)]
            t += len(a) / SR + gap
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / f"{script.stem}.wav", np.concatenate(parts), SR)
    (OUT / f"{script.stem}.ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    print(f"{script.stem}: {t / 60:.1f} min, {len(ref)} turns, {len(voices)} speakers")


def main():
    names = sys.argv[1:]
    scripts = sorted(SCRIPTS.glob("*.json"))
    for p in scripts:
        if not names or p.stem in names:
            render(p)


if __name__ == "__main__":
    main()
