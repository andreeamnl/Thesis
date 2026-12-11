"""Run meetdoc on every rendered scripted meeting (data/synth/*.wav), then score.

  uv run python scripts/run_synth_meetings.py                 # gemma3, all meetings
  uv run python scripts/run_synth_meetings.py --llm qwen3:4b --no-diarize

Speaker count is given (the scripts know it). Finished stages are reused, so
comparing LLMs later only reruns the LLM step.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="gemma3:latest")
ap.add_argument("--no-diarize", action="store_true")
ap.add_argument("only", nargs="*")
a = ap.parse_args()

for mp in sorted(Path("eval/meetings").glob("*.json")):
    if a.only and mp.stem not in a.only:
        continue
    m = json.loads(mp.read_text(encoding="utf-8"))
    wav = Path("data/synth") / f"{mp.stem}.wav"
    cmd = [sys.executable, "-m", "meetdoc.cli", str(wav), "-t", m["template"], "--llm", a.llm,
           "--speakers", str(len(m["speakers"]))] + (["--no-diarize"] if a.no_diarize else [])
    print(f"== {mp.stem}", flush=True)
    subprocess.run(cmd, check=False)

subprocess.run([sys.executable, "scripts/score_documents.py", "--llm", a.llm])
