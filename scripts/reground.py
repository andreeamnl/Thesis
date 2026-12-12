"""Re-run only the grounding check on saved LLM outputs, with a chosen checker model.

Lets every extraction model be checked by the same judge, so the comparison measures
extraction, not each model's own strictness as a checker. The model's self-checked
result is kept as <template>.<llm>.selfcheck.json.

  uv run python scripts/reground.py --llm qwen3:4b --judge gemma3:latest
"""
import argparse
import json
import shutil
from pathlib import Path

from meetdoc.grounding import ground, summary
from meetdoc.templates import load_template

ap = argparse.ArgumentParser()
ap.add_argument("--llm", required=True)
ap.add_argument("--judge", default="gemma3:latest")
a = ap.parse_args()
tag = a.llm.replace(":", "_")
for mp in sorted(Path("eval/meetings").glob("*.json")):
    m = json.loads(mp.read_text(encoding="utf-8"))
    work = Path("runs") / mp.stem
    raw_p, out_p = work / f"{m['template']}.{tag}.raw.json", work / f"{m['template']}.{tag}.json"
    if not raw_p.exists():
        continue
    self_p = work / f"{m['template']}.{tag}.selfcheck.json"
    if out_p.exists() and not self_p.exists() and a.judge != a.llm:
        shutil.copy(out_p, self_p)
    data, rep = ground(load_template(m["template"]), json.loads(raw_p.read_text(encoding="utf-8")),
                       (work / "transcript.txt").read_text(encoding="utf-8"), llm_model=a.judge)
    out_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / f"{m['template']}.{tag}.grounding.json").write_text(
        json.dumps({**rep, "judge": a.judge}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{mp.stem}: {summary(rep)}", flush=True)
