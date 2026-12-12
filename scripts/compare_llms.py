"""One table comparing local LLMs on the scripted meetings (after the grounding check).

Needs score_documents.py results per model and the run logs for timing:

  uv run python scripts/compare_llms.py gemma3:latest=runs/synth_run.log \
      qwen3:4b=runs/synth_qwen3.log rogemma3:4b=runs/synth_rogemma3.log
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_documents import score_meeting  # noqa: E402

CATS = ("tasks", "decisions", "participants", "agenda")


def timings(log: Path):
    """Seconds for the fill step and for the grounding check, per meeting."""
    fill, check = [], []
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("[3/4]"):
            for nxt in lines[i + 1:i + 4]:
                m = re.search(r"done in (\d+)s", nxt)
                if m:
                    fill.append(int(m.group(1)))
                m = re.search(r"values cleared \((\d+)s\)", nxt)
                if m:
                    check.append(int(m.group(1)))
    return fill, check


def main():
    rows = []
    for arg in sys.argv[1:]:
        model, log = arg.split("=", 1)
        tag = model.replace(":", "_")
        tot = {c: dict.fromkeys(("gold", "found", "invented", "traps", "attr_ok", "attr_total"), 0) for c in CATS}
        fields = [0, 0]
        n = 0
        for mp in sorted(Path("eval/meetings").glob("*.json")):
            meeting = json.loads(mp.read_text(encoding="utf-8"))
            p = Path("runs") / mp.stem / f"{meeting['template']}.{tag}.json"
            if not p.exists():
                continue
            n += 1
            res = score_meeting(meeting, json.loads(p.read_text(encoding="utf-8")))
            for c in CATS:
                if c in res:
                    for k in tot[c]:
                        tot[c][k] += res[c][k]
            fields[0] += sum(res["fields"].values())
            fields[1] += len(res["fields"])
        fill, check = timings(Path(log))
        rows.append((model, n, tot, fields, fill, check))

    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
    md = ["# Three small LLMs on 16 scripted Romanian meetings", "",
          "After the grounding check, with Gemma 3 as the second-pass checker for every model",
          "(scripts/reground.py); same transcripts and speaker labels for all models; Ollama, 4-bit,",
          "MacBook Air M1 8 GB. Recall = share of the true items found; invented = items matching no true fact.", "",
          "| Model | Tasks found | Decisions found | Invented tasks + decisions | Traps taken | Owner/deadline/vote right "
          "| Participants named | Date, place, chair... | Fill time per meeting |",
          "|---|---|---|---|---|---|---|---|---|"]
    for model, n, t, f, fill, check in rows:
        inv = t["tasks"]["invented"] + t["decisions"]["invented"]
        traps = t["tasks"]["traps"] + t["decisions"]["traps"]
        attr = (t["tasks"]["attr_ok"] + t["decisions"]["attr_ok"], t["tasks"]["attr_total"] + t["decisions"]["attr_total"])
        avg = lambda xs: f"{sum(xs) / len(xs):.0f} s" if xs else "–"
        md.append(f"| {model} | {pct(t['tasks']['found'], t['tasks']['gold'])} | "
                  f"{pct(t['decisions']['found'], t['decisions']['gold'])} | {inv} | {traps} | {pct(*attr)} | "
                  f"{pct(t['participants']['found'], t['participants']['gold'])} | {pct(*f)} | {avg(fill)} |")
    md += ["", f"Totals: {rows[0][2]['tasks']['gold']} tasks, {rows[0][2]['decisions']['gold']} decisions, "
           f"{rows[0][2]['participants']['gold']} participants in {rows[0][1]} meetings."]
    out = Path("results/llm_comparison.md")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
