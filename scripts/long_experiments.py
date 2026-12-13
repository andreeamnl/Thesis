"""One pass vs. chunked filling on long meetings (data/long, from make_long_meetings.py).

Modes:
  onepass-8k   the whole transcript with an 8k context (Ollama silently drops what doesn't fit)
  onepass-fit  the whole transcript with a context big enough for it (up to 32k tokens)
  chunked      parts of ~2500 words with an 8k context, then merged
  chunked600   the same with parts of ~600 words (any chunkedN works)

For each run: facts found / invented (after the grounding check, Gemma 3 as checker),
fill time and peak Ollama memory. Results: results/long_meetings.md (+ .json).

  uv run python scripts/long_experiments.py
  uv run python scripts/long_experiments.py --only L15_0 --modes chunked
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from score_documents import score_meeting  # noqa: E402

from meetdoc import llm  # noqa: E402
from meetdoc.grounding import ground  # noqa: E402
from meetdoc.templates import load_template  # noqa: E402

TOK_PER_WORD = 1.7  # measured for gemma3 on Romanian


class PeakMemory:
    """Polls Ollama's /api/ps for the loaded model size (weights + KV cache)."""

    def __init__(self):
        self.peak, self._stop = 0, False
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            try:
                for m in requests.get("http://localhost:11434/api/ps", timeout=2).json().get("models", []):
                    self.peak = max(self.peak, m.get("size", 0))
            except Exception:
                pass
            time.sleep(1)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join()


def run(name, mode, model, out_dir):
    text = (Path("data/long") / f"{name}.txt").read_text(encoding="utf-8")
    meeting = json.loads((Path("data/long") / f"{name}.facts.json").read_text(encoding="utf-8"))
    tpl = load_template("minutes")
    cache = out_dir / f"{name}.{mode}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    words = len(text.split())
    t = time.time()
    with PeakMemory() as mem:
        if mode.startswith("chunked"):
            size = int(mode.removeprefix("chunked") or 2500)  # "chunked" = 2500 words, "chunked600" = 600
            raw = llm.fill_template_chunked(tpl, text, model, num_ctx=8192, chunk_words=size)
        else:
            ctx = 8192 if mode == "onepass-8k" else min(32768, int(words * TOK_PER_WORD / 1024 + 3) * 1024)
            raw = llm.fill_template(tpl, text, model, num_ctx=ctx)
    secs = time.time() - t
    data, rep = ground(tpl, raw, text, llm_model="gemma3:latest")
    res = {"meeting": name, "mode": mode, "words": words, "secs": round(secs), "peak_gb": round(mem.peak / 2**30, 2),
           "score": score_meeting(meeting, data), "dropped": len(rep["dropped"]), "raw": raw}
    cache.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    s = res["score"]
    print(f"{name} {mode}: tasks {s['tasks']['found']}/{s['tasks']['gold']}, decisions "
          f"{s['decisions']['found']}/{s['decisions']['gold']}, invented "
          f"{s['tasks']['invented'] + s['decisions']['invented']}, {secs:.0f}s, {res['peak_gb']} GB", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma3:latest")
    ap.add_argument("--modes", default="onepass-8k,onepass-fit,chunked")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out_dir = Path("runs/long_exp") / a.model.replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name.removesuffix(".txt") for p in Path("data/long").glob("*.txt"))
    results = [run(n, m, a.model, out_dir) for n in names if not a.only or n in a.only
               for m in a.modes.split(",")]

    rows = {}
    for r in results:
        minutes = int(r["meeting"][1:3])
        k = (minutes, r["mode"])
        agg = rows.setdefault(k, {"tf": 0, "tg": 0, "df": 0, "dg": 0, "inv": 0, "traps": 0, "secs": [], "gb": []})
        s = r["score"]
        agg["tf"] += s["tasks"]["found"]; agg["tg"] += s["tasks"]["gold"]
        agg["df"] += s["decisions"]["found"]; agg["dg"] += s["decisions"]["gold"]
        agg["inv"] += s["tasks"]["invented"] + s["decisions"]["invented"]
        agg["traps"] += s["tasks"]["traps"] + s["decisions"]["traps"]
        agg["secs"].append(r["secs"]); agg["gb"].append(r["peak_gb"])
    md = [f"# Long meetings: one pass vs. chunked ({a.model}, MacBook Air M1 8 GB)", "",
          "2 meetings per length (3 scripted meetings inside VoxPopuli filler). After the grounding check.",
          "Peak memory = Ollama's loaded model (weights + context cache).", "",
          "| Length | Mode | Tasks found | Decisions found | Invented | Traps | Fill time | Peak memory |",
          "|---|---|---|---|---|---|---|---|"]
    for (minutes, mode), g in sorted(rows.items()):
        md.append(f"| {minutes} min | {mode} | {100 * g['tf'] / g['tg']:.0f}% ({g['tf']}/{g['tg']}) | "
                  f"{100 * g['df'] / g['dg']:.0f}% ({g['df']}/{g['dg']}) | {g['inv']} | {g['traps']} | "
                  f"{sum(g['secs']) / len(g['secs']) / 60:.1f} min | {max(g['gb']):.1f} GB |")
    Path("results/long_meetings.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
