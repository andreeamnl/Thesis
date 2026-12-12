"""Score generated documents against the known facts of the scripted meetings.

For each meeting in eval/meetings/*.json, reads what meetdoc produced in
runs/<meeting>/<template>.<llm>.raw.json (straight from the LLM) and .json
(after the grounding check), and counts per category (tasks, decisions, ...):

  recall    gold facts found in the document
  invented  document items that match no gold fact
  traps     invented items that match a proposal that was rejected/postponed/only mentioned
  dups      extra items repeating a gold fact already found
  (items matching the script's "ambiguous" list are defensible either way and not counted)

plus owner/deadline/vote accuracy for found tasks and decisions, and exact
fields (date, chair...). Matching is lexical (shared word stems, diacritics
ignored), so check the per-item log in runs/doc_scores/ when a number looks odd.

  uv run python scripts/score_documents.py                    # default LLM
  uv run python scripts/score_documents.py --llm qwen3:4b
"""
import argparse
import json
import re
from pathlib import Path

from meetdoc.grounding import STOP, norm_words

MATCH = 0.3   # share of the gold item's content stems the generated item must contain


def stems(s: str) -> set[str]:
    return {w[:5] for w in norm_words(s or "") if w not in STOP and len(w) > 2}


def overlap(gen: str, gold: str) -> float:
    g, h = stems(gold), stems(gen)
    if not g or not h:
        return 0.0
    common = len(g & h)
    need = 1 if len(g) <= 2 else 2  # a name: first name or surname is enough
    return max(common / len(g), common / len(h)) if common >= need else 0.0


def missing(v) -> bool:
    return not v or norm_words(v) in ([], ["nespecificat"], ["nespecificata"])


def same_value(gen, gold) -> bool:
    """Owner/deadline/vote: both missing, or the gold's key words are present."""
    if not gold:
        return missing(gen)
    if missing(gen):
        return False
    gd, hd = re.findall(r"\d+", gold), re.findall(r"\d+", gen)
    if gd:  # dates/votes: the first number decides ("9 pentru" = "9 pentru, 0 împotrivă")
        return bool(hd) and hd[0] == gd[0]
    g = stems(gold) or set(norm_words(gold))
    h = stems(gen) | set(norm_words(gen))
    return len(g & h) / len(g) >= 0.5


def score_items(gen_items, gold_items, traps, key_gold, extra_checks, ambiguous=()):
    """Greedy best-match of generated items to gold items."""
    out = {"gold": len(gold_items), "found": 0, "invented": 0, "traps": 0, "dups": 0,
           "attr_ok": 0, "attr_total": 0, "log": []}
    found = set()
    for item in gen_items:
        text = item["_text"]
        best, best_i = 0.0, None
        for i, g in enumerate(gold_items):
            o = overlap(text, key_gold(g))
            if o > best:
                best, best_i = o, i
        trap = max((overlap(text, t) for t in traps), default=0.0)
        amb = max((overlap(text, t) for t in ambiguous), default=0.0)
        if amb >= MATCH and amb > best and amb >= trap:
            out["log"].append(("ambiguous", text, ""))  # defensible either way: not counted
            continue
        if best >= MATCH and best >= trap:
            if best_i in found:
                out["dups"] += 1
                out["log"].append(("dup", text, key_gold(gold_items[best_i])))
                continue
            found.add(best_i)
            out["found"] += 1
            for gen_key, gold_key in extra_checks:
                out["attr_total"] += 1
                ok = same_value(item.get(gen_key), gold_items[best_i].get(gold_key))
                out["attr_ok"] += ok
                if not ok:
                    out["log"].append((f"wrong {gen_key}", item.get(gen_key),
                                       gold_items[best_i].get(gold_key)))
            out["log"].append(("found", text, key_gold(gold_items[best_i])))
        else:
            out["invented"] += 1
            if trap >= MATCH:
                out["traps"] += 1
            out["log"].append(("TRAP" if trap >= MATCH else "invented", text, ""))
    for i, g in enumerate(gold_items):
        if i not in found:
            out["log"].append(("missed", "", key_gold(g)))
    return out


def as_items(v, text_key):
    items = []
    for x in v or []:
        if isinstance(x, str):
            items.append({"_text": x})
        else:
            items.append({**x, "_text": x.get(text_key) or x.get("text", "")})
    return items


def score_meeting(meeting: dict, doc: dict) -> dict:
    f = meeting["facts"]
    traps = f.get("not_decided", [])
    amb = f.get("ambiguous", [])
    res = {}
    if meeting["template"] == "minutes":
        res["tasks"] = score_items(as_items(doc.get("actiuni"), "sarcina"), f.get("tasks", []), traps,
                                   lambda g: g["task"], [("responsabil", "owner"), ("termen", "deadline")], amb)
        dec = [{"decision": d} if isinstance(d, str) else d for d in f.get("decisions", [])]
        res["decisions"] = score_items(as_items(doc.get("decizii"), "text"), dec, traps,
                                       lambda g: g["decision"], [], amb)
        exact = {"data": f.get("date")}
    else:
        res["decisions"] = score_items(as_items(doc.get("hotarari"), "hotarare"), f.get("decisions", []),
                                       traps, lambda g: g["decision"], [("vot", "vote")], amb)
        res["agenda"] = score_items(as_items(doc.get("ordinea_de_zi"), "text"),
                                    [{"item": a} for a in f.get("agenda", [])], [], lambda g: g["item"], [])
        exact = {"data": f.get("date"), "loc": f.get("place"), "presedinte": f.get("chair"),
                 "secretar": f.get("secretary"), "organizatie": f.get("organization")}
    # Participants: a real name counts once; speaker labels (Vorbitor N) are neither found nor invented.
    names = [p for p in doc.get("participanti") or [] if "vorbitor" not in " ".join(norm_words(p))]
    res["participants"] = score_items([{"_text": n} for n in names],
                                      [{"name": p} for p in f.get("participants", [])], [],
                                      lambda g: g["name"], [])
    res["fields"] = {k: same_value(doc.get(k), v) for k, v in exact.items()
                     if k not in f.get("skip_fields", [])}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", default="gemma3:latest")
    ap.add_argument("--meetings", default="eval/meetings")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/documents")
    a = ap.parse_args()

    llm = a.llm.replace(":", "_")
    totals = {}
    logs = Path(a.runs) / "doc_scores"
    logs.mkdir(parents=True, exist_ok=True)
    scored = 0
    for mp in sorted(Path(a.meetings).glob("*.json")):
        meeting = json.loads(mp.read_text(encoding="utf-8"))
        base = Path(a.runs) / mp.stem / f"{meeting['template']}.{llm}"
        for stage, path in (("raw", Path(f"{base}.raw.json")), ("grounded", Path(f"{base}.json"))):
            if not path.exists():
                continue
            res = score_meeting(meeting, json.loads(path.read_text(encoding="utf-8")))
            (logs / f"{mp.stem}.{llm}.{stage}.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            t = totals.setdefault(stage, {})
            for cat, r in res.items():
                if cat == "fields":
                    c = t.setdefault("fields", {"ok": 0, "total": 0})
                    c["ok"] += sum(r.values())
                    c["total"] += len(r)
                    continue
                c = t.setdefault(cat, dict.fromkeys(("gold", "found", "invented", "traps", "dups",
                                                     "attr_ok", "attr_total"), 0))
                for k in c:
                    c[k] += r[k]
        scored += Path(f"{base}.json").exists()

    if not totals:
        raise SystemExit(f"No documents found for {a.llm}. Run meetdoc on data/synth/*.wav first.")
    pct = lambda n, d: f"{100 * n / d:.0f}% ({n}/{d})" if d else "–"
    md = [f"# Document facts: {a.llm} on {scored} scripted meetings", "",
          "Raw = straight from the LLM; grounded = after the transcript check (meetdoc/grounding.py).", "",
          "| Stage | Category | Recall | Invented items | of which traps | Duplicates | Owner/deadline/vote right |",
          "|---|---|---|---|---|---|---|"]
    for stage, t in totals.items():
        for cat, c in t.items():
            if cat == "fields":
                continue
            md.append(f"| {stage} | {cat} | {pct(c['found'], c['gold'])} | {c['invented']} | {c['traps']} | "
                      f"{c['dups']} | {pct(c['attr_ok'], c['attr_total'])} |")
        md.append(f"| {stage} | exact fields (date, place, chair...) | {pct(t['fields']['ok'], t['fields']['total'])} | | | | |")
    out = Path(f"{a.out}_{llm}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out}; per-item logs in {logs}/")


if __name__ == "__main__":
    main()
