"""Build long meeting transcripts (15-90 min) with known facts, for the chunking experiment.

A long meeting = 3 scripted meetings from eval/meetings/ (minutes template) spread through
filler discussion taken from VoxPopuli Romanian parliament speeches, which contain no tasks
or decisions for this meeting. The answer key is the union of the 3 scripts' facts. Built
from the reference turns (not ASR), so only the LLM step is tested.

  uv run python scripts/make_long_meetings.py            # -> data/long/*.txt + *.facts.json
"""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

WORDS_PER_MIN = 140  # typical Romanian meeting speech
LENGTHS = [15, 30, 60, 90]
SETS = [["m01_scoala_consiliu", "m04_ong_voluntari", "m08_editura"],
        ["m03_it_sprint", "m06_spital_sectie", "m11_startup"]]
OUT = Path("data/long")


def fmt(s):
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def main():
    vox = pq.read_table("data/voxpopuli_ro/test.parquet", columns=["speaker_id", "raw_text"]).to_pylist()
    vox = [v for v in vox if v["raw_text"]]
    OUT.mkdir(parents=True, exist_ok=True)
    for minutes in LENGTHS:
        for si, names in enumerate(SETS):
            rng = random.Random(f"{minutes}-{si}")
            scripts = [json.loads((Path("eval/meetings") / f"{n}.json").read_text(encoding="utf-8")) for n in names]
            script_words = sum(len(t["text"].split()) for s in scripts for t in s["turns"])
            filler_words = max(0, minutes * WORDS_PER_MIN - script_words)
            # Filler: consecutive VoxPopuli sentences, grouped by speaker into turns.
            start = rng.randrange(len(vox))
            filler, n = [], 0
            i = start
            while n < filler_words:
                v = vox[i % len(vox)]
                filler.append((f"vox{sum(map(ord, str(v['speaker_id']))) % 4}", v["raw_text"]))  # 4 regular speakers
                n += len(v["raw_text"].split())
                i += 1
            # Split the filler into 4 blocks around the 3 scripted segments.
            cuts = sorted(rng.sample(range(1, max(2, len(filler))), min(3, max(0, len(filler) - 1))))
            blocks = [filler[a:b] for a, b in zip([0] + cuts, cuts + [len(filler)])]
            while len(blocks) < 4:
                blocks.append([])
            turns = []
            for b, s in zip(blocks, scripts + [None]):
                turns += b
                if s:
                    turns += [(t["speaker"], t["text"]) for t in s["turns"]]
            labels, lines, t = {}, [], 0.0
            for spk, text in turns:
                labels.setdefault(spk, f"Vorbitor {len(labels) + 1}")
                lines.append(f"[{fmt(t)}] {labels[spk]}: {text}")
                t += len(text.split()) / WORDS_PER_MIN * 60
            name = f"L{minutes:02d}_{si}"
            facts = {"participants": [], "decisions": [], "tasks": [], "not_decided": [], "ambiguous": []}
            for s in scripts:
                for k in facts:
                    facts[k] += s["facts"].get(k, [])
            meeting = {"template": "minutes", "title": f"Ședință lungă ({minutes} min)", "parts": names,
                       "facts": {**facts, "skip_fields": ["data"]}}
            (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (OUT / f"{name}.facts.json").write_text(json.dumps(meeting, ensure_ascii=False, indent=1), encoding="utf-8")
            words = sum(len(x.split()) for _, x in turns)
            print(f"{name}: {words} words (~{t / 60:.0f} min), {len(labels)} speakers, "
                  f"{len(facts['tasks'])} tasks, {len(facts['decisions'])} decisions")


if __name__ == "__main__":
    main()
