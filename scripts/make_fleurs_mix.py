"""Build a short multi-voice test recording from FLEURS Romanian clips.

Alternates male/female clips with short pauses and writes the mix plus a
reference (text + who speaks when) for later scoring. No manual work needed.

  uv run python scripts/make_fleurs_mix.py data/fleurs_ro --n 8 --out data/test_mix
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("fleurs_dir")
ap.add_argument("--splits", default="dev,train", help="tsv splits to draw clips from")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--gap", type=float, default=0.8)
ap.add_argument("--out", default="data/test_mix")
a = ap.parse_args()

root = Path(a.fleurs_dir)
by_g = {"MALE": [], "FEMALE": []}
seen = set()
for split in a.splits.split(","):
    if not (root / f"{split}.tsv").exists():
        continue
    for r in csv.reader(open(root / f"{split}.tsv", encoding="utf-8"), delimiter="\t",
                        quoting=csv.QUOTE_NONE):  # id, file, raw, normalized, chars, samples, gender
        f = root / split / r[1]
        if r[0] in seen or r[6] not in by_g or not f.exists():
            continue
        seen.add(r[0])
        by_g[r[6]].append((f, r))

parts, ref, t = [], [], 0.0
gap = np.zeros(int(a.gap * 16000), np.float32)
for i in range(a.n):
    f, r = by_g["MALE" if i % 2 == 0 else "FEMALE"][i // 2]
    audio, sr = sf.read(f, dtype="float32")
    assert sr == 16000
    ref.append({"start": round(t, 2), "end": round(t + len(audio) / sr, 2),
                "speaker": r[6].lower(), "text": r[2]})
    parts += [audio, gap]
    t += len(audio) / sr + a.gap

out = Path(a.out)
sf.write(out.with_suffix(".wav"), np.concatenate(parts), 16000)
out.with_suffix(".ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{out.with_suffix('.wav')}: {t:.0f}s, {a.n} clips")
