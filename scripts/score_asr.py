"""Word error rate of a meetdoc transcript against a reference (.ref.json).

  uv run python scripts/score_asr.py runs/test_mix/transcript.json data/test_mix.ref.json
"""
import json
import sys

from meetdoc.metrics import norm, scores

hyp = norm(" ".join(s["text"] for s in json.load(open(sys.argv[1], encoding="utf-8"))))
ref = norm(" ".join(s["text"] for s in json.load(open(sys.argv[2], encoding="utf-8"))))
s = scores([ref], [hyp])
print(f"WER: {s['wer']:.1%}")
print(f"CER: {s['cer']:.1%}")
print(f"WER ignoring diacritics: {s['wer_nodiac']:.1%}")
