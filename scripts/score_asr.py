"""Word error rate of a meetdoc transcript against a reference (.ref.json).

  uv run python scripts/score_asr.py runs/test_mix/transcript.json data/test_mix.ref.json
"""
import json
import re
import sys
import unicodedata

import jiwer


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = t.replace("ş", "ș").replace("ţ", "ț")  # cedilla -> comma forms
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def no_diacritics(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


hyp = norm(" ".join(s["text"] for s in json.load(open(sys.argv[1], encoding="utf-8"))))
ref = norm(" ".join(s["text"] for s in json.load(open(sys.argv[2], encoding="utf-8"))))
print(f"WER: {jiwer.wer(ref, hyp):.1%}")
print(f"CER: {jiwer.cer(ref, hyp):.1%}")
print(f"WER ignoring diacritics: {jiwer.wer(no_diacritics(ref), no_diacritics(hyp)):.1%}")
