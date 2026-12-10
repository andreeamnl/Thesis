"""Text normalisation and error rates shared by the ASR scripts."""
import re
import unicodedata

import jiwer


def norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t.lower())
    t = t.replace("ş", "ș").replace("ţ", "ț")  # cedilla -> comma forms
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def no_diacritics(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def scores(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level WER, CER and WER with diacritics stripped (refs/hyps already normalised)."""
    refs = [r if r else "-" for r in refs]  # jiwer rejects empty references
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "wer_nodiac": jiwer.wer([no_diacritics(r) for r in refs], [no_diacritics(h) for h in hyps])}
