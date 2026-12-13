"""Text normalisation and error rates shared by the ASR scripts."""
import re
import unicodedata

import jiwer


def spell_numbers(t: str) -> str:
    """12 -> douăsprezece, 120.000 -> o sută douăzeci de mii, so "22" and "douăzeci și două"
    count as the same word sequence whichever way the reference or the model wrote it."""
    try:
        from num2words import num2words
    except ImportError:
        return t
    return re.sub(r"\d+(?:\.\d{3})+|\d+", lambda m: num2words(int(m.group().replace(".", "")), lang="ro"), t)


def norm(t: str) -> str:
    t = spell_numbers(unicodedata.normalize("NFC", t.lower()))
    t = t.replace("ş", "ș").replace("ţ", "ț")  # cedilla -> comma forms
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\bdoi\b", "două", t)  # num2words says "doi"; texts say either: count them as one word
    return " ".join(t.split())


def no_diacritics(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def scores(refs: list[str], hyps: list[str]) -> dict:
    """Corpus-level WER, CER and WER with diacritics stripped (refs/hyps already normalised)."""
    refs = [r if r else "-" for r in refs]  # jiwer rejects empty references
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps),
            "wer_nodiac": jiwer.wer([no_diacritics(r) for r in refs], [no_diacritics(h) for h in hyps])}
