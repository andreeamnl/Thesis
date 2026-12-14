"""Check the LLM's output against the transcript and drop what it can't back up.

Three checks, cheapest first:

1. Quote check (every list item / table row). The model must copy a short quote
   from the transcript for each item. We look for it with fuzzy word matching
   (ASR and the model both mangle diacritics and small words). No match -> the
   item is dropped. A match also gives the item its timestamp in the recording.
2. Literal check (fields and columns marked `literal` in the template: names,
   dates, places, owners, deadlines). Their words must occur in the transcript,
   otherwise the value becomes "nespecificat".
3. LLM check (fields marked `verify` in the template: tasks, decisions, votes).
   The model is asked, per item, whether the quoted passage explicitly states it.
   This catches the typical failure: a real sentence turned into an invented task.

Everything removed or changed is recorded in a report, so hallucination rates
can be measured for the thesis.
"""
import json
import re
import unicodedata
from difflib import SequenceMatcher

from .templates import QUOTE, needs_quote

MISSING = "nespecificat"
LINE_RE = re.compile(r"^\[(?P<ts>[\d:]+)\]\s*(?:(?P<spk>[^:\]]{1,40}):\s)?(?P<text>.*)$")
MIN_QUOTE_WORDS = 3
QUOTE_THRESHOLD = 0.75   # share of quote words found in order in one transcript window
LITERAL_THRESHOLD = 0.75  # share of a value's words found anywhere in the transcript

# Words that carry no meaning for the literal check.
STOP = set("""
a al ale alt alta am ar are as asa au ca cand care cat ce cei cel cele ceva ci cu
da dar de deci despre din dintre doar dupa e ea el ei este eu fi fie fost i ii il
in inca intr intre isi la le li lui m ma mai mi mult ne nici nu o ori pe pentru
prin sa sau se si sub sunt te tot toti un una unei unui unor va vom vor
""".split())


def norm_words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", s)


def _stem(w: str) -> str:
    # Crude Romanian stemming: compare the first 5 letters, enough for
    # "consiliul"/"consiliului", "buget"/"bugetul".
    return w[:5]


class Transcript:
    """Transcript text indexed by word, each word remembering its line."""

    def __init__(self, text: str):
        self.lines, self.words, self.word_line, self.speakers = [], [], [], set()
        for raw in text.splitlines():
            m = LINE_RE.match(raw.strip())
            if not m:
                continue
            if m["spk"]:
                self.speakers.add(m["spk"].strip())
            idx = len(self.lines)
            self.lines.append({"ts": m["ts"], "speaker": m["spk"], "text": m["text"]})
            for w in norm_words(m["text"]):
                self.words.append(w)
                self.word_line.append(idx)
        self.stems = {_stem(w) for w in self.words}
        # Numbers may be written as digits or words (the Moldovan model writes words): index both.
        from .metrics import spell_numbers
        self.stems |= {_stem(w) for l in self.lines for w in norm_words(spell_numbers(l["text"]))}
        self.stems |= {_stem(w) for s in self.speakers for w in norm_words(s)}

    def find_quote(self, quote: str):
        """Best fuzzy match of the quote. Returns (score, line index) or (0, None)."""
        q = norm_words(quote)
        if len(q) < MIN_QUOTE_WORDS or not self.words:
            return 0.0, None
        short = len(q) < 5  # a 3-4 word quote must match exactly, or it proves nothing
        # Candidate windows start near any occurrence of one of the quote's first words.
        heads = set(q[:3])
        starts = {max(0, i - 2) for i, w in enumerate(self.words) if w in heads}
        best, best_i = 0.0, None
        span = len(q) + 6
        for i in sorted(starts):
            window = self.words[i:i + span]
            blocks = SequenceMatcher(None, window, q, autojunk=False).get_matching_blocks()
            score = sum(b.size for b in blocks) / len(q)
            if score > best and blocks[0].size:
                best, best_i = score, i + blocks[0].a  # first matched word, for the timestamp
        if best_i is None or (short and best < 1.0):
            return 0.0, None
        return best, self.word_line[best_i]

    def context(self, line: int, around: int = 1) -> str:
        lo, hi = max(0, line - around), min(len(self.lines), line + around + 1)
        return "\n".join(
            (f"{l['speaker']}: " if l["speaker"] else "") + l["text"] for l in self.lines[lo:hi])

    def literal_ok(self, value: str) -> bool:
        from .metrics import spell_numbers
        for v in (value, spell_numbers(value)):  # "12 martie" may be spoken as "doisprezece martie"
            words = [w for w in norm_words(v) if w not in STOP and len(w) > 1]
            if not words or sum(_stem(w) in self.stems for w in words) / len(words) >= LITERAL_THRESHOLD:
                return True
        return False


def _is_missing(v) -> bool:
    return not isinstance(v, str) or not v.strip() or norm_words(v) in ([], ["nespecificat"],
                                                                       ["nespecificata"])


def _item_text(field, item) -> str:
    if field["type"] == "list":
        return item.get("text", "") if isinstance(item, dict) else str(item)
    return "; ".join(f"{label}: {item.get(key, '')}" for key, label in field["columns"].items())


def _llm_judge(model: str):
    """Returns check(field, item_text, context) -> (ok, reason) using a local model."""
    import ollama

    schema = {"type": "object",
              "properties": {"motiv": {"type": "string"}, "explicit": {"type": "boolean"}},
              "required": ["motiv", "explicit"]}

    def check(field, item_text, context):
        question = field.get("verify") or "Fragmentul afirmă explicit acest lucru?"
        prompt = (f"Fragment din transcrierea unei ședințe:\n«{context}»\n\n"
                  f"Element propus pentru „{field['label']}”:\n«{item_text}»\n\n"
                  f"{question}\n"
                  "Răspunde explicit=true doar dacă fragmentul o spune clar. Dacă elementul este "
                  "o deducție, o recomandare sau o informație transformată în altceva, "
                  "răspunde explicit=false. Scrie întâi un motiv scurt.")
        from .llm import chat
        resp = chat(model=model, messages=[
            {"role": "system", "content": "Ești un verificator strict. Nu presupui nimic."},
            {"role": "user", "content": prompt}],
            format=schema, options={"temperature": 0, "num_ctx": 4096, "num_predict": 400}, keep_alive="2m")
        try:
            out = json.loads(resp.message.content)
        except json.JSONDecodeError:  # the checker's own answer was cut off: don't drop on that
            return True, "check failed, kept"
        return bool(out.get("explicit")), out.get("motiv", "")

    def unload():
        try:
            ollama.generate(model=model, prompt="", keep_alive=0)
        except Exception:
            pass

    check.unload = unload
    return check


def ground(tpl: dict, raw: dict, transcript_text: str, llm_model: str | None = None):
    """Return (clean data for export, report). `llm_model=None` skips the LLM check."""
    tr = Transcript(transcript_text)
    judge = _llm_judge(llm_model) if llm_model and any(f.get("verify") for f in tpl["fields"]) else None
    clean, report = {}, {"dropped": [], "cleared": [], "kept": 0, "checked": 0}

    for f in tpl["fields"]:
        key = f["key"]
        v = raw.get(key)
        literal = f.get("literal")

        if f["type"] == "text":
            if literal is True and not _is_missing(v) and not tr.literal_ok(v):
                report["cleared"].append({"field": key, "value": v, "reason": "not in transcript"})
                v = MISSING
            clean[key] = v if isinstance(v, str) else MISSING
            continue

        items = v if isinstance(v, list) else []
        kept = []
        for item in items:
            report["checked"] += 1
            if not needs_quote(f):
                # Plain list (e.g. participants): every entry must occur in the transcript.
                text = item if isinstance(item, str) else _item_text(f, item)
                if literal and not tr.literal_ok(text):
                    report["dropped"].append({"field": key, "item": text, "reason": "not in transcript"})
                    continue
                kept.append(text)
                continue

            if not isinstance(item, dict):
                item = {"text": str(item)}
            quote = item.get(QUOTE, "")
            text = _item_text(f, item)
            score, line = tr.find_quote(quote)
            if score < QUOTE_THRESHOLD:
                report["dropped"].append({"field": key, "item": text, "quote": quote,
                                          "reason": f"quote not found (match {score:.0%})"})
                continue
            if judge and f.get("verify"):
                ok, why = judge(f, text, tr.context(line))
                if not ok:
                    report["dropped"].append({"field": key, "item": text, "quote": quote,
                                              "reason": f"not explicit: {why}"})
                    continue
            # Literal columns (owner, deadline...) must be spoken, else "nespecificat".
            out = {k: val for k, val in item.items() if k != QUOTE}
            for col in (literal or []) if isinstance(literal, list) else []:
                val = out.get(col)
                if not _is_missing(val) and not tr.literal_ok(val):
                    report["cleared"].append({"field": f"{key}.{col}", "value": val,
                                              "reason": "not in transcript"})
                    out[col] = MISSING
            out["_ts"] = tr.lines[line]["ts"]
            out["_quote"] = quote
            kept.append(out)
        report["kept"] += len(kept)
        clean[key] = kept

    if judge:
        judge.unload()
    return clean, report


def summary(report: dict) -> str:
    d, c = len(report["dropped"]), len(report["cleared"])
    return f"{report['kept']}/{report['checked']} items kept, {d} dropped, {c} values cleared"
