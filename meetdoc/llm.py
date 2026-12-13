"""Fill a template from the transcript with a small local LLM served by Ollama."""
import json
import re

import ollama

from .templates import json_schema

DEFAULT_MODEL = "gemma3:latest"  # gemma3 4B; later: qwen3:4b, RoGemma3-4B (GGUF)


def fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def transcript_text(segments) -> str:
    lines, prev = [], None
    for seg in segments:
        spk = seg.get("speaker")
        if spk and spk == prev and lines:
            lines[-1] += " " + seg["text"]
        else:
            tag = f"{spk}: " if spk else ""
            lines.append(f"[{fmt_time(seg['start'])}] {tag}{seg['text']}")
        prev = spk
    return "\n".join(lines)


RULES = """Reguli stricte:
1. Folosește DOAR ce se spune explicit în transcriere. Nu deduce, nu completa, nu recomanda.
2. Pentru fiecare element dintr-o listă sau tabel, copiază în „citat” fragmentul exact din
   transcriere (5-25 de cuvinte) pe care se bazează. Fără citat exact, nu include elementul.
3. Sarcini: doar dacă cineva cere, atribuie sau își asumă explicit o acțiune
   (de ex. „Ion va trimite…”, „te rog să…”, „mă ocup eu de…”). O problemă, o știre
   sau un subiect discutat NU este o sarcină.
4. Decizii / hotărâri: doar dacă participanții au decis sau au votat explicit.
5. O listă goală este răspunsul corect când nu există astfel de elemente.
6. Nume, date, termene, locuri și cifre: doar dacă sunt rostite; altfel „nespecificat”."""


def chat(**kw):
    """ollama.chat with thinking turned off for models that think by default (Qwen 3).

    Structured output plus a long hidden reasoning trace is slow on 8 GB and adds nothing
    to field extraction. Models without a thinking mode reject the flag, so retry without it.
    """
    try:
        return ollama.chat(think=False, **kw)
    except ollama.ResponseError as e:
        if "think" not in str(e).lower():
            raise
        return ollama.chat(**kw)


def fill_template(tpl, transcript: str, model=DEFAULT_MODEL, num_ctx=8192, part=None, keep_alive=0):
    """One LLM pass over the transcript. `part` = (i, n) when this is one chunk of a long meeting."""
    schema = json_schema(tpl)
    fields_help = "\n".join(
        f"- {f['key']}: {f['label']}" + (f" ({f['hint']})" if f.get("hint") else "")
        for f in tpl["fields"])
    where = (f"Transcrierea de mai jos este partea {part[0]} din {part[1]} a ședinței. "
             "Completează doar ce apare în această parte.\n" if part else "")
    user = (f"Completează documentul „{tpl['title']}” pe baza transcrierii de mai jos.\n{where}"
            f"Câmpuri:\n{fields_help}\n\n{RULES}\n\nRăspunde doar cu JSON.\n\n"
            f"TRANSCRIERE:\n{transcript}")
    resp = chat(
        model=model,
        messages=[{"role": "system", "content": tpl["instructions"].strip() + "\n\n" + RULES},
                  {"role": "user", "content": user}],
        format=schema,
        # Cap the output: with a JSON schema, small models sometimes fall into endless
        # whitespace or repeated items and would otherwise generate until the context is full.
        options={"temperature": 0, "num_ctx": num_ctx, "num_predict": MAX_OUTPUT_TOKENS},
        keep_alive=keep_alive,  # 0 = unload right after, frees RAM
    )
    return parse_json(resp.message.content, tpl)


MAX_OUTPUT_TOKENS = 3000


def parse_json(text: str, tpl) -> dict:
    """Parse the model's JSON; if it was cut off, keep what parsed and leave the rest empty."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print("  warning: LLM output was cut off or invalid JSON; keeping the fields that parsed")
        out = {}
        for f in tpl["fields"]:
            m = re.search(r'"%s"\s*:\s*' % re.escape(f["key"]), text)
            if not m:
                continue
            try:
                out[f["key"]], _ = json.JSONDecoder().raw_decode(text[m.end():])
            except json.JSONDecodeError:
                pass
        return out


def split_transcript(transcript: str, chunk_words: int) -> list[str]:
    """Cut on line (speaker turn) boundaries into parts of about `chunk_words` words."""
    parts, cur, n = [], [], 0
    for line in transcript.splitlines():
        w = len(line.split())
        if cur and n + w > chunk_words:
            parts.append("\n".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += w
    if cur:
        parts.append("\n".join(cur))
    return parts


def _key(field, item):
    from .grounding import norm_words
    if isinstance(item, str):
        text = item
    elif field["type"] == "list":
        text = item.get("text", "")
    else:
        text = item.get(next(iter(field["columns"])), "")
    return {w[:5] for w in norm_words(text) if len(w) > 2}


def _same(a: set, b: set) -> bool:
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.7


def merge_parts(tpl, parts: list[dict], model=DEFAULT_MODEL, num_ctx=8192) -> dict:
    """Merge the documents filled from each chunk: lists are joined without near-duplicates,
    the first real value wins for short fields, and long text fields (summary) are condensed
    by one more LLM call over the partial texts."""
    out = {}
    missing = lambda v: not isinstance(v, str) or not v.strip() or v.strip().lower() == "nespecificat"
    for f in tpl["fields"]:
        vals = [p.get(f["key"]) for p in parts]
        if f["type"] == "text":
            real = [v for v in vals if not missing(v)]
            if not real:
                out[f["key"]] = "nespecificat"
            elif len(real) == 1 or f.get("literal") or max(len(v.split()) for v in real) < 15:
                out[f["key"]] = real[0]  # short field (title, date, place): first real value
            else:
                out[f["key"]] = condense(f, real, model, num_ctx)
            continue
        merged, keys = [], []
        for v in vals:
            for item in v or []:
                k = _key(f, item)
                if any(_same(k, other) for other in keys):
                    continue
                keys.append(k)
                merged.append(item)
        out[f["key"]] = merged
    return out


def condense(field, texts, model, num_ctx):
    prompt = (f"Mai jos sunt rezumatele părților unei ședințe, în ordine. Scrie câmpul „{field['label']}”"
              + (f" ({field['hint']})" if field.get("hint") else "")
              + " pentru întreaga ședință, în română, folosind DOAR informațiile de mai jos.\n\n"
              + "\n".join(f"Partea {i + 1}: {t}" for i, t in enumerate(texts)))
    resp = chat(model=model, messages=[{"role": "user", "content": prompt}],
                format={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                options={"temperature": 0, "num_ctx": num_ctx, "num_predict": 800}, keep_alive=0)
    try:
        return json.loads(resp.message.content)["text"]
    except (json.JSONDecodeError, KeyError):
        return " ".join(texts)  # condensing failed: keep the parts' own summaries


def fill_template_chunked(tpl, transcript, model=DEFAULT_MODEL, num_ctx=8192, chunk_words=2500):
    """Map-reduce for long meetings: fill the template per chunk, then merge."""
    chunks = split_transcript(transcript, chunk_words)
    if len(chunks) == 1:
        return fill_template(tpl, transcript, model, num_ctx)
    parts = []
    for i, c in enumerate(chunks, 1):
        print(f"  part {i}/{len(chunks)}", flush=True)
        parts.append(fill_template(tpl, c, model, num_ctx, part=(i, len(chunks)), keep_alive="2m"))
    return merge_parts(tpl, parts, model, num_ctx)
