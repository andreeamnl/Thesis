"""Fill a template from the transcript with a small local LLM served by Ollama."""
import json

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


def fill_template(tpl, transcript: str, model=DEFAULT_MODEL, num_ctx=8192):
    schema = json_schema(tpl)
    fields_help = "\n".join(
        f"- {f['key']}: {f['label']}" + (f" ({f['hint']})" if f.get("hint") else "")
        for f in tpl["fields"])
    user = (f"Completează documentul „{tpl['title']}” pe baza transcrierii de mai jos.\n"
            f"Câmpuri:\n{fields_help}\n\n{RULES}\n\nRăspunde doar cu JSON.\n\n"
            f"TRANSCRIERE:\n{transcript}")
    resp = chat(
        model=model,
        messages=[{"role": "system", "content": tpl["instructions"].strip() + "\n\n" + RULES},
                  {"role": "user", "content": user}],
        format=schema,
        options={"temperature": 0, "num_ctx": num_ctx},
        keep_alive=0,  # unload right after, frees RAM
    )
    return json.loads(resp.message.content)
