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


def fill_template(tpl, transcript: str, model=DEFAULT_MODEL, num_ctx=8192):
    schema = json_schema(tpl)
    fields_help = "\n".join(
        f"- {f['key']}: {f['label']}" + (f" ({f['hint']})" if f.get("hint") else "")
        for f in tpl["fields"])
    user = (f"Completează documentul „{tpl['title']}” pe baza transcrierii de mai jos.\n"
            f"Câmpuri:\n{fields_help}\n\nRăspunde doar cu JSON.\n\n"
            f"TRANSCRIERE:\n{transcript}")
    resp = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": tpl["instructions"]},
                  {"role": "user", "content": user}],
        format=schema,
        options={"temperature": 0.1, "num_ctx": num_ctx},
        keep_alive=0,  # unload right after, frees RAM
    )
    return json.loads(resp.message.content)
