"""YAML document templates -> JSON schema for the LLM."""
from pathlib import Path

import yaml

TEMPLATE_DIR = Path(__file__).parent / "templates"

# Every list item / table row also carries a verbatim quote from the transcript.
# It comes first in the schema so the model picks its evidence before writing the item.
QUOTE = "citat"
QUOTE_HINT = ("fragment copiat cuvânt cu cuvânt din transcriere (5-25 de cuvinte) "
              "care susține acest element")


def load_template(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = TEMPLATE_DIR / f"{name_or_path}.yaml"
    tpl = yaml.safe_load(p.read_text(encoding="utf-8"))
    if "docx" not in tpl and (p.parent / "template.docx").exists():  # a user's own Word template
        tpl["docx"] = str(p.parent / "template.docx")
    return tpl


def list_templates():
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.yaml"))


def needs_quote(field: dict) -> bool:
    """List/table fields carry a quote unless the template sets `evidence: false`."""
    return field["type"] in ("list", "table") and field.get("evidence", True)


def json_schema(tpl: dict, evidence: bool = True) -> dict:
    props = {}
    for f in tpl["fields"]:
        ev = evidence and needs_quote(f)
        quote = {QUOTE: {"type": "string", "description": QUOTE_HINT}} if ev else {}
        if f["type"] == "text":
            s = {"type": "string"}
        elif f["type"] == "list":
            if ev:
                item = {"type": "object",
                        "properties": {**quote, "text": {"type": "string"}},
                        "required": [QUOTE, "text"]}
            else:
                item = {"type": "string"}
            s = {"type": "array", "items": item}
        elif f["type"] == "table":
            cols = list(f["columns"])
            s = {"type": "array", "items": {
                "type": "object",
                "properties": {**quote, **{c: {"type": "string"} for c in cols}},
                "required": list(quote) + cols}}
        else:
            raise ValueError(f"unknown field type {f['type']}")
        if f.get("hint"):
            s["description"] = f["hint"]
        props[f["key"]] = s
    return {"type": "object", "properties": props, "required": list(props)}
