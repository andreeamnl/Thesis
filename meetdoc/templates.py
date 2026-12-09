"""YAML document templates -> JSON schema for the LLM."""
from pathlib import Path

import yaml

TEMPLATE_DIR = Path(__file__).parent / "templates"


def load_template(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = TEMPLATE_DIR / f"{name_or_path}.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def list_templates():
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.yaml"))


def json_schema(tpl: dict) -> dict:
    props = {}
    for f in tpl["fields"]:
        if f["type"] == "text":
            s = {"type": "string"}
        elif f["type"] == "list":
            s = {"type": "array", "items": {"type": "string"}}
        elif f["type"] == "table":
            cols = list(f["columns"])
            s = {"type": "array", "items": {
                "type": "object", "properties": {c: {"type": "string"} for c in cols},
                "required": cols}}
        else:
            raise ValueError(f"unknown field type {f['type']}")
        if f.get("hint"):
            s["description"] = f["hint"]
        props[f["key"]] = s
    return {"type": "object", "properties": props, "required": list(props)}
