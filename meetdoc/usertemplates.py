"""User Word templates: a .docx with {{placeholders}} (docxtpl / Jinja syntax).

Each placeholder is mapped to an extractor (what the model pulls from the meeting).
The mapping becomes a normal YAML-style template, so the LLM fill and the grounding
check work unchanged; only the Word export differs (docxtpl renders the user's file).
"""
import re
import unicodedata

# extractor -> field definition the LLM fills (key is set to the placeholder name)
EXTRACTORS = {
    "data": {"label": "Data ședinței", "type": "text", "literal": True},
    "loc": {"label": "Locul", "type": "text", "literal": True},
    "organizatie": {"label": "Instituția / denumirea ședinței", "type": "text", "literal": True},
    "presedinte": {"label": "Președinte", "type": "text", "literal": True},
    "secretar": {"label": "Secretar", "type": "text", "literal": True},
    "participanti": {"label": "Participanți", "type": "list", "evidence": False, "literal": True},
    "ordinea_de_zi": {"label": "Ordinea de zi", "type": "list"},
    "rezumat": {"label": "Rezumat", "type": "text", "hint": "3-5 propoziții despre ce s-a discutat"},
    "subiecte": {"label": "Subiecte discutate", "type": "table", "columns": {"subiect": "Subiect", "detalii": "Detalii"}},
    "decizii": {"label": "Decizii / hotărâri", "type": "list", "hint": "doar decizii luate explicit; altfel listă goală",
                "verify": "Fragmentul arată că participanții au luat explicit această decizie?"},
    "hotarari": {"label": "Hotărâri și rezultatul votului", "type": "table",
                 "columns": {"hotarare": "Hotărâre", "vot": "Rezultatul votului"}, "literal": ["vot"]},
    "actiuni": {"label": "Sarcini (ce, cine, termen)", "type": "table",
                "columns": {"sarcina": "Sarcină", "responsabil": "Responsabil", "termen": "Termen"},
                "literal": ["responsabil", "termen"],
                "verify": "Fragmentul arată că cineva cere, atribuie sau își asumă explicit această sarcină?"},
    "custom": {"label": "Instrucțiune proprie", "type": "text"},
    "manual": {"label": "Nu completa (manual)", "type": "manual"},
}

RULES = [(r"data|ziua", "data"), (r"\bloc|sala|adresa", "loc"), (r"organ|instit|denumire|consili|comisi", "organizatie"),
         (r"particip|prezen|membri", "participanti"), (r"presed|conduc", "presedinte"), (r"secretar", "secretar"),
         (r"ordine|agend", "ordinea_de_zi"), (r"rezum|sintez|descr", "rezumat"), (r"subiect|discut|desfasur", "subiecte"),
         (r"vot", "hotarari"), (r"decizi|hotar", "decizii"), (r"sarcin|actiun|responsab|termen|masur", "actiuni"),
         (r"intocmit|semnat|semnatur|aviz", "manual")]


def plain(s: str) -> str:
    return unicodedata.normalize("NFD", s.lower()).encode("ascii", "ignore").decode()


def guess(placeholder: str) -> str:
    n = plain(placeholder)
    for pat, x in RULES:
        if re.search(pat, n):
            return x
    return "custom"


def placeholders(docx_path) -> list[str]:
    """Variables used in the .docx, in document order where possible."""
    from docxtpl import DocxTemplate
    tpl = DocxTemplate(str(docx_path))
    names = tpl.get_undeclared_template_variables()
    tpl.init_docx()
    xml = re.sub(r"<[^>]+>", "", tpl.get_xml())  # text only, so order survives split runs
    return sorted(names, key=lambda v: (xml.find(v) if v in xml else 10**9, v))


def build_template(name: str, title: str, mapping: list[dict], docx_path) -> dict:
    """mapping: [{placeholder, extractor, label?, hint?}] -> template dict for the pipeline."""
    fields = []
    for m in mapping:
        x = EXTRACTORS[m["extractor"]]
        if x["type"] == "manual":
            continue
        f = {k: v for k, v in x.items() if k != "label"}
        f["key"] = m["placeholder"]
        f["label"] = m.get("label") or (m["placeholder"].replace("_", " ").capitalize()
                                        if m["extractor"] == "custom" else x["label"])
        if m["extractor"] == "custom":
            f["hint"] = m.get("hint") or f"ce s-a spus despre „{m['placeholder']}”"
        fields.append(f)
    return {"name": name, "title": title, "docx": str(docx_path), "mapping": mapping,
            "instructions": "Ești un asistent care completează documente de ședință în limba română. "
                            "Folosește DOAR informațiile din transcriere. Nu inventa nume, date, cifre, "
                            "sarcini sau decizii. Dacă o informație lipsește, scrie \"nespecificat\" "
                            "(sau o listă goală). Scrie corect, cu diacritice.",
            "fields": fields}
