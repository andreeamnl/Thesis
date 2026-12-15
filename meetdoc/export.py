"""Write the filled template to a Word document."""
import re

from docx import Document
from docx.shared import Pt, RGBColor

GREY = RGBColor(0x80, 0x80, 0x80)


def _val(v):
    return v if isinstance(v, str) and v.strip() else "nespecificat"


def to_docx(tpl, data, path, transcript=None, meta=None):
    if tpl.get("docx"):  # the user's own Word file with {{placeholders}}
        return render_user(tpl, data, path, transcript)
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(tpl["title"], level=0)

    for f in tpl["fields"]:
        v = data.get(f["key"])
        if f["type"] == "text":
            p = doc.add_paragraph()
            p.add_run(f"{f['label']}: ").bold = True
            p.add_run(_val(v))
        elif f["type"] == "list":
            doc.add_heading(f["label"], level=2)
            for item in v or ["nespecificat"]:
                p = doc.add_paragraph(style="List Bullet")
                if isinstance(item, dict):
                    p.add_run(_val(item.get("text")))
                    if item.get("_ts"):
                        r = p.add_run(f"  [{item['_ts']}]")
                        r.font.color.rgb = GREY
                        r.font.size = Pt(9)
                else:
                    p.add_run(str(item))
        elif f["type"] == "table":
            doc.add_heading(f["label"], level=2)
            if not v:
                doc.add_paragraph("nespecificat")
                continue
            cols = dict(f["columns"])
            if any(isinstance(r, dict) and r.get("_ts") for r in v):
                cols["_ts"] = "Minut"  # where in the recording the row comes from
            table = doc.add_table(rows=1, cols=len(cols), style="Light Grid Accent 1")
            for cell, label in zip(table.rows[0].cells, cols.values()):
                cell.text = label
            for row in v:
                cells = table.add_row().cells
                for cell, key in zip(cells, cols):
                    cell.text = _val(row.get(key))

    if tpl.get("signatures"):
        doc.add_paragraph()
        for who in tpl["signatures"]:
            doc.add_paragraph(f"{who}: ______________________")

    if transcript:
        doc.add_page_break()
        doc.add_heading("Anexă: transcriere", level=1)
        for line in transcript.splitlines():
            doc.add_paragraph(line)

    if meta:
        p = doc.add_paragraph()
        r = p.add_run("Generat offline: " + ", ".join(f"{k}={v}" for k, v in meta.items()))
        r.italic = True
        r.font.size = Pt(8)
    doc.save(path)


# ---------- user Word templates (docxtpl) ----------

BLANK = "____________________"


def _item_text(item, f):
    if isinstance(item, str):
        return item
    if f["type"] == "list":
        return _val(item.get("text"))
    cols = list(f["columns"].items())
    first = _val(item.get(cols[0][0]))
    rest = [f"{label.lower()}: {_val(item.get(k))}" for k, label in cols[1:]]
    return f"{first} ({', '.join(rest)})" if rest else first


def user_context(tpl, data, xml_text=""):
    """Values for the placeholders of a user template. A list/table field becomes text
    (one item per line), unless the Word file loops over it with {% for %}/{%tr for %}."""
    from docxtpl import Listing
    ctx = {}
    for m in tpl.get("mapping", []):
        ctx[m["placeholder"]] = BLANK
    for f in tpl["fields"]:
        v = data.get(f["key"])
        if f["type"] == "text":
            ctx[f["key"]] = _val(v)
            continue
        items = v or []
        if re.search(rf"for\s+\w+\s+in\s+{re.escape(f['key'])}\b", xml_text):
            ctx[f["key"]] = [({"text": _val(i.get("text"))} if f["type"] == "list" else
                              {k: _val(i.get(k)) for k in f["columns"]}) if isinstance(i, dict) else {"text": i}
                             for i in items]
        elif not items:
            ctx[f["key"]] = "nespecificat"
        elif f["type"] == "list" and not f.get("evidence", True):
            ctx[f["key"]] = ", ".join(_item_text(i, f) for i in items)
        else:
            ctx[f["key"]] = Listing("\n".join(f"{n}. {_item_text(i, f)}" for n, i in enumerate(items, 1)))
    return ctx


def render_user(tpl, data, path, transcript=None):
    from docxtpl import DocxTemplate
    doc = DocxTemplate(tpl["docx"])
    doc.init_docx()
    xml_text = re.sub(r"<[^>]+>", "", doc.get_xml())
    doc.render(user_context(tpl, data, xml_text))
    if transcript:
        d = doc.docx
        d.add_page_break()
        d.add_heading("Anexă: transcriere", level=1)
        for line in transcript.splitlines():
            d.add_paragraph(line)
    doc.save(str(path))


def docx_html(path, highlight=False) -> str:
    """Rough HTML of a .docx for the preview: headings, bold/italic, alignment, tables."""
    from html import escape

    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))

    def para(p):
        txt = "".join(
            (lambda t: f"<b>{t}</b>" if r.bold else t)((lambda t: f"<i>{t}</i>" if r.italic else t)(
                escape(r.text).replace("\n", "<br>"))) for r in p.runs)
        if not txt.strip():
            return "<p>&nbsp;</p>" if not p.text else ""
        if highlight:
            txt = re.sub(r"\{\{\s*([^}]+?)\s*\}\}", r'<span class="ph" data-ph="\1">{{\1}}</span>', txt)
            txt = re.sub(r"\{%.*?%\}", lambda m: f'<span class="ph tag">{m.group(0)}</span>', txt)
        style = (p.style.name or "").lower() if p.style is not None else ""
        align = ' style="text-align:center"' if p.alignment is not None and int(p.alignment) == 1 else ""
        if style.startswith("title") or style == "heading 1":
            return f"<h2{align}>{txt}</h2>"
        if style.startswith("heading"):
            return f"<h3{align}>{txt}</h3>"
        if "list" in style:
            return f"<p class=\"li\"{align}>{txt}</p>"
        return f"<p{align}>{txt}</p>"

    out = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.split("}")[-1]
        if tag == "p":
            out.append(para(Paragraph(el, doc)))
        elif tag == "tbl":
            t = Table(el, doc)
            rows = "".join("<tr>" + "".join("<td>" + "".join(para(p) for p in c.paragraphs) + "</td>"
                                           for c in r.cells) + "</tr>" for r in t.rows)
            out.append(f'<div class="tblw"><table>{rows}</table></div>')
    return "\n".join(out)
