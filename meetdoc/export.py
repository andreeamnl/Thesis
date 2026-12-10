"""Write the filled template to a Word document."""
from docx import Document
from docx.shared import Pt, RGBColor

GREY = RGBColor(0x80, 0x80, 0x80)


def _val(v):
    return v if isinstance(v, str) and v.strip() else "nespecificat"


def to_docx(tpl, data, path, transcript=None, meta=None):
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
