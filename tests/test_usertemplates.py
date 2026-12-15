"""Own Word templates: placeholders are found, mapped, and filled by docxtpl."""
from docx import Document

from meetdoc.export import render_user
from meetdoc.usertemplates import build_template, guess, placeholders


def make_docx(path):
    d = Document()
    d.add_paragraph("Ședința din {{data}}, prezenți: {{membri_prezenti}}")
    d.add_paragraph("{{hotarari}}")
    t = d.add_table(rows=3, cols=2)
    t.rows[0].cells[0].text = "{%tr for a in actiuni %}"
    t.rows[1].cells[0].text = "{{a.sarcina}}"
    t.rows[1].cells[1].text = "{{a.responsabil}}"
    t.rows[2].cells[0].text = "{%tr endfor %}"
    d.add_paragraph("Întocmit: {{intocmit_de}}")
    d.save(path)


def test_fill(tmp_path):
    src = tmp_path / "t.docx"
    make_docx(src)
    found = placeholders(src)
    assert found == ["data", "membri_prezenti", "hotarari", "actiuni", "intocmit_de"]
    mapping = [{"placeholder": p, "extractor": guess(p)} for p in found]
    assert [m["extractor"] for m in mapping] == ["data", "participanti", "decizii", "actiuni", "manual"]
    tpl = build_template("u_t", "Test", mapping, src)
    data = {"data": "3 martie", "membri_prezenti": ["Ana", "Ion"],
            "hotarari": [{"text": "Se aprobă bugetul."}],
            "actiuni": [{"sarcina": "Trimite raportul", "responsabil": "Ana", "termen": "vineri"}]}
    out = tmp_path / "out.docx"
    render_user(tpl, data, out)
    d = Document(out)
    text = "\n".join(p.text for p in d.paragraphs)
    assert "Ședința din 3 martie, prezenți: Ana, Ion" in text
    assert "1. Se aprobă bugetul." in text
    assert "Întocmit: ____" in text
    assert [c.text for c in d.tables[0].rows[0].cells] == ["Trimite raportul", "Ana"]
