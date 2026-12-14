"""Checks for meetdoc.grounding that need no model (run: uv run python -m pytest tests)."""
from meetdoc.grounding import Transcript, ground
from meetdoc.templates import load_template

TEXT = """[00:00] Vorbitor 1: Bună ziua, începem ședința. Pe ordinea de zi avem bugetul și sala de sport.
[00:32] Vorbitor 1: Propun să aprobăm bugetul. Toți sunt pentru, deci bugetul a fost aprobat în unanimitate.
[00:50] Vorbitor 3: Pentru sala de sport, acoperișul are infiltrații de apă de câteva luni.
[01:05] Vorbitor 1: Maria, te rog să ceri trei oferte de la firme de construcții până pe 20 ianuarie."""


def test_quote_found_despite_diacritics_and_small_edits():
    tr = Transcript(TEXT)
    score, line = tr.find_quote("Maria te rog sa ceri 3 oferte de la firme de constructii")
    assert score >= 0.75 and tr.lines[line]["ts"] == "01:05"


def test_invented_quote_rejected():
    score, _ = Transcript(TEXT).find_quote("Vom angaja un consultant extern pentru audit")
    assert score < 0.5


def test_ground_drops_unquoted_items_and_clears_unspoken_values():
    tpl = load_template("minutes")
    raw = {
        "titlu": "Ședința consiliului", "data": "15 martie 2026", "rezumat": "x",
        "participanti": ["Vorbitor 1", "Vorbitor 3", "Ion Popescu"],
        "subiecte": [], "decizii": [],
        "actiuni": [
            {"citat": "Maria, te rog să ceri trei oferte de la firme de construcții",
             "sarcina": "Cere trei oferte", "responsabil": "Maria", "termen": "1 martie"},
            {"citat": "Vom angaja un consultant extern pentru audit",
             "sarcina": "Angajarea unui consultant", "responsabil": "nespecificat",
             "termen": "nespecificat"},
        ],
    }
    data, rep = ground(tpl, raw, TEXT, llm_model=None)
    assert data["data"] == "nespecificat"                      # date never spoken
    assert data["participanti"] == ["Vorbitor 1", "Vorbitor 3"]  # invented name dropped
    assert [a["sarcina"] for a in data["actiuni"]] == ["Cere trei oferte"]
    assert data["actiuni"][0]["termen"] == "nespecificat"       # "1 martie" never spoken
    assert data["actiuni"][0]["responsabil"] == "Maria"
    assert data["actiuni"][0]["_ts"] == "01:05"


def test_numbers_as_digits_or_words():
    tr = Transcript("[00:00] Vorbitor 1: Începem raportul de vineri, doisprezece martie.")
    assert tr.literal_ok("12 martie")
    assert not tr.literal_ok("15 martie")


def test_capitalize_lowercase_asr():
    from meetdoc.asr import capitalize
    assert capitalize("bună ziua. sunt eu! da") == "Bună ziua. Sunt eu! Da"
