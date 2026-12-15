"""Local web app: record or upload a meeting, follow the progress, review and edit the
document, rename speakers, export to Word. Listens on 127.0.0.1 only.

  uv run meetdoc-web                 # http://127.0.0.1:8765
  MEETDOC_HOME=~/Sedinte uv run meetdoc-web --port 8765

Each meeting lives in its own folder under MEETDOC_HOME (default ~/meetdoc). Processing
runs the normal meetdoc pipeline in a separate process, one meeting at a time, so the
models are freed when it ends (8 GB machines). Model downloads are switched off
(HF_HUB_OFFLINE=1): the models must already be on disk.
"""
import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

import yaml

from ..templates import list_templates, load_template
from ..usertemplates import EXTRACTORS, build_template, guess, placeholders, plain

HOME = Path(os.environ.get("MEETDOC_HOME", Path.home() / "meetdoc")).expanduser()
STATIC = Path(__file__).parent / "static"
STAGES = ["Transcriere", "Identificarea vorbitorilor", "Redactarea documentului", "Fișier Word"]
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".webm", ".aac", ".opus"}

app = FastAPI(title="meetdoc", docs_url=None, redoc_url=None)
jobs: "queue.Queue[str | tuple[str, str]]" = queue.Queue()
SETTINGS = {"llm": "gemma3:latest"}


# ---------- storage ----------

UTPL = HOME / "_templates"  # the user's own Word templates, one folder each


def mdir(mid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", mid):
        raise HTTPException(404, "no such meeting")
    d = HOME / mid
    if not d.is_dir():
        raise HTTPException(404, "no such meeting")
    return d


def read_meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text(encoding="utf-8"))


def write_meta(d: Path, meta: dict):
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(d / "meta.json")


meta_lock = threading.Lock()


def update_meta(d: Path, fn):
    """Read-modify-write, so the worker and the API don't overwrite each other's changes."""
    with meta_lock:
        meta = read_meta(d)
        fn(meta)
        write_meta(d, meta)
        return meta


# ---------- templates: built-in YAML + the user's own .docx ----------

def user_templates() -> dict:
    out = {}
    for y in sorted(UTPL.glob("*/template.yaml")):
        tpl = yaml.safe_load(y.read_text(encoding="utf-8"))
        tpl["docx"] = str(y.parent / "template.docx")
        out[tpl["name"]] = tpl
    return out


def all_templates() -> dict:
    out = {t: load_template(t) for t in list_templates()}
    out.update(user_templates())
    return out


def get_template(name: str) -> dict:
    tpl = all_templates().get(name)
    if not tpl:
        raise HTTPException(404, "no such template")
    return tpl


def template_arg(name: str) -> str:
    """What the CLI's -t gets: a built-in name, or the path of a user template's YAML."""
    return str(UTPL / name / "template.yaml") if name.startswith("u_") else name


def tpl_public(tpl: dict) -> dict:
    return {"name": tpl["name"], "title": tpl["title"], "fields": tpl["fields"],
            "signatures": tpl.get("signatures", []), "own": bool(tpl.get("docx")),
            "mapping": tpl.get("mapping"), "file": tpl.get("file")}


# ---------- documents of a meeting ----------

def docs_of(meta: dict) -> dict:
    """template name -> status. The first document is made with the meeting itself;
    others are added later from the same transcript ("extra")."""
    out = {meta["template"]: meta["status"]}
    for t, st in (meta.get("extra") or {}).items():
        out.setdefault(t, st["status"])
    return out


def doc_file(d: Path, meta: dict, tname: str | None = None) -> Path | None:
    """The grounded document the pipeline wrote (not the raw/report files); the edited copy wins."""
    tname = tname or meta["template"]
    for edited in [d / f"{tname}.edited.json"] + ([d / "document.edited.json"] if tname == meta["template"] else []):
        if edited.exists():
            return edited
    tag = meta["llm"].replace(":", "_")
    for p in sorted(d.glob(f"{tname}.{tag}*.json")):
        if not re.search(r"\.(raw|grounding|selfcheck|edited)\.json$", p.name):
            return p
    return None


def rename(text: str, names: dict) -> str:
    # Longest labels first, so "Vorbitor 1" doesn't eat the start of "Vorbitor 12".
    for label in sorted(names, key=len, reverse=True):
        if names[label].strip():
            text = re.sub(rf"\b{re.escape(label)}\b", names[label].strip(), text)
    return text


def rename_doc(obj, names):
    if isinstance(obj, str):
        return rename(obj, names)
    if isinstance(obj, list):
        return [rename_doc(x, names) for x in obj]
    if isinstance(obj, dict):
        return {k: (v if k.startswith("_") else rename_doc(v, names)) for k, v in obj.items()}
    return obj


# ---------- processing ----------

def run_pipeline(d: Path, meta: dict, tname: str, log_name: str, on_stage):
    cmd = [sys.executable, "-m", "meetdoc.cli", str(d / meta["audio"]), "--workdir", str(HOME),
           "-t", template_arg(tname), "--llm", meta["llm"], "--no-transcript",
           "-o", str(d / f"{tname}.docx")]
    if meta.get("speakers"):
        cmd += ["--speakers", str(meta["speakers"])]
    if meta.get("prompt"):
        cmd += ["--prompt", meta["prompt"]]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"}
    with (d / log_name).open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            m = re.match(r"\[(\d)/4\]", line)
            if m:
                on_stage(int(m.group(1)) - 1)
        proc.wait()
    ok = proc.returncode == 0 and doc_file(d, read_meta(d), tname)
    tail = "" if ok else " | ".join((d / log_name).read_text(encoding="utf-8").strip().splitlines()[-3:])[-400:]
    return ok, tail


def worker():
    while True:
        job = jobs.get()
        mid, tname = job if isinstance(job, tuple) else (job, None)
        d = HOME / mid
        try:
            if tname is None:  # the meeting itself: transcript, speakers, first document
                meta = update_meta(d, lambda m: m.update(status="processing", stage=0, started=time.time(), error=None))
                ok, err = run_pipeline(d, meta, meta["template"], "process.log",
                                       lambda st: update_meta(d, lambda m: m.update(stage=st)))
                update_meta(d, lambda m: m.update(finished=time.time(), **(
                    {"status": "ready", "stage": len(STAGES)} if ok else {"status": "error", "error": err})))
            else:  # another document from the same meeting: only the LLM step runs again
                def set_extra(**kw):
                    update_meta(d, lambda m: m.setdefault("extra", {}).setdefault(tname, {}).update(kw))
                set_extra(status="processing", stage=2, error=None)
                meta = read_meta(d)
                ok, err = run_pipeline(d, meta, tname, f"{tname}.log", lambda st: set_extra(stage=st))
                set_extra(**({"status": "ready", "stage": len(STAGES)} if ok else {"status": "error", "error": err}))
        except Exception as e:  # keep the worker alive
            print(f"worker: {mid} {tname}: {e}", file=sys.stderr)


# ---------- API ----------

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/info")
def info():
    return {"home": str(HOME), "templates": [tpl_public(t) for t in all_templates().values()],
            "extractors": {k: {"label": v["label"], "type": v["type"]} for k, v in EXTRACTORS.items()},
            "llm": SETTINGS["llm"], "queue": jobs.qsize()}


@app.get("/api/meetings")
def meetings():
    out = []
    for d in sorted(HOME.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        m = read_meta(d.parent)
        out.append({**{k: m.get(k) for k in ("id", "title", "created", "template", "status", "duration", "stage")},
                    "docs": docs_of(m)})
    return out


@app.post("/api/meetings")
async def create(file: UploadFile = File(...), title: str = Form(""), template: str = Form("minutes"),
                 speakers: int = Form(0), prompt: str = Form("")):
    get_template(template)
    ext = Path(file.filename or "").suffix.lower() or ".webm"
    if ext not in AUDIO_EXTS:
        raise HTTPException(400, f"unsupported file type {ext}")
    mid = uuid.uuid4().hex[:12]
    d = HOME / mid
    d.mkdir(parents=True)
    audio = f"{mid}{ext}"
    with (d / audio).open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    try:
        from ..audio import load_audio
        duration = round(len(load_audio(str(d / audio))) / 16000)
    except Exception as e:
        shutil.rmtree(d)
        raise HTTPException(400, f"can't read the audio: {e}")
    meta = {"id": mid, "title": title.strip() or Path(file.filename or "Ședință").stem,
            "created": datetime.now().isoformat(timespec="minutes"), "template": template,
            "speakers": speakers or None, "prompt": prompt.strip() or None, "audio": audio,
            "duration": duration, "llm": SETTINGS["llm"], "status": "queued", "stage": 0,
            "speaker_names": {}}
    write_meta(d, meta)
    jobs.put(mid)
    return meta


@app.get("/api/meetings/{mid}")
def meeting(mid: str, doc: str = ""):
    d = mdir(mid)
    meta = read_meta(d)
    out = {**meta, "stages": STAGES}
    names = meta.get("speaker_names", {})
    tj = d / "transcript.json"
    if (d / "transcript.txt").exists():
        lines = []
        for raw in (d / "transcript.txt").read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\[([\d:]+)\]\s*(?:(Vorbitor \d+|Necunoscut):\s)?(.*)$", raw)
            if m:
                lines.append({"ts": m.group(1), "speaker": m.group(2), "text": m.group(3)})
        out["transcript"] = lines
        out["speakers_found"] = sorted({l["speaker"] for l in lines if l["speaker"]},
                                       key=lambda s: int(s.split()[-1]) if s[-1].isdigit() else 99)
    elif tj.exists():
        out["transcript"] = [{"ts": "", "speaker": None, "text": s["text"]} for s in json.loads(tj.read_text())]
    known = all_templates()
    out["docs"] = [{"name": t, "title": known[t]["title"] if t in known else t, "status": st,
                    "own": bool(known.get(t, {}).get("docx")),
                    "error": (meta.get("extra") or {}).get(t, {}).get("error")}
                   for t, st in docs_of(meta).items()]
    tname = doc if doc in docs_of(meta) else meta["template"]
    out["doc"] = tname
    p = doc_file(d, meta, tname) if docs_of(meta)[tname] == "ready" and tname in known else None
    if p:
        out["document"] = json.loads(p.read_text(encoding="utf-8"))
        out["edited"] = p.name.endswith(".edited.json")
        tpl = known[tname]
        out["template_def"] = {"title": tpl["title"], "fields": tpl["fields"],
                               "signatures": tpl.get("signatures", []), "own": bool(tpl.get("docx"))}
        tag = meta["llm"].replace(":", "_")
        rep = next(iter(sorted(d.glob(f"{tname}.{tag}*.grounding.json"))), None)
        if rep:
            r = json.loads(rep.read_text(encoding="utf-8"))
            out["check"] = {"dropped": len(r["dropped"]), "cleared": len(r["cleared"]), "kept": r["kept"]}
    out["names"] = names
    return out


@app.post("/api/meetings/{mid}/documents")
def add_document(mid: str, body: dict):
    """Make another document from an already processed meeting, with a different template."""
    d = mdir(mid)
    tname = str(body.get("template", ""))
    get_template(tname)
    meta = read_meta(d)
    if meta["status"] != "ready":
        raise HTTPException(409, "the meeting is not processed yet")
    if tname == meta["template"]:
        raise HTTPException(400, "this document already exists")
    if docs_of(meta).get(tname) in ("queued", "processing"):
        return {"ok": True}
    for p in d.glob(f"{tname}.*"):  # a fresh run, not the cached result of an older mapping
        p.unlink()
    update_meta(d, lambda m: m.setdefault("extra", {}).__setitem__(tname, {"status": "queued", "stage": 2}))
    jobs.put((mid, tname))
    return {"ok": True}


@app.put("/api/meetings/{mid}/speakers")
def set_speakers(mid: str, body: dict):
    d = mdir(mid)
    names = {k: str(v)[:80] for k, v in body.get("names", {}).items() if re.fullmatch(r"Vorbitor \d+", k)}
    update_meta(d, lambda m: m.__setitem__("speaker_names", names))
    return {"ok": True}


@app.put("/api/meetings/{mid}/document")
def set_document(mid: str, body: dict, doc: str = ""):
    d = mdir(mid)
    meta = read_meta(d)
    tname = doc or meta["template"]
    if docs_of(meta).get(tname) != "ready":
        raise HTTPException(409, "not ready")
    (d / f"{tname}.edited.json").write_text(json.dumps(body["document"], ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    return {"ok": True}


@app.put("/api/meetings/{mid}/title")
def set_title(mid: str, body: dict):
    d = mdir(mid)
    update_meta(d, lambda m: m.__setitem__("title", str(body.get("title", "")).strip()[:120] or m["title"]))
    return {"ok": True}


@app.get("/api/meetings/{mid}/export.docx")
def export(mid: str, transcript: bool = True, doc: str = ""):
    from ..export import to_docx
    d = mdir(mid)
    meta = read_meta(d)
    tname = doc or meta["template"]
    p = doc_file(d, meta, tname)
    if not p:
        raise HTTPException(409, "not ready")
    names = meta.get("speaker_names", {})
    tpl = get_template(tname)
    data = rename_doc(json.loads(p.read_text(encoding="utf-8")), names)
    text = rename((d / "transcript.txt").read_text(encoding="utf-8"), names) if transcript else None
    out = d / "export.docx"
    to_docx(tpl, data, out, transcript=text, meta={"asr": "whisper-large-v3-turbo", "llm": meta["llm"]})
    safe = re.sub(r"[^\w-]+", "_", f"{meta['title']}_{tpl['title']}").strip("_") or "sedinta"
    return FileResponse(out, filename=f"{meta['created'][:10]}_{safe}.docx",
                        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.post("/api/meetings/{mid}/retry")
def retry(mid: str):
    d = mdir(mid)
    meta = read_meta(d)
    if meta["status"] != "error":
        raise HTTPException(409, "not failed")
    update_meta(d, lambda m: m.update(status="queued", stage=0, error=None))
    jobs.put(mid)
    return {"ok": True}


@app.get("/api/meetings/{mid}/audio")
def audio(mid: str):
    d = mdir(mid)
    return FileResponse(d / read_meta(d)["audio"])


# ---------- the user's own templates ----------

def save_template(folder: Path, title: str, mapping: list, file: str):
    tpl = build_template(folder.name, title, mapping, folder / "template.docx")
    tpl["file"] = file
    tpl.pop("docx")  # the folder is the source of truth, so the template survives moving ~/meetdoc
    (folder / "template.yaml").write_text(yaml.safe_dump(tpl, allow_unicode=True, sort_keys=False),
                                          encoding="utf-8")


@app.post("/api/templates")
async def upload_template(file: UploadFile = File(...)):
    name = file.filename or "sablon.docx"
    if not name.lower().endswith(".docx"):
        raise HTTPException(400, "Alege un fișier Word .docx")
    slug = re.sub(r"[^a-z0-9]+", "_", plain(Path(name).stem)).strip("_")[:30] or "sablon"
    folder = UTPL / f"u_{slug}"
    n = 2
    while folder.exists():
        folder, n = UTPL / f"u_{slug}_{n}", n + 1
    folder.mkdir(parents=True)
    with (folder / "template.docx").open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    try:
        found = placeholders(folder / "template.docx")
    except Exception as e:
        shutil.rmtree(folder)
        raise HTTPException(400, f"Fișierul nu poate fi citit ca șablon: {str(e)[:200]}")
    if not found:
        shutil.rmtree(folder)
        raise HTTPException(400, "Nu am găsit câmpuri în fișier. Marcați-le în Word cu acolade duble, "
                                 "de ex. {{data}} sau {{hotarari}}.")
    mapping = [{"placeholder": p, "extractor": guess(p), "guessed": True} for p in found]
    save_template(folder, Path(name).stem.replace("_", " "), mapping, name)
    return tpl_public(get_template(folder.name))


def utpl_dir(name: str) -> Path:
    if not re.fullmatch(r"u_[a-z0-9_]+", name) or not (UTPL / name).is_dir():
        raise HTTPException(404, "no such template")
    return UTPL / name


@app.put("/api/templates/{name}")
def edit_template(name: str, body: dict):
    folder = utpl_dir(name)
    tpl = get_template(name)
    old = {m["placeholder"]: m for m in tpl["mapping"]}
    mapping = []
    for m in body.get("mapping", []):
        if m.get("placeholder") not in old or m.get("extractor") not in EXTRACTORS:
            raise HTTPException(400, "bad mapping")
        mapping.append({"placeholder": m["placeholder"], "extractor": m["extractor"],
                        **({"label": str(m["label"])[:80]} if m.get("label") else {}),
                        **({"hint": str(m["hint"])[:300]} if m.get("hint") else {})})
    save_template(folder, str(body.get("title") or tpl["title"]).strip()[:80], mapping, tpl.get("file", ""))
    return tpl_public(get_template(name))


@app.delete("/api/templates/{name}")
def delete_template(name: str):
    shutil.rmtree(utpl_dir(name))
    return {"ok": True}


@app.get("/api/templates/{name}/preview")
def preview(name: str, meeting: str = ""):
    """The Word file as HTML: with highlighted {{placeholders}}, or filled from a meeting."""
    from ..export import docx_html, render_user
    tpl = get_template(name)
    if not tpl.get("docx"):
        raise HTTPException(400, "only for uploaded templates")
    if not meeting:
        return {"html": docx_html(tpl["docx"], highlight=True)}
    d = mdir(meeting)
    meta = read_meta(d)
    p = doc_file(d, meta, name)
    if not p:
        raise HTTPException(409, "not generated for this meeting")
    data = rename_doc(json.loads(p.read_text(encoding="utf-8")), meta.get("speaker_names", {}))
    out = d / f"{name}.preview.docx"
    render_user(tpl, data, out)
    return {"html": docx_html(out)}


@app.get("/api/templates/{name}/file")
def template_file(name: str):
    tpl = get_template(name)
    if not tpl.get("docx"):
        raise HTTPException(404, "no file")
    return FileResponse(tpl["docx"], filename=tpl.get("file") or f"{name}.docx")


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description="meetdoc local web app")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm", default=SETTINGS["llm"])
    a = ap.parse_args()
    SETTINGS["llm"] = a.llm
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", a.port)) == 0:
            raise SystemExit(f"Port {a.port} is already in use: meetdoc-web may already be running "
                             f"(open http://127.0.0.1:{a.port}), or start it with --port {a.port + 1}.")
    HOME.mkdir(parents=True, exist_ok=True)
    # Meetings left half-done by a previous run go back in the queue.
    for p in sorted(HOME.glob("*/meta.json")):
        m = read_meta(p.parent)
        if m["status"] in ("queued", "processing"):
            m["status"] = "queued"
            write_meta(p.parent, m)
            jobs.put(m["id"])
        for t, st in (m.get("extra") or {}).items():
            if st.get("status") in ("queued", "processing"):
                jobs.put((m["id"], t))
    threading.Thread(target=worker, daemon=True).start()
    print(f"meetdoc: http://127.0.0.1:{a.port}  (meetings in {HOME})")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
