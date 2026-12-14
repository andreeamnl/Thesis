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

from ..templates import list_templates, load_template

HOME = Path(os.environ.get("MEETDOC_HOME", Path.home() / "meetdoc")).expanduser()
STATIC = Path(__file__).parent / "static"
STAGES = ["Transcriere", "Identificarea vorbitorilor", "Redactarea documentului", "Fișier Word"]
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".webm", ".aac", ".opus"}

app = FastAPI(title="meetdoc", docs_url=None, redoc_url=None)
jobs: "queue.Queue[str]" = queue.Queue()
SETTINGS = {"llm": "gemma3:latest"}


# ---------- storage ----------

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


def doc_file(d: Path, meta: dict) -> Path | None:
    """The grounded document the pipeline wrote (not the raw/report/edited files)."""
    edited = d / "document.edited.json"
    if edited.exists():
        return edited
    tag = meta["llm"].replace(":", "_")
    for p in sorted(d.glob(f"{meta['template']}.{tag}*.json")):
        if not re.search(r"\.(raw|grounding|selfcheck)\.json$", p.name):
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

def worker():
    while True:
        mid = jobs.get()
        d = HOME / mid
        meta = read_meta(d)
        meta.update(status="processing", stage=0, started=time.time(), error=None)
        write_meta(d, meta)
        cmd = [sys.executable, "-m", "meetdoc.cli", str(d / meta["audio"]), "--workdir", str(HOME),
               "-t", meta["template"], "--llm", meta["llm"], "--no-transcript",
               "-o", str(d / "document.docx")]
        if meta.get("speakers"):
            cmd += ["--speakers", str(meta["speakers"])]
        if meta.get("prompt"):
            cmd += ["--prompt", meta["prompt"]]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"}
        log = (d / "process.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            m = re.match(r"\[(\d)/4\]", line)
            if m:
                meta["stage"] = int(m.group(1)) - 1
                write_meta(d, meta)
        proc.wait()
        log.close()
        meta["finished"] = time.time()
        if proc.returncode == 0 and doc_file(d, meta):
            meta.update(status="ready", stage=len(STAGES))
        else:
            tail = (d / "process.log").read_text(encoding="utf-8").strip().splitlines()[-3:]
            meta.update(status="error", error=" | ".join(tail)[-400:])
        write_meta(d, meta)


# ---------- API ----------

@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/info")
def info():
    templates = []
    for t in list_templates():
        tpl = load_template(t)
        templates.append({"name": t, "title": tpl["title"], "fields": tpl["fields"],
                          "signatures": tpl.get("signatures", [])})
    return {"home": str(HOME), "templates": templates, "llm": SETTINGS["llm"], "queue": jobs.qsize()}


@app.get("/api/meetings")
def meetings():
    out = []
    for d in sorted(HOME.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        m = read_meta(d.parent)
        out.append({k: m.get(k) for k in ("id", "title", "created", "template", "status", "duration", "stage")})
    return out


@app.post("/api/meetings")
async def create(file: UploadFile = File(...), title: str = Form(""), template: str = Form("minutes"),
                 speakers: int = Form(0), prompt: str = Form("")):
    if template not in list_templates():
        raise HTTPException(400, "unknown template")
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
def meeting(mid: str):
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
    p = doc_file(d, meta) if meta["status"] == "ready" else None
    if p:
        out["document"] = json.loads(p.read_text(encoding="utf-8"))
        out["edited"] = p.name == "document.edited.json"
        tpl = load_template(meta["template"])
        out["template_def"] = {"title": tpl["title"], "fields": tpl["fields"],
                               "signatures": tpl.get("signatures", [])}
        rep = next(iter(sorted(d.glob("*.grounding.json"))), None)
        if rep:
            r = json.loads(rep.read_text(encoding="utf-8"))
            out["check"] = {"dropped": len(r["dropped"]), "cleared": len(r["cleared"]), "kept": r["kept"]}
    out["names"] = names
    return out


@app.put("/api/meetings/{mid}/speakers")
def set_speakers(mid: str, body: dict):
    d = mdir(mid)
    meta = read_meta(d)
    meta["speaker_names"] = {k: str(v)[:80] for k, v in body.get("names", {}).items()
                             if re.fullmatch(r"Vorbitor \d+", k)}
    write_meta(d, meta)
    return {"ok": True}


@app.put("/api/meetings/{mid}/document")
def set_document(mid: str, body: dict):
    d = mdir(mid)
    meta = read_meta(d)
    if meta["status"] != "ready":
        raise HTTPException(409, "not ready")
    (d / "document.edited.json").write_text(json.dumps(body["document"], ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    return {"ok": True}


@app.put("/api/meetings/{mid}/title")
def set_title(mid: str, body: dict):
    d = mdir(mid)
    meta = read_meta(d)
    meta["title"] = str(body.get("title", "")).strip()[:120] or meta["title"]
    write_meta(d, meta)
    return {"ok": True}


@app.get("/api/meetings/{mid}/export.docx")
def export(mid: str, transcript: bool = True):
    from ..export import to_docx
    d = mdir(mid)
    meta = read_meta(d)
    p = doc_file(d, meta)
    if not p:
        raise HTTPException(409, "not ready")
    names = meta.get("speaker_names", {})
    tpl = load_template(meta["template"])
    data = rename_doc(json.loads(p.read_text(encoding="utf-8")), names)
    text = rename((d / "transcript.txt").read_text(encoding="utf-8"), names) if transcript else None
    out = d / "export.docx"
    to_docx(tpl, data, out, transcript=text, meta={"asr": "whisper-large-v3-turbo", "llm": meta["llm"]})
    safe = re.sub(r"[^\w-]+", "_", meta["title"]).strip("_") or "sedinta"
    return FileResponse(out, filename=f"{meta['created'][:10]}_{safe}.docx",
                        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.post("/api/meetings/{mid}/retry")
def retry(mid: str):
    d = mdir(mid)
    meta = read_meta(d)
    if meta["status"] != "error":
        raise HTTPException(409, "not failed")
    meta.update(status="queued", stage=0, error=None)
    write_meta(d, meta)
    jobs.put(mid)
    return {"ok": True}


@app.get("/api/meetings/{mid}/audio")
def audio(mid: str):
    d = mdir(mid)
    return FileResponse(d / read_meta(d)["audio"])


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
    threading.Thread(target=worker, daemon=True).start()
    print(f"meetdoc: http://127.0.0.1:{a.port}  (meetings in {HOME})")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
