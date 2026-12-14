"""Offline proof: run the whole pipeline on a recording and log every network connection
opened by the pipeline's processes and by Ollama.

  uv run python scripts/offline_check.py data/synth/m01_scoala_consiliu.wav --speakers 3

Polls `lsof -i` every 0.2 s for the pipeline's process tree and the Ollama processes, and
records every remote address. Connections to 127.0.0.1 / ::1 (the pipeline talking to the
local Ollama server) are local; anything else would be data leaving the machine.
Writes results/offline_check.md.

Limits: polling can miss a connection that opens and closes within 0.2 s. For the thesis,
pair this with the Wi-Fi-off run (the pipeline must still finish) or a packet capture:
  sudo tcpdump -i any -n 'not host 127.0.0.1 and not host ::1' -w offline.pcap
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

LOCAL = re.compile(r"^(127\.|\[::1\]|::1|localhost|\*)")


def tree(root: int) -> set[int]:
    pids, todo = {root}, [root]
    while todo:
        out = subprocess.run(["pgrep", "-P", str(todo.pop())], capture_output=True, text=True).stdout
        for p in map(int, out.split()):
            if p not in pids:
                pids.add(p)
                todo.append(p)
    return pids


def ollama_pids() -> set[int]:
    out = subprocess.run(["pgrep", "-i", "ollama"], capture_output=True, text=True).stdout
    return set(map(int, out.split()))


def watch(root: int, seen: dict, stop: threading.Event):
    while not stop.is_set():
        pids = tree(root) | ollama_pids()
        out = subprocess.run(["lsof", "-nP", "-i", "-a", "-p", ",".join(map(str, pids))],
                             capture_output=True, text=True).stdout
        for line in out.splitlines()[1:]:
            parts = line.split()
            name = parts[0]
            addr = parts[8] if len(parts) > 8 else ""
            remote = addr.split("->")[1] if "->" in addr else None
            key = (name, remote or addr)
            if key not in seen:
                seen[key] = {"proc": name, "remote": remote, "local_only": remote is None or bool(LOCAL.match(remote)),
                             "first_seen": datetime.now().strftime("%H:%M:%S")}
        stop.wait(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--speakers", type=int)
    ap.add_argument("-t", "--template", default="minutes")
    a = ap.parse_args()

    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    cmd = [sys.executable, "-m", "meetdoc.cli", a.audio, "-t", a.template, "--force", "--workdir", "runs/offline_check"]
    if a.speakers:
        cmd += ["--speakers", str(a.speakers)]
    wifi = subprocess.run(["networksetup", "-getairportpower", "en0"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env)
    seen, stop = {}, threading.Event()
    th = threading.Thread(target=watch, args=(proc.pid, seen, stop), daemon=True)
    th.start()
    proc.wait()
    stop.set()
    th.join()
    secs = time.time() - t0
    outside = [s for s in seen.values() if not s["local_only"]]
    rows = "\n".join(f"| {s['first_seen']} | {s['proc']} | {s['remote'] or '(listening)'} | "
                     f"{'local' if s['local_only'] else '**outside**'} |" for s in seen.values())
    md = f"""# Offline check

Run on {datetime.now():%Y-%m-%d %H:%M}, {Path(a.audio).name}, pipeline exit code {proc.returncode},
{secs / 60:.1f} min. Wi-Fi: {wifi}. Hugging Face offline mode forced.

**Connections leaving the machine: {len(outside)}**

| First seen | Process | Remote address | |
|---|---|---|---|
{rows or "| | (no network sockets at all) | | |"}

Method: `lsof -i` polled every 0.2 s over the pipeline's process tree and Ollama
(scripts/offline_check.py). 127.0.0.1 / ::1 is the pipeline talking to the local Ollama server.
"""
    out = Path("results/offline_check.md")
    out.write_text(md, encoding="utf-8")
    print(md)
    sys.exit(1 if outside or proc.returncode else 0)


if __name__ == "__main__":
    main()
