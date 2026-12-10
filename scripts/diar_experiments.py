"""Speaker-label accuracy on synthetic meetings built from VoxPopuli Romanian.

VoxPopuli clips (European Parliament speeches) carry a speaker ID, so a meeting
glued together from them has a known "who spoke when". FLEURS has no speaker IDs,
which is why it isn't used here.

  uv run python scripts/diar_experiments.py make  --n 10      # build meetings in data/vox_mix/
  uv run python scripts/diar_experiments.py run               # diarize + score them
  uv run python scripts/diar_experiments.py run --limit 2     # quick trial

Scores: diarization error rate (DER, 0.25 s collar, overlap scored) split into
missed speech, false alarm and speaker confusion, plus speaker-count accuracy
and real-time factor. Results: results/diarization_vox.csv and .md.
"""
import argparse
import csv
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
MIX_DIR = Path("data/vox_mix")
WORK = Path("runs/diar_exp")

# name: (device, give the true number of speakers?)
SETUPS = {
    "cpu-known-n": ("cpu", True),
    "cpu-auto-n": ("cpu", False),
}


# ---------- building meetings ----------

def load_vox(parquet: Path):
    import pyarrow.parquet as pq

    t = pq.read_table(parquet, columns=["audio_id", "speaker_id", "gender", "raw_text", "audio"])
    by_spk = {}
    for row in t.to_pylist():
        if not row["speaker_id"] or not row["raw_text"]:
            continue
        by_spk.setdefault(row["speaker_id"], []).append(row)
    return by_spk


def decode(row) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    a, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def make(args):
    rng = random.Random(args.seed)
    by_spk = load_vox(Path(args.parquet))
    pool = sorted(s for s, rows in by_spk.items() if len(rows) >= 4)
    print(f"{len(pool)} speakers with >= 4 clips")
    MIX_DIR.mkdir(parents=True, exist_ok=True)
    for m in range(args.n):
        k = [2, 3, 4][m % 3]
        spks = rng.sample(pool, k)
        queues = {s: rng.sample(by_spk[s], len(by_spk[s])) for s in spks}
        parts, ref, t, prev = [], [], 0.0, None
        while t < args.minutes * 60:
            choices = [s for s in spks if queues[s] and s != prev] or [s for s in spks if queues[s]]
            if not choices:
                break
            s = rng.choice(choices)
            for _ in range(rng.choice([1, 1, 2])):  # a turn is 1-2 consecutive clips
                if not queues[s]:
                    break
                row = queues[s].pop()
                a = decode(row)
                ref.append({"start": round(t, 2), "end": round(t + len(a) / SR, 2),
                            "speaker": f"spk{s}", "gender": row["gender"], "text": row["raw_text"]})
                parts.append(a)
                t += len(a) / SR
                gap = rng.uniform(0.2, 1.0)
                parts.append(np.zeros(int(gap * SR), np.float32))
                t += gap
            prev = s
        name = f"meet{m:02d}_{k}spk"
        sf.write(MIX_DIR / f"{name}.wav", np.concatenate(parts), SR)
        (MIX_DIR / f"{name}.ref.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
        print(f"{name}: {t / 60:.1f} min, {len(ref)} clips, {k} speakers")


# ---------- scoring ----------

def annotation(turns):
    from pyannote.core import Annotation, Segment

    ann = Annotation()
    for i, x in enumerate(turns):
        ann[Segment(x["start"], x["end"]), i] = x["speaker"]
    return ann


def run(args):
    from pyannote.metrics.diarization import DiarizationErrorRate

    from meetdoc.diarize import load_pipeline, diarize

    meetings = sorted(MIX_DIR.glob("*.ref.json"))[:args.limit or None]
    results = []
    for setup in args.setups.split(","):
        device, known = SETUPS[setup]
        out_dir = WORK / setup
        out_dir.mkdir(parents=True, exist_ok=True)
        pipe = None
        metric = DiarizationErrorRate(collar=0.25)
        n_ok, audio_s, proc_s = 0, 0.0, 0.0
        tot = dict.fromkeys(("total", "missed detection", "false alarm", "confusion"), 0.0)
        for refp in meetings:
            name = refp.name.removesuffix(".ref.json")
            ref = json.loads(refp.read_text(encoding="utf-8"))
            true_n = len({x["speaker"] for x in ref})
            cache = out_dir / f"{name}.json"
            if cache.exists():
                d = json.loads(cache.read_text())
            else:
                audio, _ = sf.read(MIX_DIR / f"{name}.wav", dtype="float32")
                pipe = pipe or load_pipeline(device)
                t = time.time()
                turns = diarize(audio, true_n if known else None, device, pipe=pipe)
                d = {"turns": turns, "secs": round(time.time() - t, 1), "dur": round(len(audio) / SR, 1)}
                cache.write_text(json.dumps(d))
            r = metric(annotation(ref), annotation(d["turns"]), detailed=True)
            for k in tot:
                tot[k] += r[k]
            hyp_n = len({x["speaker"] for x in d["turns"]})
            n_ok += hyp_n == true_n
            audio_s += d["dur"]
            proc_s += d["secs"]
            print(f"[{setup}] {name}: DER {100 * r['diarization error rate']:.1f}% "
                  f"speakers {hyp_n}/{true_n}  {d['secs']:.0f}s for {d['dur']:.0f}s", flush=True)
        res = {"setup": setup, "device": device, "speakers_given": "yes" if known else "no",
               "meetings": len(meetings), "audio_min": round(audio_s / 60, 1),
               "der": round(100 * abs(metric), 2)}
        res.update({k.replace(" ", "_"): round(100 * tot[k] / tot["total"], 2)
                    for k in ("missed detection", "false alarm", "confusion")})
        res.update({"speaker_count_ok": f"{n_ok}/{len(meetings)}",
                    "rtf": round(proc_s / audio_s, 3) if audio_s else ""})
        results.append(res)
        print("  ->", res, flush=True)
        del pipe
    write(results, Path(args.out))


def write(rows, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    md = ["# Speaker labels (pyannote community-1) on VoxPopuli Romanian meetings", "",
          "MacBook Air M1, 8 GB. DER with a 0.25 s collar; RTF = processing time / audio time.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--parquet", default="data/voxpopuli_ro/test.parquet")
    m.add_argument("--n", type=int, default=10)
    m.add_argument("--minutes", type=float, default=4)
    m.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--setups", default=",".join(SETUPS))
    r.add_argument("--limit", type=int)
    r.add_argument("--out", default="results/diarization_vox")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else run(a)


if __name__ == "__main__":
    main()
