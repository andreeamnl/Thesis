"""Whisper setups on the FLEURS Romanian test set (883 clips, 2.5 h).

Each setup transcribes every clip on its own (FLEURS clips are single sentences,
so no VAD is needed) and is scored corpus-wide: WER, CER, WER ignoring diacritics,
real-time factor and peak MLX memory. Hypotheses are cached per clip in
runs/asr_exp/<setup>.jsonl, so an interrupted run resumes where it stopped.

  uv run python scripts/asr_experiments.py --limit 20            # quick trial
  uv run python scripts/asr_experiments.py                       # everything (hours)
  uv run python scripts/asr_experiments.py --setups turbo,turbo-auto

Results: results/asr_fleurs_test.csv and .md (the .md is the thesis table).
"""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

import soundfile as sf

from meetdoc.metrics import norm, scores

MLX = "mlx-community/"
DIACRITICS_PROMPT = "Transcriere în limba română, cu diacritice corecte: ă, â, î, ș, ț."

# name: (model repo, language or None for auto-detect, initial prompt)
SETUPS = {
    "small":           (MLX + "whisper-small-mlx", "ro", None),
    "medium":          (MLX + "whisper-medium-mlx", "ro", None),
    "large-v3":        (MLX + "whisper-large-v3-mlx", "ro", None),
    "turbo":           (MLX + "whisper-large-v3-turbo", "ro", None),
    "turbo-auto":      (MLX + "whisper-large-v3-turbo", None, None),
    "turbo-prompt":    (MLX + "whisper-large-v3-turbo", "ro", DIACRITICS_PROMPT),
}


def load_clips(root: Path, split: str, limit: int | None):
    clips, seen = [], set()
    for r in csv.reader(open(root / f"{split}.tsv", encoding="utf-8"), delimiter="\t",
                        quoting=csv.QUOTE_NONE):  # id, file, raw, normalized, chars, samples, gender
        f = root / split / r[1]
        if r[1] in seen or not f.exists():
            continue
        seen.add(r[1])
        clips.append({"file": r[1], "path": f, "ref": r[2], "gender": r[6]})
    return clips[:limit] if limit else clips


def run_setup(name, clips, out_dir: Path):
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    model, language, prompt = SETUPS[name]
    cache = out_dir / f"{name}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["file"]] = d
    todo = [c for c in clips if c["file"] not in done]
    print(f"[{name}] {len(clips) - len(todo)} cached, {len(todo)} to go", flush=True)

    if todo:  # load (and download) the model before timing anything
        import numpy as np
        mlx_whisper.transcribe(np.zeros(16000, np.float32), path_or_hf_repo=model, language="ro",
                               verbose=None)
    mx.reset_peak_memory()
    with cache.open("a", encoding="utf-8") as fh:
        for i, c in enumerate(todo, 1):
            audio, sr = sf.read(c["path"], dtype="float32")
            assert sr == 16000, c["path"]
            t = time.time()
            out = mlx_whisper.transcribe(audio, path_or_hf_repo=model, language=language,
                                         initial_prompt=prompt, condition_on_previous_text=False,
                                         verbose=None)
            d = {"file": c["file"], "hyp": out["text"].strip(), "lang": out.get("language"),
                 "secs": round(time.time() - t, 3), "dur": round(len(audio) / sr, 3)}
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            fh.flush()
            done[c["file"]] = d
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    peak = mx.get_peak_memory() / 2**30 if todo else None

    ModelHolder.model = None
    gc.collect()
    mx.clear_cache()

    rows = [done[c["file"]] for c in clips]
    refs = [norm(c["ref"]) for c in clips]
    hyps = [norm(r["hyp"]) for r in rows]
    s = scores(refs, hyps)
    audio_s = sum(r["dur"] for r in rows)
    res = {"setup": name, "model": model.split("/")[-1], "language": language or "auto",
           "prompt": "yes" if prompt else "no", "clips": len(rows),
           "audio_min": round(audio_s / 60, 1),
           "wer": round(100 * s["wer"], 2), "cer": round(100 * s["cer"], 2),
           "wer_nodiac": round(100 * s["wer_nodiac"], 2),
           "rtf": round(sum(r["secs"] for r in rows) / audio_s, 3),
           "peak_gb": round(peak, 2) if peak else "",
           "lang_ro": round(100 * sum(r["lang"] == "ro" for r in rows) / len(rows), 1)}
    print(f"  -> WER {res['wer']}%  CER {res['cer']}%  no-diacritics WER {res['wer_nodiac']}%  "
          f"RTF {res['rtf']}", flush=True)
    return res


def write_results(results, out: Path, keep_old=True):
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix(".csv")
    merged = {}
    if keep_old and csv_path.exists():
        merged = {r["setup"]: r for r in csv.DictReader(open(csv_path, encoding="utf-8"))}
    merged.update({r["setup"]: r for r in results})
    rows = [merged[k] for k in SETUPS if k in merged]
    cols = list(rows[0])
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    head = ["Setup", "Model", "Language", "Prompt", "Clips", "WER %", "CER %",
            "WER no diacritics %", "RTF", "Peak MLX GB", "Detected ro %"]
    keys = ["setup", "model", "language", "prompt", "clips", "wer", "cer", "wer_nodiac",
            "rtf", "peak_gb", "lang_ro"]
    md = ["# Whisper on FLEURS Romanian (test split)", "",
          "MacBook Air M1, 8 GB, mlx-whisper, one clip at a time. RTF = processing time / audio time.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} and {out.with_suffix('.md')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleurs", default="data/fleurs_ro")
    ap.add_argument("--split", default="test")
    ap.add_argument("--setups", default=",".join(SETUPS), help=f"comma list of {list(SETUPS)}")
    ap.add_argument("--limit", type=int, help="only the first N clips (trial runs)")
    ap.add_argument("--out", default="results/asr_fleurs_test")
    a = ap.parse_args()

    clips = load_clips(Path(a.fleurs), a.split, a.limit)
    print(f"{len(clips)} clips, {sum(sf.info(c['path']).duration for c in clips) / 60:.0f} min")
    tag = f"{a.split}" + (f"_first{a.limit}" if a.limit else "")
    work = Path("runs/asr_exp") / tag
    work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out if not a.limit else f"{a.out}_first{a.limit}")
    results = []
    for name in a.setups.split(","):
        results.append(run_setup(name, clips, work))
        write_results(results, out)  # after every setup, so partial runs leave a table


if __name__ == "__main__":
    main()
