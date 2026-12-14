"""meetdoc: offline meeting audio -> Romanian minutes (DOCX).

Stages run one after another and save results in a work folder, so a rerun
skips finished stages (use --force to redo them) and each model is freed
before the next one loads.
"""
import argparse
import json
import os
import time
from pathlib import Path

from . import asr, llm

# No usage reporting from the libraries we use (Hugging Face, pyannote, Gradio-style tooling).
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"


def _cached(path: Path, force: bool, fn):
    if path.exists() and not force:
        print(f"  (reusing {path.name})")
        return json.loads(path.read_text(encoding="utf-8"))
    t = time.time()
    result = fn()
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  done in {time.time() - t:.0f}s -> {path}")
    return result


def run(args):
    from .audio import load_audio
    from .templates import load_template

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        raise SystemExit(f"File not found: {audio_path}\nGive the path to a real recording, "
                         "e.g. uv run meetdoc data/test_mix.wav")
    work = Path(args.workdir) / audio_path.stem
    work.mkdir(parents=True, exist_ok=True)
    tpl = load_template(args.template)
    audio = None

    def get_audio():
        nonlocal audio
        if audio is None:
            audio = load_audio(str(audio_path))
            print(f"  audio: {len(audio) / 16000:.0f}s")
        return audio

    print("[1/4] Speech detection + transcription")
    def do_asr():
        from .vad import speech_chunks
        chunks = speech_chunks(get_audio())
        print(f"  {len(chunks)} speech chunks")
        return asr.transcribe(get_audio(), chunks, model=args.whisper,
                              language=args.language,
                              initial_prompt=asr.build_prompt(args.prompt, args.language, args.whisper))
    segments = _cached(work / "transcript.json", args.force, do_asr)

    print("[2/4] Speaker labels")
    if args.no_diarize:
        print("  skipped (--no-diarize)")
    else:
        from .diarize import assign_speakers, diarize
        try:
            turns = _cached(work / "speakers.json", args.force,
                            lambda: diarize(get_audio(), args.speakers, args.device))
            segments = assign_speakers(segments, turns)
        except Exception as e:  # usually: no HF token / terms not accepted yet
            print(f"  skipped: {type(e).__name__}: {str(e)[:200]}")
            print("  (run `uvx hf auth login` and accept the model terms to enable it)")

    text = llm.transcript_text(segments)
    (work / "transcript.txt").write_text(text, encoding="utf-8")

    print(f"[3/4] Filling '{tpl['name']}' with {args.llm}")
    stem = f"{tpl['name']}.{args.llm.replace(':', '_')}"
    long = args.chunk_words and len(text.split()) > args.chunk_words
    if long:
        stem += f".chunk{args.chunk_words}"
        print(f"  long transcript ({len(text.split())} words): filling in parts of ~{args.chunk_words} words")
    raw = _cached(work / f"{stem}.raw.json", args.force,
                  lambda: llm.fill_template_chunked(tpl, text, model=args.llm, num_ctx=args.ctx,
                                                    chunk_words=args.chunk_words) if long
                  else llm.fill_template(tpl, text, model=args.llm, num_ctx=args.ctx))

    print("  checking every item against the transcript")
    from .grounding import ground, summary
    t = time.time()
    data, report = ground(tpl, raw, text, llm_model=None if args.no_verify else (args.verify_llm or args.llm))
    (work / f"{stem}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / f"{stem}.grounding.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print(f"  {summary(report)} ({time.time() - t:.0f}s)")
    for d in report["dropped"]:
        print(f"    dropped {d['field']}: {d['item'][:70]!r} ({d['reason'][:80]})")
    for c in report["cleared"]:
        print(f"    cleared {c['field']}: {c['value'][:70]!r}")

    print("[4/4] Word export")
    from .export import to_docx
    out = Path(args.out) if args.out else work / f"{audio_path.stem}_{tpl['name']}.docx"
    to_docx(tpl, data, out, transcript=None if args.no_transcript else text,
            meta={"asr": asr.resolve(args.whisper).split("/")[-1], "llm": args.llm})
    print(f"  saved {out}")


def main():
    from .templates import list_templates

    p = argparse.ArgumentParser(prog="meetdoc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", help="meeting recording (wav, flac, mp3, ogg, m4a, mp4...)")
    p.add_argument("-t", "--template", default="minutes", help=f"one of {list_templates()} or a .yaml path")
    p.add_argument("-o", "--out", help="output .docx (default: in the work folder)")
    p.add_argument("--workdir", default="runs")
    p.add_argument("--language", default="ro")
    p.add_argument("--whisper", default=asr.DEFAULT_MODEL,
                   help="moldovan (fine-tuned, default if installed), standard, or an MLX model path/repo")
    p.add_argument("--prompt", help="extra Whisper prompt: domain terms and names (added to the default diacritics prompt)")
    p.add_argument("--llm", default=llm.DEFAULT_MODEL, help="Ollama model name")
    p.add_argument("--ctx", type=int, default=8192, help="LLM context window (tokens)")
    p.add_argument("--chunk-words", type=int, default=600,
                   help="fill long transcripts in parts of this many words, then merge (0 = one pass)")
    p.add_argument("--speakers", type=int, help="number of speakers, if known")
    p.add_argument("--device", default="cpu", help="diarization device: cpu or mps")
    p.add_argument("--no-diarize", action="store_true")
    p.add_argument("--verify-llm", help="model for the second-pass check (default: same as --llm)")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the second LLM pass that checks tasks/decisions (quote check still runs)")
    p.add_argument("--no-transcript", action="store_true", help="don't append transcript to DOCX")
    p.add_argument("--force", action="store_true", help="redo all stages")
    run(p.parse_args())


if __name__ == "__main__":
    main()
