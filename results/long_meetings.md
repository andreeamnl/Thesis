# Long meetings: one pass vs. chunked (gemma3:latest, MacBook Air M1 8 GB)

2 meetings per length (3 scripted meetings inside VoxPopuli filler). After the grounding check.
Peak memory = Ollama's loaded model (weights + context cache).

| Length | Mode | Tasks found | Decisions found | Invented | Traps | Fill time | Peak memory |
|---|---|---|---|---|---|---|---|
| 15 min | chunked | 47% (7/15) | 18% (2/11) | 3 | 1 | 4.5 min | 4.1 GB |
| 15 min | chunked600 | 93% (14/15) | 36% (4/11) | 6 | 1 | 10.3 min | 4.1 GB |
| 15 min | onepass-8k | 47% (7/15) | 18% (2/11) | 3 | 1 | 4.4 min | 4.1 GB |
| 15 min | onepass-fit | 47% (7/15) | 18% (2/11) | 2 | 1 | 4.1 min | 4.1 GB |
| 30 min | chunked | 27% (4/15) | 18% (2/11) | 1 | 0 | 20.0 min | 4.1 GB |
| 30 min | chunked600 | 60% (9/15) | 9% (1/11) | 5 | 1 | 21.7 min | 4.1 GB |
| 30 min | onepass-8k | 7% (1/15) | 0% (0/11) | 0 | 0 | 4.8 min | 4.1 GB |
| 30 min | onepass-fit | 7% (1/15) | 0% (0/11) | 3 | 1 | 5.5 min | 4.1 GB |
| 60 min | chunked | 27% (4/15) | 0% (0/11) | 3 | 0 | 17.6 min | 4.1 GB |
| 60 min | chunked600 | 53% (8/15) | 27% (3/11) | 9 | 1 | 50.6 min | 4.1 GB |
| 60 min | onepass-8k | 7% (1/15) | 0% (0/11) | 0 | 0 | 5.3 min | 4.1 GB |
| 60 min | onepass-fit | 0% (0/15) | 0% (0/11) | 1 | 0 | 6.9 min | 4.3 GB |
| 90 min | chunked | 7% (1/15) | 0% (0/11) | 0 | 0 | 37.9 min | 4.1 GB |
| 90 min | chunked600 | 67% (10/15) | 27% (3/11) | 9 | 0 | 73.1 min | 4.1 GB |
| 90 min | onepass-8k | 0% (0/15) | 0% (0/11) | 0 | 0 | 3.6 min | 4.1 GB |
| 90 min | onepass-fit | 0% (0/15) | 0% (0/11) | 0 | 0 | 7.3 min | 4.5 GB |

Findings:
- One pass is unusable past ~15 min, even when the whole transcript fits in the context (onepass-fit):
  the 4B model reads long input poorly, so memory is not the limit (4.1-4.5 GB in every mode).
- Parts of ~600 words (about 4 min of speech) are the only setup that keeps most tasks
  (53-93%), at the cost of more invented items (5-9 per two meetings) and time close to the
  meeting's own length on an M1 8 GB. 600 words is now the default (`--chunk-words`).
- Gemma's JSON output was cut off on several parts (looping); output is capped at 3000 tokens
  and partial JSON is recovered (meetdoc/llm.py parse_json).
