# Three small LLMs on 16 scripted Romanian meetings

After the grounding check; same transcripts and speaker labels for all models; Ollama, 4-bit,
MacBook Air M1 8 GB. Recall = share of the true items found; invented = items matching no true fact.

| Model | Tasks found | Decisions found | Invented tasks + decisions | Traps taken | Owner/deadline/vote right | Participants named | Date, place, chair... | Fill time per meeting | Check time per meeting |
|---|---|---|---|---|---|---|---|---|---|
| gemma3:latest | 87% | 39% | 4 | 2 | 83% | 66% | 100% | 113 s | 33 s |
| qwen3:4b | 35% | 48% | 2 | 0 | 85% | 0% | 75% | 54 s | 19 s |
| rogemma3:4b | 0% | 0% | 0 | 0 | – | 64% | 95% | 65 s | 13 s |

Totals: 23 tasks, 23 decisions, 50 participants in 16 meetings.

Notes:
- RoGemma 3 4B (OpenLLM-Ro, community 4-bit GGUF by costinstroie; an earlier GGUF by another
  uploader produced garbled text and was discarded) returned empty task and decision lists in
  9 of 16 meetings with the shared prompt. It writes good Romanian otherwise, so this is a
  prompt-following result, not a language one.
- Qwen 3 4B (thinking off) never names participants: it lists "Vorbitor N" or head counts.
- Each model also runs its own second-pass check of tasks and decisions; a fixed judge model
  would separate extraction quality from checking quality.
- Per-model logs: runs/doc_scores/; per-model tables: results/documents_<model>.md.
