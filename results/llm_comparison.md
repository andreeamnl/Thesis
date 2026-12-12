# Three small LLMs on 16 scripted Romanian meetings

After the grounding check, with Gemma 3 as the second-pass checker for every model
(scripts/reground.py); same transcripts and speaker labels for all models; Ollama, 4-bit,
MacBook Air M1 8 GB. Recall = share of the true items found; invented = items matching no true fact.

| Model | Tasks found | Decisions found | Invented tasks + decisions | Traps taken | Owner/deadline/vote right | Participants named | Date, place, chair... | Fill time per meeting |
|---|---|---|---|---|---|---|---|---|
| gemma3:latest | 87% | 39% | 4 | 2 | 83% | 66% | 100% | 113 s |
| qwen3:4b | 35% | 48% | 4 | 2 | 85% | 0% | 75% | 54 s |
| rogemma3:4b | 0% | 35% | 2 | 2 | 75% | 64% | 95% | 65 s |

Totals: 23 tasks, 23 decisions, 50 participants in 16 meetings.

Notes:
- RoGemma 3 4B = OpenLLM-Ro/RoGemma3-4B-Instruct, community 4-bit GGUF by costinstroie. An earlier
  GGUF by another uploader produced garbled text and was discarded. With the shared prompt it
  returned empty task and decision lists in 9 of 16 meetings, though it writes good Romanian.
- Checked by itself, RoGemma rejected every one of its own real tasks and decisions (0% after
  the check); hence one fixed checker for all models. Self-checked outputs are kept as
  runs/<meeting>/<template>.<model>.selfcheck.json.
- Qwen 3 4B (thinking off) never names participants: it lists "Vorbitor N" or head counts.
- Per-model detail: results/documents_<model>.md and runs/doc_scores/.
