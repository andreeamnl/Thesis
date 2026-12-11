# Document facts: gemma3:latest on 16 scripted meetings

Raw = straight from the LLM; grounded = after the transcript check (meetdoc/grounding.py).

| Stage | Category | Recall | Invented items | of which traps | Duplicates | Owner/deadline/vote right |
|---|---|---|---|---|---|---|
| raw | tasks | 91% (21/23) | 1 | 0 | 3 | 81% (34/42) |
| raw | decisions | 43% (10/23) | 4 | 3 | 0 | 100% (7/7) |
| raw | participants | 68% (34/50) | 6 | 0 | 0 | – |
| raw | agenda | 45% (5/11) | 2 | 0 | 1 | – |
| raw | exact fields (date, place, chair...) | 100% (40/40) | | | | |
| grounded | tasks | 87% (20/23) | 1 | 0 | 2 | 80% (32/40) |
| grounded | decisions | 39% (9/23) | 3 | 2 | 0 | 100% (7/7) |
| grounded | participants | 66% (33/50) | 6 | 0 | 0 | – |
| grounded | agenda | 45% (5/11) | 1 | 0 | 1 | – |
| grounded | exact fields (date, place, chair...) | 100% (40/40) | | | | |

ASR on these meetings (Whisper turbo + diacritics prompt): 2.5% to 19.8% WER per meeting; the
highest ones are the Piper and MMS voices mispronouncing names.

Notes from the per-item logs (runs/doc_scores/):
- The main weakness is missed decisions: in 9 of 16 meetings the decision list was empty.
  Clearer decision rules did not help overall (results/prompt_ablation_gemma3.md).
- Invented items are few. The transcript check removed 1 of 3 trap decisions here and
  1 invented agenda item; it also dropped 1 real decision, 1 task and 1 participant.
- "Invented participants" are mostly counts ("30 de membri") or ASR-garbled names.
