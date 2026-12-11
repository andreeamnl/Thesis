# Document facts: gemma3:latest on 16 scripted meetings

Raw = straight from the LLM; grounded = after the transcript check (meetdoc/grounding.py).

| Stage | Category | Recall | Invented items | of which traps | Duplicates | Owner/deadline/vote right |
|---|---|---|---|---|---|---|
| raw | tasks | 91% (21/23) | 1 | 0 | 3 | 81% (34/42) |
| raw | decisions | 44% (11/25) | 4 | 3 | 0 | 100% (8/8) |
| raw | participants | 68% (34/50) | 6 | 0 | 0 | – |
| raw | agenda | 45% (5/11) | 2 | 0 | 1 | – |
| raw | exact fields (date, place, chair...) | 100% (40/40) | | | | |
| grounded | tasks | 87% (20/23) | 1 | 0 | 2 | 80% (32/40) |
| grounded | decisions | 40% (10/25) | 2 | 1 | 0 | 100% (8/8) |
| grounded | participants | 66% (33/50) | 6 | 0 | 0 | – |
| grounded | agenda | 45% (5/11) | 1 | 0 | 1 | – |
| grounded | exact fields (date, place, chair...) | 100% (40/40) | | | | |

ASR on these meetings (Whisper turbo + diacritics prompt): 2.5% to 19.8% WER per meeting; the
highest ones are the Piper and MMS voices mispronouncing names (Gheorghe -> "Găorghe").

Notes from reading the per-item logs (runs/doc_scores/):
- The main weakness is missed decisions (40-44% recall): the model files them as topics or tasks.
- Invented items are few. The transcript check removed 2 of the 3 "trap" decisions (rejected votes
  written as adopted decisions) and 1 invented agenda item.
- Its cost: 1 real decision dropped by the second LLM check, 1 task dropped because ASR garbled
  a name in the quote, 1 participant dropped.
- "Invented participants" are mostly counts ("30 de membri") or ASR-garbled names.
