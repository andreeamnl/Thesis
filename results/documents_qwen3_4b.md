# Document facts: qwen3:4b on 16 scripted meetings

Raw = straight from the LLM; grounded = after the transcript check (meetdoc/grounding.py).

| Stage | Category | Recall | Invented items | of which traps | Duplicates | Owner/deadline/vote right |
|---|---|---|---|---|---|---|
| raw | tasks | 35% (8/23) | 1 | 1 | 0 | 81% (13/16) |
| raw | decisions | 48% (11/23) | 3 | 1 | 0 | 100% (4/4) |
| raw | participants | 0% (0/50) | 6 | 0 | 0 | – |
| raw | agenda | 100% (11/11) | 0 | 0 | 0 | – |
| raw | exact fields (date, place, chair...) | 75% (30/40) | | | | |
| grounded | tasks | 35% (8/23) | 1 | 1 | 0 | 81% (13/16) |
| grounded | decisions | 48% (11/23) | 3 | 1 | 0 | 100% (4/4) |
| grounded | participants | 0% (0/50) | 5 | 0 | 0 | – |
| grounded | agenda | 100% (11/11) | 0 | 0 | 0 | – |
| grounded | exact fields (date, place, chair...) | 75% (30/40) | | | | |
