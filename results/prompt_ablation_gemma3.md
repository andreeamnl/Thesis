# Prompt ablation: gemma3 4B on 16 scripted meetings (after grounding)

Same transcripts and speaker labels; only the extraction prompt changes. Temperature 0.

| Prompt | Category | Recall | Invented | of which traps |
|---|---|---|---|---|
| v1: original strict rules (kept) | tasks | 87% (20/23) | 1 | 0 |
| v1: original strict rules (kept) | decisions | 39% (9/23) | 3 | 2 |
| v1: original strict rules (kept) | participants | 66% (33/50) | 6 | 0 |
| v1: original strict rules (kept) | agenda | 45% (5/11) | 1 | 0 |
| v2: + what counts as a decision | tasks | 61% (14/23) | 1 | 1 |
| v2: + what counts as a decision | decisions | 52% (12/23) | 3 | 0 |
| v2: + what counts as a decision | participants | 52% (26/50) | 3 | 0 |
| v2: + what counts as a decision | agenda | 45% (5/11) | 5 | 0 |
| v3: v2 + "task or decision?" rule | tasks | 65% (15/23) | 2 | 2 |
| v3: v2 + "task or decision?" rule | decisions | 52% (12/23) | 6 | 1 |
| v3: v2 + "task or decision?" rule | participants | 72% (36/50) | 2 | 0 |
| v3: v2 + "task or decision?" rule | agenda | 73% (8/11) | 5 | 0 |

Finding: with a 4B model, clearer decision rules move items between fields instead of
improving extraction. v2/v3 found more decisions but lost tasks and invented more, so the
original prompt (v1) stays the default. Caveat: tuned and scored on the same 16 meetings.

## Prompt changes tested (diff against v1)

```diff
diff --git a/meetdoc/llm.py b/meetdoc/llm.py
index afd6022..396b4cc 100644
--- a/meetdoc/llm.py
+++ b/meetdoc/llm.py
@@ -33,9 +33,20 @@ RULES = """Reguli stricte:
 3. Sarcini: doar dacă cineva cere, atribuie sau își asumă explicit o acțiune
    (de ex. „Ion va trimite…”, „te rog să…”, „mă ocup eu de…”). O problemă, o știre
    sau un subiect discutat NU este o sarcină.
-4. Decizii / hotărâri: doar dacă participanții au decis sau au votat explicit.
-5. O listă goală este răspunsul corect când nu există astfel de elemente.
-6. Nume, date, termene, locuri și cifre: doar dacă sunt rostite; altfel „nespecificat”."""
+4. Decizii: tot ce grupul sau conducătorul ședinței stabilește explicit că se va face sau NU se
+   va face, chiar dacă o spune o singură persoană (de ex. „am decis…”, „am stabilit…”,
+   „alegem…”, „continuăm…”, „păstrăm…”, „aprobăm…”, „nu facem…”). Trece decizia în lista de
+   decizii chiar dacă apare și la subiecte sau sarcini.
+   NU sunt decizii: propunerile respinse la vot, subiectele amânate („discutăm altă dată”),
+   zvonurile, ideile fără concluzie și simplele informații.
+   Sarcină sau decizie? Ce are de făcut o anumită persoană („X, te rog să…”, „mă ocup eu”)
+   este SARCINĂ, nu decizie. Ce se va întâmpla în general („lansăm pe…”, „alegem coperta…”)
+   este DECIZIE. Fiecare sarcină cerută sau asumată trebuie să apară în lista de sarcini.
+   Dacă o sarcină e mutată de la o persoană la alta, păstreaz-o doar la persoana finală.
+5. Hotărâri adoptate (proces-verbal): doar propunerile adoptate prin vot. O propunere respinsă
+   la vot nu este o hotărâre adoptată.
+6. O listă goală este răspunsul corect doar când chiar nu există astfel de elemente.
+7. Nume, date, termene, locuri și cifre: doar dacă sunt rostite; altfel „nespecificat”."""
 
 
 def fill_template(tpl, transcript: str, model=DEFAULT_MODEL, num_ctx=8192):
diff --git a/meetdoc/templates/minutes.yaml b/meetdoc/templates/minutes.yaml
index a3ad73e..14305b9 100644
--- a/meetdoc/templates/minutes.yaml
+++ b/meetdoc/templates/minutes.yaml
@@ -27,8 +27,8 @@ fields:
   - key: decizii
     label: Decizii
     type: list
-    hint: "doar decizii luate explicit; altfel listă goală"
-    verify: "Fragmentul arată că participanții au luat explicit această decizie?"
+    hint: "tot ce s-a stabilit explicit că se face sau nu se face; nu propuneri amânate sau idei fără concluzie"
+    verify: "Fragmentul arată că s-a stabilit explicit acest lucru, de către grup sau de conducătorul ședinței?"
   - key: actiuni
     label: Sarcini
     type: table
diff --git a/meetdoc/templates/proces_verbal.yaml b/meetdoc/templates/proces_verbal.yaml
index ea49c46..112f162 100644
--- a/meetdoc/templates/proces_verbal.yaml
+++ b/meetdoc/templates/proces_verbal.yaml
@@ -20,8 +20,8 @@ fields:
   - key: hotarari
     label: Hotărâri adoptate
     type: table
-    hint: "doar hotărâri adoptate explicit; altfel listă goală"
+    hint: "doar propunerile adoptate prin vot; cele respinse la vot nu se trec aici"
     columns: {hotarare: Hotărâre, vot: Rezultatul votului}
     literal: [vot]
-    verify: "Fragmentul arată că această hotărâre a fost adoptată explicit (votată sau aprobată)?"
+    verify: "Fragmentul arată că această hotărâre a fost adoptată la vot? Dacă a fost respinsă, răspunde false."
 signatures: [Președinte, Secretar]
```
