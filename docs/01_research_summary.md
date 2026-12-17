# 1 · Research summary: the big picture

*Written 2026-12-03, at repo HEAD `a274ca0`; updated 2026-12-17 for the 2.1, 3.1, 3.3 results and the 1.2 attempt (zip without `.git`), for someone new to the project. Numbers come from the committed results files. Where something is a plan or a guess, it says so.*

---

## 1. The project in one paragraph

Companies publish press releases when they buy other companies. A computer system can read such a release and pull out **who bought, who was bought, who sold, which law firms and banks advised, and the revenue figure**. This is called *entity-role extraction*. The BUSTER dataset is a public collection of about 3,800 of these documents with the answers marked by people. This project asks a practical question: **should you use a small model trained on labelled examples (RoBERTa), or a large language model that you just prompt with a few examples (Qwen2.5)?** It also asks why the losing approach loses, what each one costs, and whether the usual way of scoring is fair to both.

## 2. The starting point

The project extends a paper called *"Where Do Entity Roles Break?"*. As the project's notes describe it, the paper found that a prompted LLM does much worse than a fine-tuned encoder on BUSTER, mostly because the LLM **marks too many things** (false alarms) rather than mixing up roles. The paper itself is not in the repository, so its exact numbers (such as a 554x cost gap) have **not been checked here**.

That leaves several open questions, which are the gaps this project goes after:

| Gap left open | Question in plain words |
|---|---|
| **Why** does the LLM over-mark? | Is the model confused, or is the way we turn its answer into labels to blame? |
| **Is it just too small?** | Would a bigger LLM fix it? |
| **Is it the set-up?** | Do more examples in the prompt, or a different number precision, change the picture? |
| **How much data** does the encoder really need? | At what amount of labelled data does training beat prompting? |
| **What does it cost?** | Is the LLM's cost gap real, or caused by slow serving software? |
| **Are we measuring fairly?** | Does the choice of score decide who "wins"? Does the score match what a user actually needs? |

## 3. The three threads and how the experiments connect

Think of the work as three connected threads. Each experiment has an ID (like 1.4) that comes from the project's list of 23 planned hypotheses; **only ten of them are being tested** (1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3).

```
 THREAD A: Why does the LLM lose?          THREAD B: When and at what cost?
 ---------------------------------         --------------------------------
 1.4  output format  ----------+           5.1a  how much data RoBERTa needs
       (finds a hard ceiling)  |              |
 1.1  model size  <------------+              v
       (found 2 confounds)     |           5.1b  more prompt examples + where
         |                     |                 RoBERTa overtakes the LLM
         v                     |              |
 1.1a precision control        |              v
       (explains confound #2)  |           1.3   serving cost
         |                     |
         v                     |
 2.1  detector + LLM "role or NONE"          (no gain)
 3.1  extra context for the LLM              (no gain)
 3.3  deal tuple first, then tag             (small gain)
 1.2  LoRA-tuned LLM                         (attempted, no result)
                               |
                               v
             THREAD C: Are we scoring fairly?
             --------------------------------
             4.1  does the score type flip the winner?
             4.2  a "deal-level" score closer to what a user needs
```

**How they feed each other:**

1. **1.4 came first and changed everything.** It showed that the way LLM answers are turned into labels (copy the label to *every* place the same name appears, called *label propagation*) caps even a **perfect** LLM at 0.483 F1 under the strict score. So part of the LLM's "over-marking" is caused by our pipeline, not by the model. This explains the low LLM numbers in every later experiment.
2. **1.1 (bigger models)** found the gap does not close with size (3B, 7B, 14B all far below RoBERTa). But a check of the run settings showed two problems: the prompts were cut down to about 2 examples instead of 5, and the larger models used 4-bit numbers while the small one used 16-bit. So "size" was mixed with other changes.
3. **1.1a (precision)** was added to measure that second problem. It found that changing number precision barely moves the score but changes most individual answers. This taught the project to report *how many answers changed*, not only the score.
4. **5.1a (data needed)** gave the encoder's learning curve, and **5.1b (prompt examples)** gave the LLM's curve. Put together, they show where RoBERTa overtakes the LLM: somewhere **between 50 and 100 labelled documents**, depending on the random seed. 5.1b also fixed 1.1's prompt problem by using full, uncut 5-example prompts.
5. **1.3 (cost)** reused 5.1b's run as its baseline and asked whether better serving shrinks the cost gap. Batching halved the cost but the gap stays huge (928x). The faster serving engine (vLLM) crashed at start-up, so that part is untested.
6. **4.1 (scoring fairness)** followed directly from 1.4: if copying labels hurts under the strict score, a looser score that ignores repeats should be kinder to LLMs. It is: 20 pairs of systems swap places beyond chance when the score type changes, and 18 of those 20 are an LLM against a small RoBERTa model.
7. **4.2 (deal-level score)** asked what a real user needs: one correct table per document (buyer, target, seller). It found that this score mostly agrees with the loose `unique` score from 4.1, so it adds less new information than hoped.
8. **2.1 (detector first)** tried to cure the false marks: a separate tool proposes candidate names and the LLM only says which role each has, or `NONE`. Result: no better than the plain prompt (0.220 vs 0.216). The LLM almost never says `NONE`: with the right answer among about 25 candidates it still scores only 0.344, against 0.810 when it is shown only the right spans.
9. **3.1 (more context)** tested whether giving the LLM extra text from elsewhere in the document (the opening, the most deal-like sentences, or the whole document) helps it decide buyer vs target. It did not: scores stayed within about 3 points of no extra text, and with real detected spans the extra text made things 2.2 points worse. Text picked for being deal-relevant did no better than random text of the same length. (One quantised 3B model; exploratory.)
10. **3.3 (deal summary first)** let the LLM read the document once and write "buyer / target / seller" as a short note, then used the note as a hint when labelling. The hint helped a little (+2.8 points, borderline). But the note itself, scored as a deal table, is good: 0.591, against 0.512 for the plain prompt and 0.370 for RoBERTa trained on 100 documents. The 2,270-document RoBERTa has not been scored this way yet, so this is not yet a win over the encoder.
11. **1.2 (fine-tuned LLM)** was tried on 2026-12-15 and produced no result: a short test passed, the full training ran out of GPU memory, and the notebook was running an old version of the code. It will be retried on the current code.

## 4. What we can say right now (the story so far)

| # | Claim | How sure |
|---|---|---|
| 1 | A trained RoBERTa beats every prompted Qwen we tried by **43 to 46 points** of F1 on the same 100 documents | Strong |
| 2 | The LLM's problem is **too many false marks**, not mixing up roles | Strong |
| 3 | A big part of that is **our label-copying step**: a perfect LLM is capped at 0.483 under the strict score | Strong (depends on how annotators treated repeated names) |
| 4 | Bigger LLMs and more prompt examples find **more true answers but also more false ones**; precision stays at about 0.12 to 0.16 | Medium (one model family, 100 documents) |
| 5 | Same F1 can hide **very different answers** (only 25 to 44% of answers stay the same when number precision changes) | Strong |
| 6 | RoBERTa overtakes the 5-example LLM at **50 to 100 labelled documents**, and it depends on the seed | Weak to medium |
| 7 | Batched serving only cuts the LLM's cost by **1.8x**; it stays about 900x the encoder's cost | Medium (one timing run, vLLM untested) |
| 8 | **The scoring rule decides who wins** between LLMs and small RoBERTa models | Strong for these systems |
| 9 | A deal-level score **mostly repeats** the loose `unique` score | Medium (manual checks not done yet) |
| 10 | An LLM that can pick candidates but not reject wrong ones ("cannot say NONE") is the main remaining weakness; a better detector or extra context does not fix it | Medium (one 3B model, 100 documents) |
| 11 | **Serving set-up changes the score**: identical prompts give 0.675 (16-bit, two GPUs in parallel) and 0.610 (4-bit, model split) | Medium (two unpaired intervals) |
| 12 | As a **deal table** an LLM outperforms an encoder trained on 100 documents (0.51 vs 0.37), and a one-call summary gets 0.59 | Weak to medium (the full-data encoder was not scored this way) |

## 5. What is still missing before a paper

- **A fair size comparison (redo 1.1).** Same number precision for every size, full 5-example prompts.
- **A fine-tuned LLM (1.2, LoRA).** The first GPU attempt (2026-12-15) produced no result: the full training ran out of memory on an old code snapshot. Without a result, a reviewer can say "you compared a trained model with an untrained one".
- **The 10- and 20-example prompt levels (5.1b).** Needed to say whether the LLM stops improving.
- **vLLM cost numbers (1.3).** Needed before claiming anything about modern serving.
- **The encoder at deal level.** Score the 2,270-document RoBERTa as deal tables, so the 3.3 comparison is against the strong encoder.
- **The manual checks in 4.2** (alias spot check, human preference rating).
- **Results on the full test set for LLMs.** Every LLM number is on 100 documents, where the uncertainty is about ±3 points.

The project's own plan groups this into a first paper: a fair quality-and-cost study (1.1 + 1.2 + 1.3 + 4.1 + 5.1). The detect-then-type ideas (2.x) and context ideas (3.x) are later papers.

## 6. Words you will meet

| Word | Meaning |
|---|---|
| **Entity / mention** | A name or figure in the text, at a specific position. "Acme" mentioned 3 times = 3 mentions |
| **Role** | What the entity does in the deal: buyer, target (acquired), seller, legal advisor, other advisor, revenue |
| **Encoder (RoBERTa)** | A smaller model that reads text and labels each word. Must be trained on labelled examples |
| **LLM (Qwen2.5)** | A large model that writes text. Here it is told the task in a prompt with a few examples ("few-shot") |
| **Shots** | Worked examples placed in the prompt |
| **Precision / recall / F1** | Precision = share of its marks that are right. Recall = share of true answers it found. F1 = a balance of the two (0 to 1) |
| **Typed exact F1** | The main score: a mark counts only if the position **and** the role are exactly right |
| **Protocol** | The scoring rule: `exact`, `relaxed` (overlap is enough), `unique` (each distinct name once per document and role) |
| **Label propagation** | Our step that copies the LLM's label to every place the same name appears |
| **Format A / B / C** | Ways the LLM answers: A = list of (name, role); B = pick roles for numbered candidate spans; C = rewrite the text with role tags |
| **Bootstrap / CI** | Re-sampling the documents many times to see how much a score could move by chance. A 95% CI is the likely range |
| **Pre-registration** | Writing the hypothesis and the pass/fail rule **before** running, so results cannot bend the rule |
| **Quantisation** | Storing model numbers with fewer bits (16, 8 or 4) to save memory |
| **LoRA** | A cheap way to fine-tune a large model by training small add-on weights |
