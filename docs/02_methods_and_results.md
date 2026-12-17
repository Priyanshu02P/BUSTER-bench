# 2 · Methods and results, experiment by experiment

*Written 2026-12-03, at repo HEAD `a274ca0`. Every number here was read from a committed results file (`notebooks/<id>/workspace/results/` or the experiment's README). Points: "+3.5 points" means +0.035 F1.*

How to read each section: **Question** (what we wanted to know) → **Why** (the gap) → **What we did** → **Results** → **Verdict** (against the rule written before the run) → **How far to trust it**.

---

## Part 0. The set-up shared by every experiment

### Data

| Part | Documents | Mentions | Used for |
|---|---|---|---|
| Train (folds 1 to 3) | 2,270 | 12,486 | training RoBERTa; pool of prompt examples for the LLM |
| Validation (fold 4) | 755 | 4,096 | choosing RoBERTa's best checkpoint; the **only** part allowed for tuning |
| Test (fold 5) | 754 | 4,163 | final scores, never tuned on |
| **LLM sample** | 100 of fold 5 (random seed 13) | 542 | every LLM run (GPU time is limited); the same 100 documents every time |

In the 100-document sample: 224 buyer, 203 target, 47 seller, 13 legal advisor, 24 other advisor, 31 revenue mentions. The small roles are too rare to compare reliably.

### Systems

- **RoBERTa-base** (encoder). Labels each word as the start, inside or outside of a role (BIO tagging). Trained 5 epochs, learning rate 3e-5, batch 16, on 512-token windows overlapping by 128 tokens; the best epoch is chosen on validation loss; seeds 13, 21 and 42. Full data: **0.709 F1 on the full test fold, 0.680 on the 100-document sample** (never mix these two).
- **Qwen2.5-Instruct** (LLM), 3B, 7B and 14B parameters. Documents are cut into 500-word chunks with 100 words of overlap; greedy decoding (always the most likely word). Examples for the prompt are chosen to cover all roles.
  - **Format A:** the model returns a JSON list of `{text, label}`. Each name gets its most common label, then the label is copied to **every** occurrence of that name in the document (label propagation).
  - **Format B:** candidate spans are numbered in the prompt and the model labels each one or says NONE. Candidates come from gold (a cheat, for diagnosis only) or from GLiNER, another model.

### Scoring

- **Main score: typed exact micro-F1.** A predicted mention counts only if its start, end and role all match a gold mention. Micro = pooled over all mentions.
- Also: role macro-F1 (average over the six roles), untyped F1 (role ignored), and an error breakdown: correct, wrong role, boundary (overlaps but not exact), missed, spurious (marked something that is not an answer).
- Three **protocols**: `exact`, `relaxed` (overlap of at least half counts), `unique` (per document and role, compare the **set** of distinct normalised names; position and repeats ignored).
- The scorer (`utils/evaluator.py`, version 1.0.0) is **frozen**: never edited after the start, and every notebook checks that gold scored against itself gives 1.0.

### Statistics

- **Paired document bootstrap:** draw 100 documents with replacement 1,000 times (20,000 for 4.1/4.2), score both systems on the same draw, look at the spread. One shared set of draws (seed 13) for everything, so comparisons are paired.
- At 100 documents a 95% interval is about **±3 points** wide each side. Differences smaller than that are noise.
- 4.1/4.2 test many pairs at once, so they use **Benjamini-Hochberg (BH) correction** at 5% to limit false discoveries.

### Discipline

- **Pre-registration:** the hypothesis, systems, metrics and pass/fail rule are written in `workspace/prereg/` before the run. Verdicts are three-valued: supported, not supported, undecided.
- **Dry run:** `BUSTER_DRY_RUN=1` runs any notebook on fake data with a fake LLM to test the plumbing on a laptop.
- **Run folders:** every run saves `predictions.csv` (one row per predicted mention) and `meta.json` (settings, GPU, tokens, time, which documents), so any run can be re-scored later without a GPU. 4.1 and 4.2 rely on this.

---

## Part 1. Thread A: why does the LLM lose?

### 1.4 · Does the output format limit the LLM? (done)

**Question.** Does Format A (list of names + copy label everywhere) put a ceiling on LLM accuracy, and does a mention-level format (B) fix it?
**Why.** The paper blamed the LLM for over-marking. If our own post-processing creates false marks, that blame is partly misplaced.
**What we did.** (1) Took the **gold answers**, pretended they were a perfect LLM's Format A output, and pushed them through the same post-processing, on all 754 test documents. (2) Counted names with two different gold roles in one document. (3) Ran Qwen2.5-3B, 5 examples, on the 100-document sample with Format A, Format B with gold spans, and Format B with GLiNER spans (threshold 0.3, not tuned).

**Results.**

| Result | Number |
|---|---|
| Perfect LLM through Format A | **0.483 F1** (CI 0.470 to 0.498); precision 0.319, recall 0.991 |
| Same, but labels kept only on gold positions | 0.996 |
| Why the drop | 8,754 spurious marks from copying labels to occurrences annotators did not mark; only 18 wrong-role |
| Names with two gold roles | 17 of 754 documents, 41 of 4,163 mentions |
| Format A, real 3B | 0.215 [0.186, 0.246] |
| Format B, gold spans (cheat) | 0.810; untyped 0.958 |
| Format B, GLiNER spans (realistic) | **0.180**, i.e. **−3.5 points** [−6.6, −0.4] vs Format A |
| GLiNER finds exactly | 61.8% of gold spans (23 candidates per document) |

**Verdict.** H1 (propagation caps F1): supported. H2 (mention-level format helps by ≥ 2 points): **not supported**. Format A kept for later experiments.
**What it means.** Annotators did not mark every repeat of a name, so copying labels everywhere creates "false" marks even when the model is right. Given the correct span, the 3B assigns roles well (0.958 untyped with gold spans); finding spans is the hard part.
**Trust.** High for the ceiling (it is arithmetic on gold). It depends on the annotation convention for repeats, which should be checked in the BUSTER guidelines. Format B result: one model, untuned detector.

### 1.1 · Does a bigger LLM close the gap? (done, confounded)

**Question.** Do 7B and 14B do much better than 3B?
**What we did.** Qwen2.5 3B (16-bit), 7B and 14B (4-bit NF4), Format A, "5-shot", prompt capped at 3,072 tokens, 256 output tokens, 100 documents. RoBERTa reference = full-data RoBERTa (3-seed average) on the same documents.

| System | Typed F1 [95% CI] | Precision | Recall | Spurious per gold mention | Seconds/doc |
|---|---|---|---|---|---|
| Qwen 3B (fp16) | 0.217 [0.183, 0.252] | 0.159 | 0.343 | 1.7 | 6.8 |
| Qwen 7B (NF4) | 0.217 [0.189, 0.248] | 0.145 | 0.432 | 2.4 | 21.2 |
| Qwen 14B (NF4) | 0.246 [0.217, 0.277] | 0.155 | 0.590 | 3.1 | 49.4 |
| RoBERTa (2,270 docs) | **0.680** [0.638, 0.722] | 0.640 | 0.727 | 0.3 | – |

Gap to RoBERTa: −46.3, −46.3, −43.4 points, all clearly real. Size buys recall, not precision. 14B does well only on legal advisor (88.9 F1 on 13 mentions, too few to trust).
**Verdict.** Supported under the written rule, but the "does not fall with size" part passed on a +0.04-point step (the rule had no tolerance).
**Two confounds found afterwards.** (1) The prompt cap cut most prompts to **2 examples**, not 5. (2) 7B/14B were 4-bit, 3B was 16-bit. So the size trend cannot be read as pure size. **Needs a redo** (same precision, full prompts).

### 1.1a · Does number precision change the outcome? (done, partial)

**Question.** With the model fixed, how much do the score and the individual answers change at 32, 16, 8 and 4 bits?
**What we did.** RoBERTa (seed 13, full test fold) and Qwen 3B (100 documents, same set-up as 1.1) at fp32/fp16/int8/NF4/FP4, plus a "noise" arm (re-run, or other batch size). Measured F1 and **mention agreement** (share of predicted mentions identical to the 16-bit run).

| 3B arm | F1 | Change vs fp16 | Answers identical to fp16 | Parse failures |
|---|---|---|---|---|
| fp16 | 0.217 | – | 100% | 1.6% |
| int8 | 0.194 | −2.4 [−5.4, +0.7] | 43.8% | 7.3% |
| NF4 | 0.212 | −0.5 [−3.5, +2.9] | 29.2% | 15.9% |
| FP4 | 0.160 | **−5.8** [−9.0, −2.7] | 25.5% | 11.4% |

RoBERTa: fp32 vs fp16 free; NF4 −0.7 (not significant); FP4 −2.0 (significant); 99.8% of word tags unchanged under NF4 but 25% of exact mentions differ. The RoBERTa int8 arm crashed.
**Verdict.** Not supported as a whole (NF4 beat int8 by 1.85 points, which broke a "no gain" rule whose tolerance, 0.005, was far smaller than the noise).
**What it means.** **F1 hides churn**: most answers change while F1 barely moves. From here on, the project reports mention agreement next to F1. Quantised models also write longer, less well-formed answers.

### 5.1b · Do more prompt examples help, and where does RoBERTa overtake? (done, partial)

**Question.** How does the 3B change from 0 to 20 examples, and at how many labelled documents does RoBERTa pass it?
**What we did.** Qwen 3B fp16, Format A, **no prompt cap**, 768 output tokens, 0/1/3/5 examples (10 crashed, 20 not tried), 100 documents. RoBERTa runs from 5.1a re-scored on the same documents.

| Examples | 0 | 1 | 3 | 5 |
|---|---|---|---|---|
| Typed F1 | 0.115 | 0.186 | 0.205 | 0.216 |
| Precision / recall | 0.116 / 0.114 | 0.138 / 0.284 | 0.141 / 0.373 | 0.141 / 0.461 |
| Spurious marks (542 gold) | 425 | 891 | 1,148 | 1,447 |
| Seconds per document | 4.4 | 4.8 | 10.0 | 20.8 |

- Only the step from 0 to 1 example (+7.1 points) is clearly above noise.
- **Crossover:** RoBERTa's 3-seed average is 10.4 points below the 5-example LLM at 50 documents and 10.0 above at 100 [+6.1, +13.7]. Per seed at 100: +1.5, +3.2 (both within noise) and +25.2. Say "between 50 and 100 documents, seed-dependent".
- A real 5-example prompt scores the same as 1.1's 2-example one (0.216 vs 0.217) with only a third of answers identical.

**Verdict.** **Undecided.** The first half (RoBERTa at 100 beats the 5-shot LLM) holds on the average; the second half (LLM flat by 10 examples) could not be tested. The notebook's printed "saturation = 5" is a bug, not a result.

---

### 2.1 · Does a detector plus an LLM that can say "none" beat the plain prompt? (done)
**Question.** If a separate detector proposes candidate names and the LLM only labels them (or says `NONE`), do the false marks go away?
**What we did.** GLiNER proposes about 23 candidates per document; Qwen 3B (16-bit, 5 examples) assigns a role or `NONE`. Tuned on 100 validation documents, frozen, then run once on the 100 test documents.
- Detect-then-type scores **0.220** against **0.216** for the plain prompt (+0.4 [-3.2, +3.8]): no gain. False marks per true mention fall from 2.67 to 1.99 (target 1.3).
- Even when the true name is among the candidates, the model scores only **0.344**, against 0.810 when it is shown only the true names: it labels about half of the wrong candidates instead of answering `NONE`. About 47 of the 59 points between pipeline and ideal are this "cannot abstain" cost, 12 are names the detector missed.
- The detector's threshold does not matter (scores flat between 0.20 and 0.22 for all settings tried).
**Verdict.** Undecided on the main rule, not supported on the false-mark target. **What it means.** The weak step is rejecting wrong candidates, not choosing a role.

### 3.1 · Does extra context from elsewhere in the document help? (done, exploratory)
**Question.** Does showing the LLM text from outside the 500-word piece (the opening, the most deal-like sentences, a random control, or the whole document) fix buyer-vs-target mistakes, and is any gain due to content or just length?
**What we did.** Same pieces, same three examples, same candidates; only the context changes. Two settings: with the true names given ("oracle"), and with the detector's candidates ("realistic"). Qwen 3B in **4-bit** weights, 100 documents. **Not pre-registered** (the run was flagged exploratory).
| Context | none | opening | deal sentences | random text | whole document |
|---|---|---|---|---|---|
| Typed F1, true names given | 0.610 | 0.613 | 0.577 | 0.598 | 0.581 |
- Deal sentences vs none: **-3.3 [-7.7, +1.1]**; with detector candidates **-2.2 [-4.1, -0.4]** (0.198 vs 0.176): worse, not better. Deal sentences vs random text of the same length: -2.1 [-5.1, +1.1]: no content effect.
- Extra text added 34 wrong-role mistakes [+14, +54] and removed some misses: the model commits more often.
**Verdict.** Not supported (both main hypotheses); the "same result with fewer tokens" test is undecided. **What it means.** For this model and set-up, more context is not the missing ingredient. **Caution.** 4-bit; the same prompts score 6.5 points higher in 16-bit (see 3.3), so this result may not hold at full precision.

### 3.3 · Does writing the deal summary first help? (done)
**Question.** Let the LLM read the document once and write the deal as a short note (buyer, target, seller). Does using that note as a hint improve the labelling, and is the note itself accurate?
**What we did.** Qwen 3B in 16-bit. First a CPU check of saved runs scored as deal tables; then a "best case" test (true names and true note as hint) that had to clear +2 points before any further GPU work; then the note-writing step and the hint-assisted labelling on the detector's candidates.
- Deal-table score of saved runs: plain 5-example prompt **0.512**, RoBERTa trained on 100 documents **0.370** (LLM ahead by 14.2 points [+8.2, +20.5]), though the LLM is 46 points behind at the level of single mentions.
- Best-case test: +6.7 [+2.3, +11.1] (passed; inflated because the hint gives the answer).
- The LLM's own note scores **0.591** as a deal table (+7.9 over the plain prompt, +22.1 over RoBERTa-100).
- Labelling with the predicted note: 0.222 -> **0.250** (+2.8 [+0.0, +5.9]); the lower end of the interval sits at zero. Even with the right name in the note only 49% of true mentions were labelled correctly.
**Verdict.** Mention-level gain: supported, marginal. Note accuracy: supported. **What it means.** The note is a promising deal-level product; as a hint for mentions it adds little because the real bottlenecks (missed names, wrong candidates) are untouched. **Caution.** The strong RoBERTa (2,270 documents) was not scored as deal tables yet, and this notebook uses its own deal-table score, not 4.2's.

### 1.2 · Does a fine-tuned LLM (LoRA) match RoBERTa? (attempted, no result)
**What happened.** Gold labels pass through the new output format (text copied with role tags) without loss (F1 1.000). A 6-step training test passed on a 1.5B model, then the full training ran out of GPU memory in all four fallback modes. The notebook was running an **old, pinned code snapshot**, and the failed memory request matches the size of the full-vocabulary scores for the longest training chunk, which newer code avoids. A bug in the notebook's length check (it measured 2 tokens per example) also hid a training-time estimate of about 5 hours. **No quality or cost number exists.** To be retried on current code.

---

## Part 2. Thread B: data and cost

### 5.1a · How many labelled documents does RoBERTa need? (done)

**What we did.** 7 training sizes × 3 seeds = 21 runs, nested subsets, same settings, full test fold. About 4.8 hours on 2 × T4.

| Training documents | 25 | 50 | 100 | 250 | 500 | 1,000 | 2,270 |
|---|---|---|---|---|---|---|---|
| Typed F1 (3-seed mean) | 0.000 | 0.111 | 0.322 | 0.434 | 0.639 | 0.699 | **0.709** |
| Seed spread (s.d.) | 0 | 0.173 | 0.139 | 0.065 | 0.029 | 0.004 | 0.010 |

- Rises steadily; biggest jump 250 → 500; flat after 1,000.
- At 25 documents nothing is learned. Seller and revenue stay at 0 until 500 documents.
- Even at full data RoBERTa makes 0.28 spurious marks per gold mention: over-marking is not LLM-only, just 10x rarer.

**Verdict.** Supported (monotone curve). **Trust:** high for the shape. The small sizes are a lower bound (fixed number of epochs; small models had less training time).

### 1.3 · Does better serving close the cost gap? (done, partial)

**What we did.** Qwen 3B fp16, real 5-shot, 100 documents, served four ways: HF unbatched (baseline, reused from 5.1b), HF batched, vLLM without and with prefix caching. Cost = GPU-seconds per document. Reference: RoBERTa inference on the same GPU and on CPU.

| Arm | GPU-seconds/doc | × RoBERTa (GPU) | Typed F1 |
|---|---|---|---|
| HF unbatched | 41.6 | 1,672 | 0.216 |
| HF batched | 23.1 | **928** | 0.218 (same quality, 95.8% answers identical) |
| vLLM (both arms) | crashed at start | – | – |
| RoBERTa GPU | 0.025 | 1 | – |

**Verdict.** Not supported (needed ≥ 10x shrink; got 1.8x), for HF only, one timing run. vLLM crashed because of a launch bug (a "daemonic" worker process cannot start vLLM's child process), so **nothing is known about vLLM**.

---

## Part 3. Thread C: are we scoring fairly?

These two experiments needed **no GPU**: they re-score the saved predictions of earlier runs.

### 4.1 · Does the scoring protocol change who wins? (done)

**Question.** If you switch from `exact` to `relaxed` or `unique`, do any two systems swap places by more than chance?
**Why.** 1.4 showed `exact` punishes Format A's label copying; `unique` ignores repeats. If the ranking flips, papers that report only one protocol can mislead.
**What we did.**
- **Panel S:** 11 systems of similar quality (F1 0.11 to 0.42): eight Qwen runs (5.1b, 1.1, 1.4) and RoBERTa trained on 50, 100, 250 documents.
- For each pair of systems (55) and pair of protocols (3): contrast = (difference under protocol X) − (difference under protocol Y), bootstrapped 20,000 times. 165 contrasts, BH-corrected.
- **Controls:** the same model served in different ways (should never "swap"), and RoBERTa models compared only among themselves.
- A "tier (ii) reversal" = the order flips **and** the contrast survives the correction.

| System | exact | unique |
|---|---|---|
| Qwen 14B NF4 | 0.246 | **0.532** |
| Qwen 3B 5-shot | 0.216 | 0.383 |
| RoBERTa, 100 docs | 0.315 | 0.335 |
| RoBERTa, 250 docs | 0.415 | 0.436 |

- **20 of 165** contrasts are significant reversals; 19 involve `unique`; 18 are an LLM vs RoBERTa.
- Rank agreement (Kendall tau-b, 1 = same order): exact vs relaxed 0.93; exact vs unique **0.64**.
- RoBERTa among themselves: 0.91 to 0.97, almost the same order under every protocol.
- Controls: 0 reversals. 17 of 19 `unique` reversals survive a stricter name cleaning.

**Verdict.** H4.1a **supported**.
**Trust.** High that these flips are real. Limits: the RoBERTa models in the panel are small-data ones (full-data RoBERTa was outside the 0.10 to 0.50 entry rule); the 1.1 runs are confounded; 100 documents.

### 4.2 · Does a deal-level score rank systems differently? (done, partial)

**Question.** A user wants one table per document: buyer, target, seller. Does scoring that table change the ranking?
**What we did.**
- Built a "deal" per document: for each of the three roles, the set of distinct companies, after cleaning names ("The Acme Corp." → "acme"), dropping generic words ("the company") and merging aliases ("acme" = "acme technologies").
- **D1** = F1 over those companies (partial credit). **D2** = whole table exactly right. **D3** = buyer and target right.
- Same 11 systems, bootstrap and correction as 4.1; compared D1 with `exact` and with `unique`.

| System | exact | unique | **D1** | D2 |
|---|---|---|---|---|
| Qwen 14B NF4 | 0.246 | 0.532 | **0.694** | **0.33** |
| Qwen 3B 5-shot | 0.216 | 0.383 | 0.580 | 0.21 |
| RoBERTa, 100 docs | 0.315 | 0.335 | 0.428 | 0.12 |
| RoBERTa, 250 docs | 0.415 | 0.436 | 0.596 | 0.29 |

- A perfect Format A LLM: exact 0.483, but **D1 0.994**. The ceiling from 1.4 does not apply at deal level.
- D1 flips 9 pairs against `exact` but only 2 against `unique`. Rank agreement D1 vs unique 0.89, D1 vs exact 0.60.
- Strict tables (D2) are rare for everyone: best 0.33.

**Verdict.** H4.2a supported against both. H4.2c (does a human prefer the D1 winner?) **not run**: the 60-case rating sheet is ready but unanswered. The alias merge is **not yet checked by hand** (50 pairs to label).
**What it means.** The deal view mostly re-says what `unique` says. Its real addition is the strict table score, which shows how far every system is from a usable deal tracker.

---

## Part 4. Not run yet, or run without a result

| ID | What | State |
|---|---|---|
| 1.2 | LoRA fine-tuned LLM vs RoBERTa | attempted 2026-12-15, **no result** (out of memory on an old code snapshot; retry planned) |
| 2.1 | detect-then-type | done: see Part 1 (no gain; the model cannot say NONE) |
| 2.2 to 2.6 | thresholds, deal constraints, better prompts | out of scope (the project tests ten hypotheses only) |
| 3.1, 3.3 | extra context; deal summary first | done: see Part 1 (no gain from context; small gain from the summary hint) |
| 3.2, 3.4, 3.5 | other context ideas | out of scope (the project tests ten hypotheses only) |
| 4.3, 4.4 | annotation errors, 5-seed variance | out of scope (the project tests ten hypotheses only) |
| 5.2, 5.3, 6.1 | silver data, LLM pseudo-labels, other domains | out of scope (the project tests ten hypotheses only) |

The full to-do list with done criteria: `instructions/10_todo.md`.
