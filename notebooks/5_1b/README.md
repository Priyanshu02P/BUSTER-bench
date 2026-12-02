# 5.1b · LLM shots curve and the RoBERTa crossover: where does a fine-tuned encoder overtake a few-shot LLM?

Status: **run, partial** (Kaggle, 2 × Tesla T4, 2026-12-01). Shot levels **0, 1, 3 and 5 ran; 10 and 20 did not** (the 10-shot run failed at start-up and 20 was skipped). About 67 minutes of wall-clock for the four levels.
Notebook: [`5-1b-shots-curve.ipynb`](5-1b-shots-curve.ipynb) · Pre-registration: [`workspace/prereg/5.1-llm.md`](workspace/prereg/5.1-llm.md) · Summary file: [`workspace/results/5.1_crossover.json`](workspace/results/5.1_crossover.json)

This document is self-contained: it defines the question, the systems, the metrics and the rule, so it can be read without any other write-up. It is the second half of experiment 5.1; the encoder half is [5.1a](../5_1a/README.md).

## Abstract

The LLM is Qwen2.5-3B-Instruct in fp16 (Format A, **uncapped prompts**, 768 new tokens), run with 0, 1, 3 and 5 nested few-shot examples on the 100 documents of 1.4 and 1.1. RoBERTa-base comes from the 21 runs of 5.1a, re-scored on the same 100 documents with the same bootstrap indices.

- **LLM curve.** Typed F1 is 0.115, 0.186, 0.205, 0.216 at 0, 1, 3, 5 shots. Gains per step are +7.1, +1.9 and +1.1 points against step CIs of about ±3.2: only the first step is clearly real. More shots buy **recall** (0.11 to 0.46), not precision (flat at 0.12 to 0.14); spurious predictions rise from 425 to 1,447 on 542 gold mentions.
- **Crossover.** Averaged over the three seeds, RoBERTa beats the 5-shot LLM from **100 training documents** (+10.0 points, CI +6.1 to +13.7); at 50 documents it is 10.4 points below. **This is fragile:** only 1 of 3 seeds has a CI above zero at 100 documents (seeds 13 and 21: +1.5 and +3.2, CIs include 0; seed 42: +25.2). The seed mean is carried by one seed.
- **Verdict: not decided.** Condition 1 of the pre-registered rule (RoBERTa@100 above the 5-shot LLM, seed mean) holds. Condition 2 (LLM saturates by 10 shots) **could not be tested**, because the 10- and 20-shot levels did not run; the "saturation = 5" that the notebook prints is a fall-back value, not an observation (see 3.1). The notebook displays "SUPPORTED (INCOMPLETE)" while `5.1_crossover.json` stores `supported: false`; neither should be quoted as a result.
- **What is solid.** A real 5-shot prompt scores the same as 1.1's "5-shot" run that held about 2 examples (0.216 against 0.217) while agreeing on only 33.5% of mentions; the same prompt served differently (1.4 run) agrees on 82%. Shots change the predictions far more than serving does, and F1 hides it.

## Key findings

- **0-shot already scores 0.115.** One shot adds +7.1 points; the next two steps add +1.9 and +1.1 (the latter is inside the noise).
- **Recall, not precision.** Precision 0.116, 0.138, 0.141, 0.141; recall 0.114, 0.284, 0.373, 0.461. Spurious predictions per gold mention: 0.78, 1.64, 2.12, **2.67** (the 1.4 baseline reported about 2.6). Wrong-role errors stay small (22, 19, 40, 36).
- **Prediction churn between shot levels is large.** Mentions identical between neighbouring levels: 11.9% (0→1), 40.0% (1→3), 41.7% (3→5). Between 3 and 5 shots, 360 mentions are lost and 704 gained while F1 moves by 1.1 points.
- **Serving noise is modest in comparison.** The 1.4 run (same 5-shot prompt, bf16, batch 4, one GPU) differs from the new 5-shot run by -0.1 points (CI -1.1 to +1.0) and agrees on 82.0% of mentions.
- **The crossover is at 100 documents on average and between 50 and 100 for the best seed.** RoBERTa is 10.4 points below the 5-shot LLM at 50 documents and 10.0 points above at 100, 20.0 above at 250, and 46.4 above at the full 2,270.
- **Roles differ.** On legal advisor the 5-shot LLM (F1 67) matches or beats RoBERTa at every size, including full data (65). On the other five roles RoBERTa is clearly ahead from 500 documents (100-document sample; revenue and legal advisor have few mentions, so single role cells are noisy).
- **In annotation effort the two are far apart.** The five shots contain about 2,400 labelled words; RoBERTa at 100 documents uses roughly 90,000 (about 900 words per document; 37 times more). The shot axis and the training-size axis are not interchangeable (5.2 and threats).

## 1. Design

| Item | Value |
|---|---|
| LLM | `Qwen/Qwen2.5-3B-Instruct`, **fp16** (the best non-quantised model of 1.1; 1.1a showed that 4-bit changes most predictions), data-parallel on 2 × T4, batch size 1, greedy |
| Prompt | Format A (chosen in 1.4), chunking 500/100, **uncapped** (the 3,072-token cap of 1.1 dropped whole examples), `max_new_tokens` 768 |
| Shots | grid 0, 1, 3, 5, 10, 20, nested, chosen by greedy label coverage (same order as 1.4 and 1.1). **Run: 0, 1, 3, 5.** |
| Run ids | `llm_qwen2.5-3b_fmtA_shots<k>_nocap` |
| Documents | the 100-document sample of FOLD 5 (542 gold mentions, 245 chunks), identical to 1.4 and 1.1 |
| RoBERTa | the 21 runs of 5.1a (7 sizes × 3 seeds), re-scored on the same 100 documents; paired bootstrap, same indices (1,000 resamples, seed 13) |
| Audit | the notebook reads `shots_kept_hist` from each `meta.json`: effective shots are 0.00, 1.00, 3.00, 5.00, equal to nominal at every run level |

**Metrics.** Typed exact micro-F1 (primary), role macro-F1, precision and recall, five-way error breakdown; **crossover point** (first size whose seed-mean F1 beats the LLM, both by point estimate and with CI above zero; also per seed); **saturation point** (first shot count whose next step adds less than 1 F1 point); parse-failure rate and share of chunks at the output cap; **mention agreement** between neighbouring shot levels and with earlier runs of the same model.

**Support rule (pre-registered, unchanged by the 2026-12-01 revision).** Supported if (1) RoBERTa trained on 100 documents (seed-mean point estimate) beats the 5-shot LLM **and** (2) the LLM's saturation point is at most 10 shots. Reported next to the verdict but not part of it: seeds agreeing at 100 documents, late significant steps, effective shots, the serving-noise reference.

**Why the design differs from the first plan.** 1.1 and 1.1a showed that their "5-shot" runs held about 2 examples, that 4-bit models cannot be separated from size, and that F1 hides large prediction changes. The revision (logged in the pre-registration) therefore runs all levels uncapped, uses the fp16 3B, raises the output budget to 768 tokens, and adds the audits and the per-seed table.

## 2. Results

### 2.1 LLM against number of shots (100 documents)

| Shots | Effective | Typed F1 [95% CI] | Precision | Recall | Role macro-F1 | Parse failures | At output cap | Prompt tokens / chunk | Seconds / doc |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.115 [0.084, 0.149] | 0.116 | 0.114 | 0.115 | 2.9% | 2.4% | 768 | 4.4 |
| 1 | 1 | 0.186 [0.156, 0.220] | 0.138 | 0.284 | 0.159 | 0.8% | 0.4% | 1,622 | 4.8 |
| 3 | 3 | 0.205 [0.172, 0.236] | 0.141 | 0.373 | 0.221 | 1.6% | 0.8% | 3,310 | 10.0 |
| 5 | 5 | 0.216 [0.185, 0.248] | 0.141 | 0.461 | 0.262 | 5.3% | 2.9% | 5,006 | 20.8 |
| 10 | – | **did not run** | | | | | | about 9,180 (estimate) | |
| 20 | – | **not attempted** | | | | | | about 17,530 (estimate) | |

![LLM F1 against shots](workspace/figures/5.1b_llm_shots_curve.png)

Five-way error breakdown (mentions, 542 gold):

| Shots | Correct | Wrong role | Boundary | Missed | Spurious |
|---|---|---|---|---|---|
| 0 | 62 | 22 | 26 | 432 | 425 |
| 1 | 154 | 19 | 50 | 319 | 891 |
| 3 | 202 | 40 | 42 | 258 | 1,148 |
| 5 | 250 | 36 | 43 | 213 | 1,447 |

![Errors by shots](workspace/figures/5.1b_errors_by_shots.png)

More shots convert missed mentions into correct ones (432 to 213 missed) but add spurious ones faster (425 to 1,447): the precision problem of 1.1 is not a prompt-length effect that more examples remove. Parse failures and the output-cap share are highest at 5 shots (5.3% and 2.9%) and at 0 shots (2.9% and 2.4%); the 5-shot outputs are also longer (231 tokens per document against 130 at 3 shots).

### 2.2 What changes between shot levels, and the serving-noise reference

| Step | Mentions identical [95% CI] | Same | Relabelled | Lost | Gained | ΔF1 (points) |
|---|---|---|---|---|---|---|
| 0 → 1 | 11.9% [6.7, 17.6] | 166 | 92 | 277 | 856 | +7.1 |
| 1 → 3 | 40.0% [32.7, 48.4] | 701 | 94 | 319 | 637 | +1.9 |
| 3 → 5 | 41.7% [35.4, 48.1] | 890 | 182 | 360 | 704 | +1.1 |

| Earlier run | Typed F1 | ΔF1 vs new 5-shot [95% CI] | Mentions identical to new 5-shot |
|---|---|---|---|
| 1.4: same 5-shot prompt, bf16, batch 4, 1 GPU | 0.215 | -0.1 [-1.1, +1.0] | 82.0% |
| 1.1: fp16, 3,072-token cap, 256 new tokens (about 2 shots) | 0.217 | +0.1 [-2.8, +3.1] | 33.5% |

Serving alone (dtype, batch size, number of GPUs) changes 18% of the mentions of an identical prompt; going from about 2 to 5 shots changes two thirds of them, at the same F1. The 1.1 and 1.4 "5-shot" numbers are therefore not interchangeable with this notebook's, and a step of one or two points between shot levels is not interpretable (mean step CI ±3.2 points).

### 2.3 Crossover: RoBERTa against the 5-shot LLM

![Crossover](workspace/figures/5.1b_crossover.png)

Seed mean, same 100 documents, paired CI:

| Training documents | RoBERTa F1 | LLM 5-shot F1 | Δ (points) [95% CI] |
|---|---|---|---|
| 25 | 0.000 | 0.216 | -21.6 [-24.8, -18.5] |
| 50 | 0.112 | 0.216 | -10.4 [-13.8, -7.3] |
| **100** | **0.315** | 0.216 | **+10.0 [+6.1, +13.7]** |
| 250 | 0.415 | 0.216 | +20.0 [+15.1, +24.7] |
| 500 | 0.612 | 0.216 | +39.7 [+34.6, +44.0] |
| 1,000 | 0.670 | 0.216 | +45.5 [+40.6, +49.5] |
| 2,270 | 0.680 | 0.216 | +46.4 [+42.0, +50.4] |

First size with a positive seed-mean difference: **100**; first size where the CI excludes zero: **100**. The best-shot reference is the 5-shot level (the highest that ran), so the "best" crossover is the same.

**Per seed, at 100 documents:**

| Seed | RoBERTa@100 F1 | Δ vs 5-shot (points) [95% CI] | First size with Δ > 0 |
|---|---|---|---|
| 13 | 0.231 | +1.5 [-2.8, +5.4] | 100 |
| 21 | 0.248 | +3.2 [-0.9, +7.0] | 100 |
| 42 | 0.468 | **+25.2 [+20.4, +30.0]** | 50 |

All three seeds are above the LLM by point estimate, but two of them are inside the noise and the mean (+10.0) is dominated by seed 42. A reader should quote "between 50 and 100 documents, seed-dependent", not "100 documents". 5.1a already warned that RoBERTa@100 ranges from 0.24 to 0.48 over seeds; this is the same spread seen against the LLM. Because RoBERTa was not re-tuned at small sizes (5.1a), the crossover is conservative in favour of the LLM.

![Crossover forest](workspace/figures/5.1b_crossover_forest.png)

### 2.4 Annotation effort and roles

![Effort axis](workspace/figures/5.1b_effort_axis.png)

On a labelled-words axis the LLM sits at 0 to 2,400 words and RoBERTa's curve starts at about 22,000 (25 documents). The two curves do not overlap on this axis, so "RoBERTa needs 100 documents" and "the LLM needs 5 examples" describe very different amounts of labelling; the crossover says where the extra labels begin to pay off, not that 100 documents equal 5 shots.

![Per-role overlay](workspace/figures/5.1b_per_role_overlay.png)

Per-role typed F1 on the 100-document sample (RoBERTa at 100 / 500 / 2,270 documents; 5-shot LLM): buying 42 / 67 / 70; 21. Selling 0 / 47 / 71; 14. Acquired 19 / 57 / 63; 26. Legal advisor 18 / 62 / 65; **67**. Generic advisor 27 / 67 / 66; 14. Revenue 0 / 66 / 82; 16. At 100 documents RoBERTa has not learned selling company or revenue at all (F1 0), which is why its role macro-F1 lags its micro-F1 there (as in 5.1a); the LLM is competitive only on legal advisor. These are cell values from one sample of 100 documents; legal advisor and revenue have few mentions.

### 2.5 Verdict

Hypothesis 5.1 (RoBERTa@100 beats the 5-shot LLM, and LLM F1 flattens by 10 shots): **not decided.**

| Condition | Result | Evidence |
|---|---|---|
| (1) RoBERTa@100 above the 5-shot LLM, seed mean | **holds** | +10.0 [+6.1, +13.7] points; but 1 of 3 seeds has CI > 0 (fragile) |
| (2) LLM F1 flattens by 10 shots | **not testable** | 10 and 20 shots did not run; observed steps are +7.1, +1.9, +1.1 points and none is below 1 point |

Why (2) is not "5 shots": the notebook computes `sat = next((k for each step with gain < 1 point), KS[-1])`. No step on the run grid [0, 1, 3, 5] fell below one point, so the expression returned its default, the last level that ran (5). That default then also satisfied `sat <= 10`. With the 10- and 20-shot levels present, the 5→10 step could have been +0.5 (saturated, rule holds) or +3 (still rising, rule fails); the data do not say. The F1 curve is still rising at 5 shots by 1.1 points, which is inside the step noise (±3.2) and therefore not informative either way.

Reporting inconsistency to fix before quoting: the notebook prints "SUPPORTED (INCOMPLETE …)"; `5.1_crossover.json` has `"supported": false` (it ANDs the rule with "nothing is incomplete"). A third value, "undecided", is the accurate one.

## 3. Limitations and lessons

- **The 10-shot level failed and the cause is not recorded.** The run died with `RuntimeError: data-parallel worker 0 failed:`; the notebook keeps only the first line of the error, so the worker's traceback was lost. The notebook's own detector (`is_oom`, which searches the whole error text for "out of memory") did not classify it as out of memory, so the data do not support the planned explanation "CUDA OOM at long prompts". Timing says the failure came almost at once: the four completed levels account for 66.6 of the cell's 67.7 minutes, leaving about one minute for model loading and the failed attempt. No `shots10` run folder was saved. To diagnose: re-run only 10 shots on one chunk and print the full traceback.
- **No test of saturation.** The pre-registered rule's second half rests on levels that did not run. The step CIs (±3.2) are also wider than the 1-point threshold, so even a complete grid would test the ordering of point estimates (the lesson of 1.1 and 1.1a).
- **Saturation fall-back.** `sat` defaults to the last level that ran; it should be `None` (undecided) when no observed step is below the threshold and the grid is incomplete.
- **Seed dependence.** The crossover rests on three RoBERTa seeds, each a different subset and initialisation; one seed carries the mean. The full-fold extension suggested in the notebook was not run.
- **One model, one precision, one shot order.** Qwen2.5-3B fp16, greedy label coverage. A different shot draw can move F1 by several points at small k, and 1.1 gives no reliable evidence for larger models.
- **100 documents.** CIs of about ±3 points; per-role cells are noisier still.
- **Axes are not equivalent.** Do not say "100 documents ≈ 5 shots". RoBERTa also uses a 755-document validation set for checkpointing, which an LLM user does not need.
- **Pre-registration timing.** `prereg/5.1-llm.md` is dated 2026-12-01 and contains the revision made after 1.1 and 1.1a; the notebook states it was restored from the repository rather than rewritten at run time.

## 4. Files

| Path | Content |
|---|---|
| `workspace/results/5.1_crossover.json` | verdict flags, LLM F1 by shots, crossover, per-seed counts, serving-noise reference, `failed_shots` |
| `workspace/results/5.1b_llm_shots.csv` | table 2.1 (all columns) |
| `workspace/results/5.1b_step_agreement.csv` | table 2.2 (neighbouring levels) |
| `workspace/results/5.1b_crossover_by_seed.csv` | per-seed table in 2.3 |
| `workspace/results/5.1a_*`, `1.1_*` | restored inputs from 5.1a and 1.1 (copies) |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots{0,1,3,5}_nocap/` | the four LLM runs (`predictions.csv`, `raw_outputs.jsonl`, `meta.json`) |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5{,_t14}/`, `roberta_n*_s*/` | restored reference runs (1.1, 1.4) and the 21 RoBERTa runs (copies) |
| `workspace/figures/5.1b_*` | seven figures, PNG and SVG: `llm_shots_curve`, `errors_by_shots`, `crossover`, `crossover_forest`, `effort_axis`, `per_role_overlay`, `shot_coverage` |
| `workspace/prereg/5.1-llm.md` | the pre-registration with its revision note |
| `workspace/artifacts/`, `decisions/` | shot order, sample ids, the 1.4 output-format decision (copies) |

## 5. Reproduce and finish

Kaggle "GPU T4 × 2", Internet on, `HF_TOKEN` set. Push `utils/` and the workspaces of 1.1, 1.4 and 5.1a before cloning; the notebook restores them. The notebook skips shot levels whose runs are already in `workspace/runs/` and resumes partial runs from their cached raw outputs. Its restore cell copies **only the prereg file** from `notebooks/5_1b/workspace`, so to avoid re-running the 67 minutes of 0 to 5 shots, copy `notebooks/5_1b/workspace/runs/llm_qwen2.5-3b_fmtA_shots{0,1,3,5}_nocap` into the new session's `workspace/runs/` before running (or extend the restore cell). To finish the experiment:

1. Capture the full error of the 10-shot failure (print the whole `str(e)`, not its first line) and fix its cause.
2. Run `SHOTS = (10, 20)`. Planning figures only, not measured: prompts of about 9,180 and 17,530 tokens per chunk, and the time per document roughly doubled over the last two steps (4.8, 10.0, 20.8 s at 1, 3, 5 shots), so expect more than 20 s per document at 10 shots.
3. Change the saturation computation so it returns "undecided" when the grid is incomplete, and re-run the verdict cell.
4. If the seed spread at 100 documents still decides the answer, repeat the comparison on the full fold (754 documents) for RoBERTa and on a larger LLM sample.

`BUSTER_DRY_RUN=1` rehearses the notebook on synthetic data (mock LLM, simulated encoders); plumbing only.
