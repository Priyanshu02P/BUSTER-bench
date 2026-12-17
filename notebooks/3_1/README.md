# 3.1 · Retrieved deal-relevant context: does text from outside the chunk fix the role?

**Status:** done, **exploratory** (run 2026-12-15 on Kaggle 2 x T4; README written 2026-12-17 from the committed results files). **Not pre-registered**: the notebook ran with `ALLOW_UNREGISTERED = True` and wrote `workspace/prereg/3.1.md` at run time, so the commit-before-run rule was not met. **Verdicts:** H3.1a **NOT SUPPORTED**, H3.1b **NOT SUPPORTED**, H3.1c **UNDECIDED**; realistic arm: retrieved context is **worse** than none (-2.2 [-4.1, -0.4]).

## Abstract

Format B (candidate spans in, role or `NONE` out) works chunk by chunk, so the model often cannot see which company is the buyer and which the target. 3.1 asks whether adding text from outside the 500-word chunk fixes that, and whether any gain is due to the **content** of the added text or only to its **length**. Five conditions share identical chunks, the same three demonstrations and the same candidates; only the query gets different context: `isolated` (none), `lead` (first 150 words of the document), `retrieved` (top 3 outside sentences, about 150 words, by a hand-written deal-trigger regex score), `random` (same word count as `retrieved`, random outside sentences, seed 13), `full` (whole document, truncated at 3,000 words around the chunk). Primary arm: **oracle spans** (gold spans given, so span errors cannot hide the effect). Second arm: **realistic** (frozen 2.1 detector, window 200, threshold 0.3, arm S3), conditions `isolated` and `retrieved` only. Qwen2.5-3B-Instruct, **bitsandbytes NF4 4-bit weights with fp16 compute, model-parallel on 2 x T4**, 3 shots, greedy, 100 FOLD 5 documents.

## Key findings

1. **Context did not help; it hurt slightly.** Oracle arm, typed F1 (95% CI): isolated 0.610 [0.553, 0.658], lead 0.613, retrieved 0.577 [0.526, 0.625], random 0.598, full 0.581. `retrieved - isolated` = -3.3 [-7.7, +1.1] (H3.1a NOT SUPPORTED: needed at least +2 points and a CI lower bound above 0).
2. **Realistic arm: significantly worse with retrieved context.** Typed F1 0.198 [0.166, 0.231] (isolated) vs 0.176 [0.148, 0.207] (retrieved): **-2.2 [-4.1, -0.4]**. This is the arm that bears on the real pipeline.
3. **Not a content effect.** `retrieved - random` = -2.1 [-5.1, +1.1] (H3.1b NOT SUPPORTED, and the rule only applies if H3.1a holds). Retrieved and random contexts were word-count matched exactly (55 prompts, 0 mismatches; the full-prompt token count differs by 12.9 tokens on average, max 41).
4. **Context moves errors from "missed" to "wrong role".** Wrong-role errors vs isolated (paired, 95% CI): lead -3 [-11, +3], retrieved **+34 [+14, +54]**, random +28 [+8, +47], full +25 [+2, +49] (isolated has 117). Missed mentions fall (isolated 136, retrieved 110, random 104). Reading (derived, untested): extra text gives the 3B model more candidate buyers and targets to attach to the wrong mention, and it commits instead of abstaining.
5. **`lead` is inert.** +0.3 [-0.8, +1.6]. Only 26% of prompts get any lead text (first chunks already contain it). G1 facts: 61% of chunks are not the first chunk, but only 12% of gold mentions lie after the first chunk, and the first 150 words already cover 81% of gold BUYING/ACQUIRED mentions, so the headroom for context is small by construction.
6. **`retrieved` vs `full` is undecided** (-0.4 [-5.7, +4.8], epsilon 5.2 points). The rule's "at most 50% of the tokens" is **unreachable by design**: the three shots plus the chunk already use about 3.8k of the `full` condition's 5.1k tokens (isolated alone is 0.75 of full; retrieved is 0.80).
7. **Serving choice moves F1 more than any context did** (see F25 in `instructions/03_findings_and_trust.md`). The same isolated oracle run served fp16 data-parallel (re-run in 3.3, identical prompts, 5,113 tokens per document) scores 0.675, against 0.610 here under NF4 model-parallel: +6.5 points, and parse failures 11.3% vs 22.6% of chunks. Every effect in the table above is smaller than that gap, so the context result is conditional on this serving set-up.

## Design

| Item | Value |
|---|---|
| Model / serving | Qwen2.5-3B-Instruct, `bnb-nf4-4bit / fp16-compute`, `PLACEMENT = "model"`, `max_new_tokens 768`, greedy; one fixed configuration for every arm (a hardware accommodation, not a factor) |
| Shots | 3 in every arm, the same isolated demonstrations; only the query is given context |
| Report set | 100 FOLD 5 documents (`sample_ids.txt`), 133 chunks (oracle), 242 chunks (realistic) |
| Primary rule | H3.1a point >= +0.02 and CI lower bound > 0; H3.1b retrieved - random CI lower bound > 0; H3.1c retrieved - full CI lower bound > -epsilon, epsilon = max(0.03, observed CI half-width) = 5.2 points, token ratio <= 0.5 |
| Gates | G0 long-prompt probe (committed `artifacts/g0_probe.json`): 512 to 8,000-token prompts served; **10,000 tokens failed** with OOM on every strategy (peak 14.28 GiB); G1: the largest successful probe (7,880 tokens) covers the `full` condition's p99 (6,099 tokens) |
| Compute | oracle arms about 1,430 s each (14 s per document), `full` 1,836 s; realistic arms about 4,600 s each (46 to 48 s per document); about 4.7 GPU-hours on 2 x T4 in total (derived from `meta.json`) |

## Results (typed exact micro-F1, 100 documents)

Oracle-span arm (gold spans are given: absolute levels are not performance):

| Condition | F1 [95% CI] | wrong role | missed | parse failures (share of chunks) | tokens / doc | s / doc |
|---|---|---|---|---|---|---|
| isolated | 0.610 [0.553, 0.658] | 117 | 136 | 22.6% | 5,113 | 14.2 |
| lead | 0.613 [0.559, 0.661] | 114 | 138 | 24.8% | 5,205 | 14.3 |
| retrieved | 0.577 [0.526, 0.625] | 151 | 110 | 19.5% | 5,329 | 14.6 |
| random | 0.598 [0.550, 0.643] | 145 | 104 | 19.5% | 5,329 | 14.6 |
| full | 0.581 [0.520, 0.628] | 142 | 120 | 18.0% | 6,702 | 18.4 |

Realistic arm (frozen 2.1 detector, 23.2 candidates per document, exact-span recall 0.618):

| Condition | F1 [95% CI] | wrong role | missed | spurious | parse failures | tokens / doc | s / doc |
|---|---|---|---|---|---|---|---|
| isolated | 0.198 [0.166, 0.231] | 88 | 258 | 921 | 11.2% | 10,190 | 45.8 |
| retrieved | 0.176 [0.148, 0.207] | 84 | 263 | 1,156 | 11.2% | 10,617 | 47.5 |

Descriptive stratum (typed accuracy, first chunk / later chunks): isolated 0.520 / 0.722, lead 0.522 / 0.722, retrieved 0.508 / 0.667, random 0.534 / 0.639, full 0.500 / 0.750. Retrieved context lowers the **later**-chunk score, the place it was designed to help.

## Verdict

| Hypothesis | Rule | Result |
|---|---|---|
| H3.1a (primary, oracle arm) | retrieved - isolated >= +2 points, CI lower bound > 0 | **NOT SUPPORTED** (-3.3 [-7.7, +1.1]) |
| H3.1a (realistic arm) | same | **NOT SUPPORTED** (-2.2 [-4.1, -0.4]; the interval is entirely below zero) |
| H3.1b | retrieved - random, CI lower bound > 0 | **NOT SUPPORTED** (-2.1 [-5.1, +1.1]) |
| H3.1c | retrieved - full > -epsilon at <= 50% tokens | **UNDECIDED** (-0.4 [-5.7, +4.8], epsilon 5.2; token ratio 0.80) |

## What this does and does not show

- **Exploratory, not pre-registered.** `ALLOW_UNREGISTERED = True`; the prereg file was written by the notebook during the run. The rules were fixed in the notebook source beforehand (spec card `instructions/11_spec_3.1_3.3_reconstructed.md`), but no commit precedes the run.
- **One quantised 3B model.** Under fp16 the baseline is 6.5 points higher with half the parse failures (3.3's re-run of `isolated`). Whether context helps a fp16 model, or a larger one, is untested. A paired fp16-vs-NF4 comparison of the two saved runs is a CPU task (`instructions/10_todo.md`).
- **The retrieval lexicon is hand-written and untuned** (regex deal-trigger score); a better retriever may behave differently. The random control being as good as it is suggests content was not the limiting factor.
- **Parse failures are large in the oracle arm** (18 to 25% of chunks) and count as missed mentions, so "missed" mixes model omissions and output-format failures.
- **The summary field `ctx_winner: "lead+retrieved"` is not a result.** It is the fixed pass-1 input design of 3.3 (first 150 words plus 3 best deal sentences), written into the summary; no condition won.
- The pre-registration's "headroom about 19 points" referred to a 5-shot fp16 reference (2.1's S4 0.81); this run's 3-shot NF4 baseline is 0.61.
- One deterministic run per arm; CI about +-3 to +-5 points on 100 documents. Effects below about 4 points are not detectable.

## Files

- Notebook: `3-1-retrieved-deal-relevant-context.ipynb` (executed; clones `buster_lib` at commit `1135015`).
- `workspace/prereg/3.1.md` (written at run time), `workspace/decisions/2.1_frozen.json` (restored frozen detector).
- `workspace/results/`: `3.1_summary.json` (verdicts, run ids, placement), `3.1_oracle_conditions.csv`, `3.1_realistic_conditions.csv`, `3.1_g1_facts.json` (token lengths per condition, first-chunk share).
- `workspace/runs/`: 7 NF4 model-parallel LLM runs (`..._ctx-<condition>-oracle-nf4-mp`, `..._ctx-<isolated|retrieved>-real-t30w200-nf4-mp`).
- `workspace/artifacts/`: `g0_probe.json`, `serving_logs/` (including the 10k-token OOM tracebacks), `dev_ids.txt`, `sample_ids.txt`, detector caches, `shots_greedy_label_coverage.json`.
- `workspace/figures/3.1_conditions_forest.{png,svg}`.

## Reproduce

Kaggle GPU T4 x 2, Internet on, `HF_TOKEN`. Push `workspace/` and `notebooks/2_1/workspace` first (the notebook restores the frozen detector and dev ids). Restart the kernel before running from the top (`expandable_segments` is set before CUDA starts). Set `ALLOW_UNREGISTERED = False` and commit the prereg it writes before the run, to make a confirmatory version. 3.3 needs this folder's `3.1_summary.json`.
