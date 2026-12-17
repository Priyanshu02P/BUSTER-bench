# 3.3 · Two-pass LLM: write the deal tuple first, then tag the mentions

**Status:** done (run 2026-12-16 on Kaggle 2 x T4; README written 2026-12-17 from the committed results files). **Verdicts:** H3.3a **SUPPORTED, marginal** (+2.8 [+0.0, +5.9]), H3.3b **SUPPORTED**, H3.3c descriptive. The kill-switch did not fire (oracle bound +6.7 [+2.3, +11.1]). Pre-registered: `workspace/prereg/3.3.md` was written by the notebook before any LLM call of this run, but not committed beforehand.

## Abstract

Format A (and Format B) score a document by labelling mentions chunk by chunk, so a chunk that never sees the deal announcement has to guess who the buyer is. 3.3 splits the work: **pass 1** reads each document once (first 150 words plus the 3 best deal sentences of the rest) and writes the deal as a small tuple of names (buyer, target, seller) copied from the text; **pass 2** labels the candidate mentions chunk by chunk with that tuple as a hint ("deal summary, may contain errors"). Pass-1 output is a set of strings per document, so it is **not subject to the 0.483 propagation cap** of Format A. Qwen2.5-3B-Instruct **fp16, data-parallel** (no downgrade happened), Format B, 3 shots in both passes, greedy, 100 FOLD 5 documents, frozen 2.1 detector (window 200, threshold 0.3, arm S3) for the realistic arms.

## Key findings

1. **A CPU check before any GPU run changed the motivation.** Scoring saved runs by deal tuple (exact match of normalised buyer/target/seller strings, micro-F1 over the three roles): Format A 5-shot **0.512**, Format B stage 1 (untuned) 0.406, **RoBERTa n=100 (seed mean) 0.370**. Format A minus RoBERTa = **+14.2 [+8.2, +20.5]** points. At deal level the LLM is *ahead* of a 100-document RoBERTa although it is 46 points behind at mention level, so much of the mention-level deficit is a propagation artefact (consistent with 4.2). The notebook printed "Format A is within 3 points of RoBERTa at tuple level"; that text is the label of a non-inferiority branch and understates the result (see defects).
2. **Pass 1 alone is the best tuple source we have.** Tuple F1 **0.591 [0.545, 0.638]** (precision 0.557, recall 0.630), 0 parse failures in 100 documents, 187,106 prompt tokens (about 1,870 per document). Against tuples derived from other systems: +7.9 [+2.3, +13.4] over Format A, +18.5 [+13.2, +24.1] over Format B stage 1, +22.1 [+17.1, +27.3] over RoBERTa n=100. **The RoBERTa comparator is the data-starved 100-document model, not the 2,270-document one (0.709 mention F1); the full-data RoBERTa has not been scored under this metric.** Do not write "an LLM tuple beats RoBERTa" without that qualifier.
3. **The mention-level gain is small and sits on the boundary.** Stage-1 spans: T0 (no hint) typed F1 0.222 [0.188, 0.258] vs T-pred (predicted tuple as hint) 0.250 [0.218, 0.286]: **+2.8 [+0.0, +5.9]**. The rule asked for at least +2 points and a CI lower bound above 0; the lower bound prints as +0.0 and the unrounded value was not saved, so SUPPORTED rests on a rounding-level margin. Absolute performance stays near 0.25: the realistic pipeline is limited by detector recall (0.618) and 869 spurious predictions, which a hint does not touch (spurious 877 -> 869).
4. **The hint helps wrong-role and missed counts a little.** T0 -> T-pred: wrong role 50 -> 42, missed 286 -> 267, spurious 877 -> 869; tuple F1 derived from the mentions 0.463 -> 0.534. Token cost: 10,190 -> 10,917 tokens per document in pass 2, plus about 1,870 for pass 1 (derived: about +25% in total).
5. **Oracle bound (kill-switch): +6.7 [+2.3, +11.1].** T-gold (gold spans + the GOLD tuple as hint) 0.742 vs T0-oracle 0.675. The hint nearly spells the answer, so this is an inflated upper bound; even there the gain is 6.7 points.
6. **Pass 2 is the next bottleneck (H3.3c, descriptive).** Of 474 gold BUYING/ACQUIRED/SELLING mentions: when the gold name was in the pass-1 tuple for its role (339 mentions), T-pred labelled 167 correctly (49%); when it was not (135 mentions), 27 (20%). Even a correct tuple leaves half the mentions wrong, but "wrong" here also includes spans the detector missed (recall 0.618), so span and role errors are not separated.

## Design

| Arm | Spans | Hint | Role |
|---|---|---|---|
| T0-oracle | gold | none | control for the kill-switch (re-run here fp16 data-parallel; same prompts as 3.1's `isolated`) |
| T-gold | gold | gold tuple | **kill-switch**: if T-gold - T0 < +0.02, stop and report NOT SUPPORTED (oracle bound) |
| T0-s1 | frozen 2.1 detector | none | control for H3.3a (new run) |
| T-pred | frozen 2.1 detector | pass-1 predicted tuple | **H3.3a** |

Deal tuple = sets of normalised BUYING, ACQUIRED, SELLING strings per document (normaliser inside the notebook: casefold, strip punctuation and legal suffixes), exact match, micro-F1 over the three roles. Pass-1 shots show the GOLD tuple of the shot documents while test-time hints are predicted tuples (a stated train/test mismatch that favours T-gold). Paired document bootstrap, 1,000 resamples, seed 13; evaluator 1.0.0.

## Results (typed exact micro-F1, 100 documents)

| Arm | typed F1 [95% CI] | wrong role | missed | spurious | tuple F1 | parse failures | tokens / doc |
|---|---|---|---|---|---|---|---|
| T0-oracle | 0.675 [0.618, 0.727] | 115 | 92 | 0 | 0.687 | 11.3% | 5,113 |
| T-gold | 0.742 [0.689, 0.791] | 70 | 111 | 0 | 0.771 | 12.8% | 5,508 |
| T0-s1 | 0.222 [0.188, 0.258] | 50 | 286 | 877 | 0.463 | 12.0% | 10,190 |
| T-pred | 0.250 [0.218, 0.286] | 42 | 267 | 869 | 0.534 | 8.3% | 10,917 |

Pass 1 (one call per document): tuple F1 0.591 [0.545, 0.638], P 0.557, R 0.630, parse failures 0/100.
Retro check (saved runs, tuple F1): Format A 0.512 (P 0.470, R 0.562), Format B stage 1 0.406 (P 0.299, R 0.630), RoBERTa n=100 0.370 (P 0.332, R 0.419).

H3.3c cross-tab (rows: gold name present in the pass-1 tuple for its role; columns: T-pred correct on exact span and role): tuple wrong 108 not correct / 27 correct; tuple right 172 not correct / 167 correct.

## Verdict

| Hypothesis | Rule | Result |
|---|---|---|
| Kill-switch | T-gold - T0 >= +0.02 | passed (+6.7 [+2.3, +11.1]) |
| H3.3a | T-pred - T0 >= +2 points, CI lower bound > 0 (stage-1 spans) | **SUPPORTED, marginal** (+2.8 [+0.0, +5.9]) |
| H3.3b | pass-1 tuple F1 non-inferior to tuples from Format A, Format B, RoBERTa (epsilon = max(3 points, CI half-width), 5.1 to 5.5) | **SUPPORTED** (+7.9, +18.5, +22.1; all CIs above 0) |
| H3.3c | descriptive | 49% correct with the right tuple name, 20% without |

## What this does and does not show

- **Do not quote H3.3a as a win.** A +2.8-point gain with a lower bound at zero, on one deterministic 3B run, absolute F1 0.25. Say "no clear mention-level gain; a small suggestive one".
- **Two deal-tuple metrics now exist.** This notebook's tuple F1 (own normaliser, micro-F1 of three string sets) is not `utils/deal_metric.py`'s D1/D2/D3 (4.2: alias merging, stop-listed generic references). Numbers are not interchangeable (Format A: 0.512 here); reconcile before quoting both in one table.
- **The tuple comparison uses RoBERTa at n=100.** The 2,270-document RoBERTa (runs exist in `notebooks/1_1a` and `notebooks/1_2` workspaces) was not scored at tuple level. It is the missing baseline for any "LLM at deal level" claim.
- **Serving differs from 3.1.** 3.3 ran fp16 data-parallel; 3.1's runs are NF4 model-parallel. 3.3 re-ran its own `isolated` control (`..._ctx-isolated-oracle`) under fp16 instead of reusing 3.1's NF4 run, which is the right control but means 3.3's absolute numbers are not comparable with 3.1's (+6.5 points on identical prompts).
- **The pass-1 comparators differ in how much text they read** (pass 1 reads about 150 words plus 3 sentences; Format A reads every chunk). Pass 1 is cheaper per document and still wins on tuples, which is the point, but it also means its tuple can only name entities that appear in that excerpt.
- Detector recall 0.618 caps every stage-1 arm; 2.1 showed this and 3.3 does not change it.
- Pass-2 shots carry GOLD tuples, test queries carry predicted ones.

## Files

- Notebook: `3-3-two-pass-llm.ipynb` (executed; clones `buster_lib` at commit `f3c86de`).
- `workspace/prereg/3.3.md`, `workspace/decisions/2.1_frozen.json`.
- `workspace/results/`: `3.3_summary.json` (verdicts, bound, run ids, frozen 2.1 settings; **no unrounded CIs**), `3.3_arms.csv`, `3.1_summary.json` (restored copy).
- `workspace/artifacts/`: `pass1_qwen2.5-3b-k3-lead150-r3.jsonl` (pass-1 outputs, the source of the tuples), `dev_ids.txt`, `sample_ids.txt`, detector caches.
- `workspace/runs/`: new runs `..._ctx-isolated-oracle`, `..._tuple-gold-oracle`, `..._t0-t30w200`, `..._tuple-pred-t30w200` (fp16, `data_parallel:2x`), plus restored `fmtA_shots5_nocap`, `fmtB_shots5_t14stage1`, `fmtB_shots5_t14oracle`, `roberta_n100_s{13,21,42}` and 3.1's NF4 isolated run.
- `workspace/figures/3.3_arms_forest.{png,svg}`.

## Reproduce

Kaggle GPU T4 x 2, Internet on, `HF_TOKEN`. Commit `notebooks/3_1/workspace` and `notebooks/2_1/workspace` first (the notebook restores the frozen detector and 3.1's summary). The kill-switch runs before pass 1; a failed bound stops the notebook with a valid NOT SUPPORTED result. Measured: the four pass-2 arms took 6,093 s of wall clock in total on 2 GPUs (T0-oracle 749 s, T-gold 738 s, T0-s1 2,245 s, T-pred 2,361 s; derived from `meta.json`), about 1.7 h; the pass-1 time was not recorded.
