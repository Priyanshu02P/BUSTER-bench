# 1.1a · Does changing the weight precision change the outcome accordingly? A precision ladder on RoBERTa and Qwen2.5-3B

Status: **run** (Kaggle, 2 × Tesla T4). **Partial:** the RoBERTa int8 arm failed.
Notebook: [`1-1a-precision-ladder.ipynb`](1-1a-precision-ladder.ipynb) · Pre-registration: [`workspace/prereg/1.1a.md`](workspace/prereg/1.1a.md) · Summary file: [`workspace/results/1.1a_summary.json`](workspace/results/1.1a_summary.json)

This document is self-contained: it defines the question, the arms, the metrics and the rule, so it can be read without any other write-up. Background: in 1.1 the 3B ran in fp16 and the 7B and 14B in 4-bit NF4, so model size and weight precision changed together.

## Abstract

The model is held fixed and only the weight precision changes: fp32 or fp16 (reference), int8, NF4 and FP4. Two models are tested: a fine-tuned RoBERTa-base (full test fold, 754 documents) and few-shot Qwen2.5-3B-Instruct (the 100 documents of 1.1). Result: **F1 barely moves, but the individual predictions do.** For the 3B, typed-mention agreement with fp16 falls to 44% (int8), 29% (NF4) and 25% (FP4), while typed F1 changes by -2.4, -0.5 and -5.8 points; only FP4 is significant. For RoBERTa, NF4 leaves 99.8% of the word-level tags unchanged but 25% of the exact mentions differ; its F1 falls by 0.7 points (not significant) and by 2.0 points for FP4. Quantisation also makes the 3B more verbose and less well-formed (parse failures 1.6% to 15.9% for NF4). The pre-registered hypothesis is **not supported as a whole** because the 3B violates the "no gain" condition (the notebook prints NOT SUPPORTED); because the RoBERTa int8 arm crashed, the rule could not be applied to RoBERTa, so strictly the label is "not supported or mixed".

## Key findings

- **Predictions move far more than F1.** 3B, mention agreement with fp16: int8 44%, NF4 29%, FP4 25%. Yet fp16 to NF4 changes typed F1 by -0.5 points (95% CI -3.5 to +2.9).
- **Fewer bits means more drift, in order** (3B: 0%, 56%, 71%, 75%; RoBERTa: 0.04% noise, 25% NF4, 37% FP4), and the 4-bit drift is far above the noise floor.
- **F1 does not follow the bits.** 3B: 0.217 (fp16), 0.194 (int8), 0.212 (NF4), 0.160 (FP4). NF4 is above int8, which is what breaks the pre-registered "no gain" condition. Only FP4 is clearly worse than fp16 for both models.
- **Quantisation changes behaviour, not only accuracy.** The 3B writes longer answers (107 to 226 tokens per document), parse failures rise from 1.6% to 7.3 to 15.9%, and 10.6% of the NF4 chunks hit the 256-token output cap (1.6% for fp16).
- **For 1.1:** the fp16 to NF4 shift of the 3B (-0.5 points) is of the same size as the 3B to 7B (+0.04) and 7B to 14B (+2.8) steps, so the size effect in 1.1 cannot be separated from precision.
- **fp32 against fp16 is free** for RoBERTa (0.26% of mentions move, F1 +0.01 points).

## 1. Design

| | RoBERTa-base (fine-tuned) | Qwen2.5-3B-Instruct (5-shot nominal, Format A) |
|---|---|---|
| Arms | fp32, **fp16 (reference)**, ~~int8~~, NF4, FP4, noise arm = fp16 at another batch size | **fp16 = the 1.1 run (reference)**, int8, NF4, FP4, noise arm = fp16 re-run |
| Documents | full FOLD 5 (754) and the 100-document sample | the 100-document sample |
| How | trained once (5.1a recipe, seed 13), checkpoint saved, quantised after training | same prompts, caps (3,072 in / 256 out) and data-parallel setup as 1.1 |

"bf4" was read as 4-bit bitsandbytes (NF4/FP4). The T4 has no bf16, so every arm computes in fp16. bitsandbytes keeps the output head, embeddings and LayerNorms in 16 bit: all 73 Linear layers of RoBERTa and 252 of 253 of the 3B were quantised. Only seed 13 was trained for RoBERTa (the notebook supports three); its retrained fp32 F1 (0.700) is 0.2 points from the 5.1a seed-13 run (0.698). The int8 arm of RoBERTa failed with `RuntimeError: cublasLt ran into an error!`; the cause was not investigated.

**Measures per arm.** Typed exact micro-F1 and paired bootstrap ΔF1 against fp16 (1,000 document resamples, same indices for all arms). **Mention agreement** with fp16: share of typed exact (span, label) items that are identical, drift = 1 - agreement; the three kinds of disagreement are *relabelled* (same span, other label), *lost* and *gained*. Drift minus the noise arm, with a paired bootstrap CI. RoBERTa: word-level tag agreement and mean KL. LLM: share of chunks with identical raw output. Parse failures and weight memory.

**Support rule (pre-registered).** Per model: (a) drift ordered noise ≤ int8 ≤ NF4; (b) NF4 drift minus noise has a paired CI above 0; (c) typed F1 of int8 and NF4 is not above fp16, and NF4 not above int8, by more than TOL = 0.005. Supported if it holds for both models; "mixed" if for one only.

## 2. Results

### 2.1 Qwen2.5-3B, 100 documents

| Arm | Bits | Typed F1 | ΔF1 vs fp16 [95% CI] | Mention agreement | Lost / gained / relabelled | Chunks identical | Parse failures | Tokens out per doc | Weights (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| fp16 (1.1 run) | 16 | 0.217 | – | 100% | – | – | 1.6% | 107.5 | 5.75 |
| fp16 re-run (noise) | 16 | 0.217 | 0.0 | 100% | 0 / 0 / 0 | 100% | 1.6% | 107.5 | 5.75 |
| int8 | 8 | 0.194 | -2.4 [-5.4, +0.7] | 43.8% | 437 / 325 / 79 | 62.0% | 7.3% | 133.6 | 3.16 |
| NF4 | 4 | 0.212 | -0.5 [-3.5, +2.9] | 29.2% | 397 / 758 / 211 | 38.4% | 15.9% | 225.7 | 1.87 |
| FP4 | 4 | 0.160 | **-5.8 [-9.0, -2.7]** | 25.5% | 445 / 1,088 / 151 | 15.5% | 11.4% | 213.0 | 1.87 |

Drift minus noise: int8 0.56 [0.47, 0.65], NF4 0.71 [0.64, 0.77], FP4 0.75 [0.68, 0.80]. The noise arm is an identical re-run and reproduced fp16 exactly, so on the 3B greedy decoding is deterministic *within one set-up* and the noise floor is 0 by construction (see limitations).

![Precision ladder](workspace/figures/1.1a_precision_ladder.png)

Quantised models add predictions: NF4 and FP4 gain 758 and 1,088 mentions the fp16 run did not make and lose 397 and 445 that it did.

### 2.2 RoBERTa-base, full test fold (754 documents, one checkpoint)

| Arm | Bits | Typed F1 | ΔF1 vs fp16 [95% CI] | Mention agreement | Lost / gained / relabelled | Word tag agreement | Mean KL (nats) | Weights (GiB) |
|---|---|---|---|---|---|---|---|---|
| fp32 | 32 | 0.6996 | +0.01 [-0.05, +0.09] | 99.74% | 6 / 7 / 0 | 99.999% | 4e-8 | 0.462 |
| fp16 | 16 | 0.6994 | – | 100% | – | 100% | – | 0.231 |
| fp16, other batch size (noise) | 16 | 0.6994 | 0.0 | 99.96% | 1 / 1 / 0 | 99.9997% | 1e-8 | 0.231 |
| int8 | 8 | – | **failed** (`cublasLt ran into an error!`) | – | – | – | – | – |
| NF4 | 4 | 0.6923 | -0.71 [-1.43, +0.04] | 75.2% | 747 / 592 / 28 | 99.79% | 1.8e-3 | 0.112 |
| FP4 | 4 | 0.6796 | **-1.98 [-2.96, -0.86]** | 62.9% | 1,458 / 549 / 27 | 99.58% | 4.8e-3 | 0.112 |

Drift minus noise: NF4 0.247 [0.230, 0.266], FP4 0.371 [0.352, 0.391]. On the 100-document sample NF4 is 1.3 points *above* fp16 (CI -1.0 to +3.5): on small samples a quantised model can look better by chance.

The word-level view explains the large mention drift: 99.8% of the words keep their arg-max tag, but the exact-span metric counts a mention as different if one boundary word flips. **Exact-match drift therefore overstates how much the model changed**; the word-level agreement and KL are the better measure of the distribution itself.

### 2.3 Verdict

Hypothesis 1.1a: **not supported as a whole** under the written rule (the notebook prints NOT SUPPORTED; see the note below the table for what the missing RoBERTa int8 arm leaves open).

| Condition | Qwen2.5-3B | RoBERTa |
|---|---|---|
| (a) drift ordered noise ≤ int8 ≤ NF4 | holds (0 ≤ 0.56 ≤ 0.71) | **not evaluable** (no int8 arm); noise ≤ NF4 ≤ FP4 holds (0.04% ≤ 25% ≤ 37%) |
| (b) NF4 drift above the noise floor | holds | holds (CI 0.23 to 0.27) |
| (c) F1 does not gain by more than 0.005 | **fails**: NF4 is 1.85 points above int8 | NF4 and FP4 are below fp16; int8 missing |

The 3B fails (c), so the hypothesis cannot be "supported". Whether the label is "not supported" (RoBERTa fails too) or "mixed" (RoBERTa holds) depends on the missing int8 arm: RoBERTa's NF4 and FP4 arms look compatible with all three conditions, so "mixed" is quite possible. The notebook printed "RoBERTa: does not hold" and NOT SUPPORTED; for RoBERTa that reflects the missing arm, not a failed condition. Descriptive results outside the rule: FP4 drifts more than NF4 (3B 74.5% against 70.8%; RoBERTa 37.1% against 24.8%) and costs more F1; the NF4 F1 change includes 0 for both models.

### 2.4 What it means for 1.1

- 3B, fp16 to NF4: -0.5 points (CI -3.5 to +2.9). 1.1 size steps: 3B (fp16) to 7B (NF4) +0.04 points; 7B to 14B (both NF4) +2.8 points, the only pure size step.
- Back-of-envelope: if the 7B lost what the 3B loses, the 7B in fp16 would score about 22.2 instead of 21.7 (pure-size gain about +0.5 points). This assumes a 7B tolerates 4-bit like a 3B; larger models usually do better, so it is an upper bound on the confound. A real 7B fp16 control would be the proper test.
- Conclusion for 1.1: the statement "size does not close the gap" stands (the gap is 43 points), but the *size trend* within the LLMs is not interpretable.

## 3. Limitations and lessons

- **The "no gain" tolerance has no power at 100 documents.** TOL = 0.005 comes from RoBERTa's seed s.d. on the full fold, while the 3B's F1 CI is about ±3 points. Condition (c) is therefore a test of the ordering of point estimates, and it failed on a 1.85-point inversion inside the noise. A tolerance should be set from the CI width of the data it is applied to.
- **The LLM noise arm cannot be non-zero.** A re-run with the same batch composition reproduces the output exactly, so condition (b) was easy for the 3B. A realistic noise floor changes the set-up: the 1.4 run (5 shots, bf16, batch 4) and the 1.1 run (about 2 shots, fp16) agree on only 34% of mentions, yet their F1 is 0.215 and 0.217. Prediction drift of 50 to 75% is therefore not unique to quantisation; 5.1b measures the serving noise explicitly.
- **Quantisation and the 256-token output cap interact.** Quantised outputs are longer; truncation at the cap becomes a parse failure and a miss. The F1 loss of the quantised arms mixes accuracy and format compliance.
- **RoBERTa: one seed, one checkpoint, int8 missing.** The result for RoBERTa rests on a single training run. The mention-drift numbers depend on exact-span matching (see 2.2).
- **bitsandbytes only.** Other schemes (GPTQ, AWQ, GGUF) and a real 7B fp16 control were not tested.
- **The 3B reference is the capped 1.1 run** (about 2 examples in the prompt), not a 5-shot run.

## 4. Files

| Path | Content |
|---|---|
| `workspace/results/1.1a_summary.json` | verdict, conditions, arms, failures, headline drift and ΔF1 |
| `workspace/results/1.1a_qwen3b_precision_arms.csv` | table 2.1 (all columns) |
| `workspace/results/1.1a_roberta_precision_arms_fullfold.csv`, `..._sample.csv` | table 2.2 and the 100-document version |
| `workspace/results/1.1a_roberta_s13_training.json` | training history of the re-trained RoBERTa (best epoch 2, about 30 min) |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5_p-{fp16-rerun,int8,nf4,fp4}/` | the 3B arms (`predictions.csv`, `raw_outputs.jsonl`, `meta.json`) |
| `workspace/runs/roberta_n2270_s13_p-{fp32,fp16,fp16-bs3,nf4,fp4}/` | the RoBERTa arms |
| `workspace/figures/1.1a_precision_ladder.*`, `1.1a_roberta_word_drift.*` | figures |
| `workspace/prereg/1.1a.md` | the pre-registration, committed before the run |
| `utils/drift.py`, `utils/test_drift.py` | agreement, drift and chunk metrics and their tests |

Code changes made for 1.1a, backward compatible with 1.1: `config.py` (`ModelSpec.precision`, `PRECISION_BITS`), `llm.py` (`bnb_config`, `count_quantised_linear`, precision path in `HFBackend`), `encoder.py` (checkpoint saving, `predict_with_precision`). A `ModelSpec` without `precision` takes exactly the 1.1 code path. The 1.1 NF4 runs did not set `torch_dtype`; 1.1a sets fp16 in every arm, so its NF4 is not byte-identical to 1.1's.

## 5. Reproduce

Kaggle "GPU T4 × 2", Internet on. Push the 1.1 workspace (`notebooks/1_1/workspace`) and this folder before cloning. Planning figures from the run: RoBERTa training about 30 minutes per seed; 3B arms about 10 minutes (fp16 re-run), 20 minutes (NF4, FP4), 30 to 60 minutes (int8). `ROB_SEEDS = (13, 21, 42)` repeats the RoBERTa side on three checkpoints. To complete the RoBERTa side, rerun only the int8 arm (try a different bitsandbytes version or CPU-side `llm_int8` settings; the 3B's int8 arm ran fine on the same machine). With `BUSTER_DRY_RUN=1` quantisation is *simulated*; plumbing only.
