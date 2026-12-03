# 4.1 · Does the scoring protocol change which system ranks higher?

Status: **run** (CPU only, re-scoring of committed runs, 99 s). Complete.
Notebook: [`4-1-rank-stability-across-scoring-protocol.ipynb`](4-1-rank-stability-across-scoring-protocol.ipynb) · Pre-registration: [`workspace/prereg/4.1-4.2.md`](workspace/prereg/4.1-4.2.md) (committed in `eeed479` before the run) · Panels: [`workspace/prereg/4.1-4.2_panels.json`](workspace/prereg/4.1-4.2_panels.json) · Summary file: [`workspace/results/4.1_summary.json`](workspace/results/4.1_summary.json) · Design: `instructions/09_spec_4.1_4.2_rank_stability_deal_metric.md`

This document is self-contained: it defines the question, the systems, the metrics and the rule, so it can be read without any other write-up. Background: the evaluator scores three typed protocols. `exact` needs span and role to match exactly; `relaxed` accepts an overlap of IoU ≥ 0.5; `unique` compares, per document and role, the **set** of normalised strings, so offsets and repeats are ignored. Format A LLMs copy each label to every occurrence of a string, which `exact` punishes when an occurrence is not annotated and `unique` does not see at all.

## Abstract

Eleven existing systems of similar quality (typed exact F1 0.11 to 0.42 on the 100-document sample: eight Qwen runs and RoBERTa trained on 50, 100 and 250 documents) are scored under all three protocols. For every pair of systems and pair of protocols a paired bootstrap tests whether the order of the two systems changes between the protocols by more than resampling noise. Result: **20 of 165 contrasts are significant reversals after FDR control**, 19 of them involve `unique`, and 18 are an LLM against RoBERTa (16 Format A, 2 Format B). Under `unique` the LLMs move up: Qwen 14B NF4 is 7 points below RoBERTa-n100 under exact and 20 points above it under unique. Two negative controls (one system served in different ways) show no reversal. Within RoBERTa the protocols agree. The pre-registered hypothesis H4.1a is **supported**.

## Key findings

- **Protocol choice decides LLM-vs-encoder orders.** 20 tier-(ii) reversals (BH q = 0.05) in Panel S; 6 of them also have both per-protocol differences significant (tier iii).
- **`unique` is the protocol that moves.** Kendall tau-b between rankings: exact vs relaxed 0.93 [0.82, 1.00], exact vs unique **0.64 [0.45, 0.75]**, relaxed vs unique 0.64 [0.38, 0.71].
- **The cause is Format A's propagation.** LLMs make 0.8 to 3.1 spurious predictions per gold mention against 0.38 for RoBERTa, many of them repeats of one string that `unique` collapses to one.
- **Within one family the protocols agree.** RoBERTa at 250 to 2,270 documents × 3 seeds on the full fold: tau-b 0.91 to 0.97; 2 of 198 contrasts reverse, both under 1 point between near-tied models (n1000 vs n2270).
- **Not a normalisation artefact.** 17 of the 19 `unique` reversals survive a stricter normalisation (legal suffixes and leading "the" stripped).
- **Untyped protocols** (separate sensitivity family) show the same: 24 reversals.

## 1. Design

### 1.1 Panels

| Panel | Documents | Systems | Role |
|---|---|---|---|
| **S** (primary) | 100-doc sample | 11: Qwen2.5-3B fp16 at 0/1/3/5 shots (5.1b), 3B/7B/14B capped (1.1; 7B and 14B NF4), 3B Format B with GLiNER spans (1.4), RoBERTa n50 / n100 / n250 (5.1a, 3 seeds averaged inside each bootstrap replicate) | H4.1a, H4.1b, H4.1c |
| F | 100-doc sample | S + RoBERTa n500 / n1000 / n2270 (14) | shows what mixed quality does to tau |
| R | full FOLD 5 (754) | RoBERTa n250 / n500 / n1000 / n2270 × seeds 13/21/42 (12) | within-family control |
| N_llm | 100-doc sample | one 3B 5-shot configuration served three ways (5.1b, 1.3 HF batched, 1.4 bf16) | negative control |
| N_enc | full FOLD 5 | one RoBERTa checkpoint at fp32, fp16, fp16 batch 3 (1.1a) | negative control |

Panel S's inclusion rule: typed exact F1 between 0.10 and 0.50 on the sample, one run per configuration. It therefore holds **no full-data RoBERTa**.

### 1.2 Statistics

- Contrast for systems A, B and protocols X, Y: c = [X(A) − X(B)] − [Y(A) − Y(B)]. One shared document index matrix, seed 13, B = 20,000 (per-system CIs use its first 1,000 rows, equal to the project's matrix). Two-sided bootstrap p, floored at 1/B.
- BH-FDR at q = 0.05 within each family and panel. Family T = 3 typed protocol pairs × 55 system pairs = 165 contrasts in Panel S.
- Tiers: (i) the point order flips; (ii) (i) and the contrast is BH-significant (**decision tier**); (iii) (ii) and both per-protocol differences have CIs excluding 0.

### 1.3 Gates

G0: 30 committed F1 values re-computed exactly (passed). G3: a system against itself gives contrast 0 and p = 1 (passed); negative controls clean (0 tier-(ii) reversals in N_llm and N_enc).

### 1.4 Support rule (pre-registered)

| | Rule |
|---|---|
| SUPPORTED | at least one tier-(ii) reversal in Panel S, Family T, and none in either negative control |
| NOT SUPPORTED | no tier-(ii) reversal, every contrast CI half-width ≤ 0.03, negative controls clean |
| UNDECIDED | otherwise |

## 2. Results

### 2.1 Panel S systems (100 documents)

| System | Typed exact | Typed relaxed | Typed unique | Spurious per gold |
|---|---|---|---|---|
| Q3B fp16 0-shot | 0.115 | 0.137 | 0.163 | 0.78 |
| Q3B fp16 1-shot | 0.186 | 0.223 | 0.310 | 1.64 |
| Q3B fp16 3-shot | 0.205 | 0.226 | 0.361 | 2.12 |
| Q3B fp16 5-shot | 0.216 | 0.238 | 0.383 | 2.67 |
| Q3B fp16 capped (1.1) | 0.217 | 0.238 | 0.369 | 1.71 |
| Q7B NF4 capped (1.1) | 0.217 | 0.243 | 0.443 | 2.38 |
| Q14B NF4 capped (1.1) | 0.246 | 0.267 | **0.532** | 3.07 |
| Q3B Format B, GLiNER spans (1.4) | 0.180 | 0.194 | 0.343 | 2.62 |
| RoBERTa n50 (3 seeds) | 0.112 | 0.160 | 0.131 | 0.38 |
| RoBERTa n100 (3 seeds) | 0.315 | 0.384 | 0.335 | 0.39 |
| RoBERTa n250 (3 seeds) | 0.415 | 0.502 | 0.436 | 0.39 |

The LLMs gain 5 to 29 points from exact to unique; RoBERTa gains 2 to 2.5.

### 2.2 H4.1a: reversals (Panel S, typed family)

165 contrasts: tier (i) 22, **tier (ii) 20**, tier (iii) 6. Largest CI half-width 0.046.

| Kind of pair | Tier-(ii) reversals |
|---|---|
| Format A LLM vs RoBERTa n100: 3B 3-shot, 3B 5-shot, 3B capped, 7B, 14B (each exact vs unique and relaxed vs unique) | 10 |
| 7B / 14B NF4 vs RoBERTa n250 (exact vs unique, relaxed vs unique) | 4 |
| Format B GLiNER vs RoBERTa n100 (exact vs unique, relaxed vs unique) | 2 |
| 3B 0-shot vs RoBERTa n50 (exact vs relaxed, relaxed vs unique) | 2 |
| 3B 1-shot vs Format B GLiNER, within LLM (exact vs unique, relaxed vs unique) | 2 |
| **Total** (18 cross-family + 2 within LLM) | **20** |

The full list is in `4.1_summary.json -> H4.1a.tier2_pairs`. Only one of the 20 does not involve `unique`: 3B 0-shot vs RoBERTa n50 between exact and relaxed, where relaxed forgives RoBERTa's boundary errors (106 of them on the sample).

![Largest contrasts](workspace/figures/4.1_top_contrasts.svg)

### 2.3 H4.1b: where reversals happen (exploratory)

| Pair type | Panel | Contrasts | Tier (ii) | Share |
|---|---|---|---|---|
| cross-family (LLM vs RoBERTa) | S | 72 | 18 | 25% |
| within LLM | S | 84 | 2 | 2.4% |
| within encoder | S | 9 | 0 | 0% |
| within encoder | R (full fold) | 198 | 2 | 1.0% |

### 2.4 H4.1c: Kendall tau-b (effect size, no verdict)

| Protocols | Panel S (11) | Panel F (14) | Panel R (12) |
|---|---|---|---|
| exact vs relaxed | 0.93 [0.82, 1.00] | 0.96 [0.87, 1.00] | 0.94 [0.85, 1.00] |
| exact vs unique | 0.64 [0.45, 0.75] | 0.78 [0.67, 0.85] | 0.97 [0.85, 1.00] |
| relaxed vs unique | 0.64 [0.38, 0.71] | 0.78 [0.63, 0.82] | 0.91 [0.82, 0.97] |

No bootstrap replicate gives tau = 1 between exact and unique in Panels S or F. Panel F's higher tau comes from adding three strong encoders that rank first under every protocol, which is why tau over a mixed-quality panel is a weak test.

![Rank bump chart](workspace/figures/4.1_rank_bump.svg)

### 2.5 Robustness

- Strict normalisation (`deal_metric.deal_key`): 19 tier-(ii) reversals under it; 17 of the 19 original `unique` reversals survive.
- Untyped family: verdict rule also met (24 tier-(ii) reversals).

### 2.6 Verdict

**H4.1a SUPPORTED**: 20 tier-(ii) reversals, both negative controls clean. H4.1b: reversals concentrate in cross-family pairs (exploratory, no verdict). H4.1c: descriptive.

## 3. What it means

- A table that compares Format A LLMs with an encoder must name the protocol, and should show `exact` and `unique` side by side: they can give opposite orders for the same pair.
- The 0.483 propagation ceiling of 1.4 is an `exact` effect. Under `unique` the Format A oracle scores 0.996 (4.2).
- "Which LLM is best" is also protocol-dependent among the LLMs, but only weakly (2 of 84 within-LLM contrasts).

## 4. Limitations

- **No full-data RoBERTa in the tested panel.** "LLMs beat RoBERTa under `unique`" holds only against RoBERTa trained on 50 to 250 documents. Full-data RoBERTa (0.680 exact on the sample) appears only in Panel F, where no contrast was tested.
- **Confounded systems.** The 1.1 runs (about 2 effective shots; 7B and 14B in NF4) are used as systems; their labels describe the runs, not clean size steps.
- **Placeholder normalisation** for `unique` (`evaluator.default_normalise`; the paper's rule is not available). The strict-normalisation check limits the risk.
- **100 documents** for every LLM system; rare roles contribute little.
- **The prereg file still says "Status: DRAFT"**, although it was committed before the run.

## 5. Files

| Path | Content |
|---|---|
| `workspace/results/4.1_summary.json` | gates, verdicts, tier counts, tier-(ii) pairs, tau, robustness |
| `workspace/results/4.1_panelS_systems.csv` | table 2.1 with CIs for all nine metrics |
| `workspace/results/4.1_panelS_context.csv` | error breakdown, spurious per gold, parse failures, agreement with the 5-shot run |
| `workspace/results/4.1_panelS_familyT_contrasts.csv`, `..._familyU_...`, `..._strictnorm_...` | every contrast with p, BH p and tiers |
| `workspace/results/4.1_panelR_familyT_contrasts.csv` | within-encoder control |
| `workspace/results/4.1_negative_control_N_llm.csv`, `..._N_enc.csv` | negative controls |
| `workspace/results/4.1_kendall.csv`, `4.1b_pair_types.csv` | tables 2.3 and 2.4 |
| `workspace/figures/4.1_rank_bump.svg`, `4.1_top_contrasts.svg` | figures |
| `workspace/runs/` | copies of the panel runs (predictions + meta) |
| `utils/rank_stability.py`, `utils/test_rank_stability.py` | panels, scoring, contrasts, BH, tiers, tau |

## 6. Reproduce

CPU is enough (Kaggle Accelerator = None, or locally). The notebook clones the repo as `buster_lib`, checks that all 69 input files exist, copies the panel runs from their own workspaces, downloads BUSTER from Hugging Face and runs top to bottom. To add new systems (1.1 redo, LoRA, detect-then-type), add them as a separate Panel S+ in the panel file and report it separately; do not edit Panel S.
