# 1.1 · Does a bigger few-shot LLM close the gap to RoBERTa? Qwen2.5 3B, 7B and 14B on BUSTER

Status: **run** (Kaggle, 2 × Tesla T4, 100-document sample, Qwen2.5-3B, 7B and 14B).
Notebook: `1-1-model-size-sweep.ipynb` (the executed copy belongs next to this file; the unexecuted source is `indev/1.1_model_size_sweep_kaggle.ipynb`) · Pre-registration: [`workspace/prereg/1.1.md`](workspace/prereg/1.1.md) · Summary file: [`workspace/results/1.1_summary.json`](workspace/results/1.1_summary.json)

This document is self-contained: it defines the task, data, metrics and protocol, so it can be read without any other write-up.

## Abstract

Few-shot prompted LLMs score far below a fine-tuned RoBERTa on BUSTER, a benchmark of English M&A press releases with six entity roles. This study asks whether that gap is a size problem. Qwen2.5-Instruct models of 3B, 7B and 14B parameters were run on the same 100 test documents with the same prompts, and compared with RoBERTa-base trained on all 2,270 training documents. Typed exact micro-F1 is **0.217, 0.217 and 0.246** for the three sizes against **0.680** for RoBERTa; the gap is 43 to 46 points and the 95% intervals exclude zero. A larger model finds more mentions (recall 0.34, 0.43, 0.59) but precision stays near 0.15, so the number of spurious predictions grows with size (925, 1,288, 1,665 against 164 for RoBERTa). The pre-registered rule is met, but two settings of the run limit what it shows: the "5-shot" prompts were capped and held **about 2 examples**, and the 7B and 14B ran in 4-bit. The follow-up 1.1a shows that 4-bit alone changes most of a 3B model's predictions, so the size effect cannot be separated from precision here.

## Key findings

- **The gap is large and does not close with size.** Best LLM (14B) 0.246 against RoBERTa 0.680 on the same documents; paired difference -43.4 points (95% CI -47.1 to -39.5).
- **Size buys recall, not precision.** Precision is 0.16, 0.15, 0.16; recall rises from 0.34 to 0.59. Spurious predictions grow with size, so the 14B makes about 3.1 spurious predictions per gold mention (RoBERTa: 0.3).
- **The size effect is small and concentrated.** 3B to 7B adds 0.04 points, 7B to 14B adds 2.8 points, with overlapping intervals. The gain sits in the rare advisor and revenue roles; buying, selling and acquired company stay at 10 to 26 F1 for every size.
- **The runs are not what the label says.** "5-shot" prompts kept 2 examples for 221 of 245 chunks (3 for 23, 1 for one), and 7B/14B were 4-bit NF4.
- **The best LLM sits between RoBERTa trained on 50 and on 100 documents** (0.246 against 0.112 and 0.315 on the same documents; seed s.d. at 100 documents is 0.13).

## 1. Hypothesis and decision rule

| ID | Hypothesis | Decision rule | Outcome |
|---|---|---|---|
| H1.1 | Larger few-shot LLMs do not close the gap to RoBERTa. | All three: (a) typed F1 does not fall with model size; (b) the 7B and 14B stay below RoBERTa; (c) spurious predictions are the largest error type for every size. | **Supported under the written rule** (see 4.5 for how much that says). |

Condition (a) holds by point estimates (0.2170, 0.2175, 0.2457). Condition (b) holds with the CI excluding zero for both models. Condition (c) holds for all three.

## 2. Design

### 2.1 Task, data and metrics

BUSTER annotates English M&A press releases (SEC EDGAR) with six roles: buying company, selling company, acquired company, legal advisor, other advisor, annual revenue. Test fold: FOLD 5, 754 documents, 4,163 mentions. The LLM sample is 100 documents from FOLD 5 (seed 13; the same documents as in 1.4, taken from that run's `meta.json`), with 542 mentions.

- **Typed exact micro-F1** (primary): a prediction counts only if span and role both match. **Role macro-F1**: mean of the six per-role F1. **Document macro-F1**: mean of per-document F1. **Untyped F1**: role ignored.
- **Five-way error breakdown:** correct, wrong role, boundary, missed, spurious.
- **Paired document bootstrap:** 1,000 resamples of whole documents, one shared index matrix (seed 13), so document difficulty cancels in differences.
- Parse failures (output not a parseable JSON list) yield no predictions and count as misses.

### 2.2 What was actually run

| | Qwen2.5-3B-Instruct | Qwen2.5-7B-Instruct | Qwen2.5-14B-Instruct |
|---|---|---|---|
| Precision | fp16 | **4-bit NF4** | **4-bit NF4** |
| 2 × T4 strategy | data-parallel (one replica per GPU) | model-parallel | model-parallel |
| Nominal shots | 5 | 5 | 5 |
| **Prompt cap** | 3,072 tokens | 3,072 | 3,072 |
| **Examples really in the prompt** | 1: 1 chunk · 2: 221 · 3: 23 | same | same |
| Mean prompt tokens per chunk | 2,568 | 2,568 | 2,568 |
| max new tokens | 256 | 256 | 256 |
| Batch size | 1 | 1 | 1 |

All three share chunking (500 words, 100 overlap), greedy decoding, Output Format A (text and label, chosen in 1.4) and the greedy-label-coverage shot order. fp16 compute throughout because the T4 has no native bf16 (1.4 used bf16). The cap drops whole examples from the end of the prompt, so the effective prompt is the instructions, the first two or three examples and the chunk. A shot costs about 835 tokens, the instructions plus chunk about 830 more. A planned 32B run and two further steps (full-fold extension for competitive sizes, a 7B fp16 quantisation control) did not happen: no 32B run is in the workspace, `competitive_models` is empty (no model came within 0.10 of RoBERTa), and the control was off by default.

RoBERTa reference: RoBERTa-base trained on all 2,270 documents, mean of three seeds (5.1a), scored on the same 100 documents.

## 3. Results

### 3.1 F1 against model size

| System | Typed F1 | 95% CI | Precision | Recall | Role macro-F1 | Doc macro-F1 | Untyped F1 | Parse failures |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B (fp16) | 0.217 | 0.183 to 0.252 | 0.159 | 0.343 | 0.243 | 0.214 | 0.250 | 1.6% |
| Qwen2.5-7B (NF4) | 0.217 | 0.189 to 0.248 | 0.145 | 0.432 | 0.285 | 0.218 | 0.257 | 1.6% |
| Qwen2.5-14B (NF4) | 0.246 | 0.217 to 0.277 | 0.155 | 0.590 | 0.377 | 0.264 | 0.269 | 2.0% |
| RoBERTa-base (2,270 docs, 3 seeds) | **0.680** | 0.638 to 0.722 | 0.640 | 0.727 | 0.694 | 0.672 | 0.704 | – |

![F1 against model size](workspace/figures/1.1_f1_vs_size.png)

The 3B reproduces the 1.4 baseline (0.217 here, 0.215 there) although the run differs in dtype, prompt cap, output cap and parallelism.

### 3.2 The gap to RoBERTa

Paired difference LLM minus RoBERTa on identical documents (points, 95% CI):

| Model | Typed micro-F1 | Role macro-F1 |
|---|---|---|
| 3B | -46.3 [-50.7, -41.3] | -45.2 [-52.2, -37.3] |
| 7B | -46.3 [-50.3, -41.5] | -40.9 [-47.0, -34.8] |
| 14B | -43.4 [-47.1, -39.5] | -31.8 [-36.4, -27.3] |

![Paired differences to RoBERTa](workspace/figures/1.1_paired_vs_roberta.png)

### 3.3 Error anatomy: size buys recall, spurious predictions grow

Mentions on the 100 documents (542 gold mentions); RoBERTa is the mean over its three seeds:

| System | Correct | Wrong role + boundary | Missed | Spurious | Spurious per gold mention |
|---|---|---|---|---|---|
| 3B | 186 | 61 | 295 | 925 | 1.7 |
| 7B | 234 | 88 | 220 | 1,288 | 2.4 |
| 14B | 320 | 78 | 144 | 1,665 | 3.1 |
| RoBERTa | 394 | 59 | 89 | 164 | 0.3 |

![Five-way error breakdown](workspace/figures/1.1_errors_counts.png)

Condition (c) holds for every size, but it is not specific to LLMs: RoBERTa trained on all data also has spurious predictions as its largest error type on the full fold (about 1,180 against 580 missed, 5.1a), at a far lower rate. The meaningful comparison is the rate: 1.7 to 3.1 spurious per gold mention for the LLMs, 0.3 for RoBERTa. Part of this is the propagation step (1.4): a label found once is copied to every occurrence of the string, including occurrences the annotators did not mark.

### 3.4 Per role

Typed F1 (%) on the sample; revenue (31 mentions), legal advisor (13) and other advisor (24) are noisy:

| System | Buying | Selling | Acquired | Legal adv. | Other adv. | Revenue |
|---|---|---|---|---|---|---|
| 3B | 22.9 | 9.6 | 24.7 | 53.8 | 16.1 | 18.5 |
| 7B | 20.9 | 11.0 | 25.3 | 62.9 | 29.8 | 21.4 |
| 14B | 24.0 | 12.4 | 26.2 | 88.9 | 42.4 | 32.2 |
| RoBERTa | 70.3 | 71.1 | 62.9 | 65.0 | 65.7 | 81.5 |

![Per-role heatmap](workspace/figures/1.1_per_role_heatmap.png)

The three frequent roles (buying, selling, acquired: 474 of 542 mentions) do not move with size. The gain of the 14B comes from the advisor roles and revenue, where it matches or exceeds RoBERTa for legal advisors. This is the pattern 1.4 predicted: telling buyer from target and seller is not what limits the LLM, finding the right occurrences is.

### 3.5 Where the best LLM sits on RoBERTa's learning curve

Same 100 documents and bootstrap indices; RoBERTa runs from 5.1a (mean over three seeds):

| RoBERTa training documents | 25 | 50 | 100 | 250 | 500 | 1,000 | 2,270 |
|---|---|---|---|---|---|---|---|
| Typed F1 | 0.000 | 0.112 | 0.315 | 0.415 | 0.612 | 0.670 | 0.680 |
| Seed s.d. | 0.000 | 0.171 | 0.132 | 0.060 | 0.037 | 0.001 | 0.015 |

The 14B (0.246) is above RoBERTa trained on 50 documents and below the same model trained on 100. This is descriptive: the small-size end is a lower bound (5.1a), the seed s.d. at 100 documents is 0.13, and the LLM runs held about 2 shots. The formal crossover test is 5.1b.

### 3.6 Cost (indicative)

| Model | Prompt tokens per document | Generated tokens per document | Seconds per document |
|---|---|---|---|
| 3B (data-parallel) | 6,291 | 108 | 6.8 |
| 7B (model-parallel) | 6,291 | 121 | 21.2 |
| 14B (model-parallel) | 6,291 | 156 | 49.4 |

Model-parallel on two GPUs gives capacity, not speed (one GPU computes at a time), and the 3B uses both GPUs, so the seconds are not comparable across strategies. Proper cost numbers belong to 1.3.

## 4. Discussion

1. **The gap is not a size effect at this scale.** From 3B to 14B the typed F1 gains 2.9 points, against a gap of 43 points. The 7B step is +0.04 points.
2. **More capacity means more of everything.** Recall rises, precision does not, and spurious predictions grow by 80% from 3B to 14B. A larger model does not read the annotation convention better; it finds more candidates and labels more of them.
3. **The rare, semantically clear roles benefit first.** Legal advisors are recognisable from the name; buyer, seller and target depend on the deal structure and the expansion step.
4. **Read the "supported" with care.** Condition (a) is satisfied by a +0.04-point step; the rule has no tolerance, so it passes on noise. The conclusion rests on (b) and on the error rates, not on (a).
5. **Size and precision are confounded.** 1.1a measured what 4-bit does to a 3B model: typed-mention agreement with fp16 drops to 29% (NF4), and typed F1 moves by -0.5 points (CI -3.5 to +2.9). That shift is as large as the size steps in this study. A true 7B in fp16 would clarify it; it did not fit on 2 × T4 in an earlier attempt.

## 5. Limitations

- **Effective shots are about 2, not 5.** The 3,072-token cap drops whole examples (`shots_kept_hist`). Results describe a 2-shot prompt; the 1.4 run with a real 5-shot prompt agreed with this one on only 34% of mentions yet scored the same F1 (0.215 against 0.217), so the shot count does not appear to matter for the 3B here, but that was not tested in isolation. **Experiments that vary the number of shots must run uncapped (5.1b does).**
- **Quantisation confound.** Only the 3B is fp16 (see 1.1a).
- **Output cap of 256 tokens** (1.4 used 768). Outputs cut off at the cap become parse failures and therefore misses; in 1.1a about 1.6% of the 3B's chunks hit the cap, more for quantised models (10.6% for NF4).
- **One sample, 100 documents, 542 mentions.** Intervals are about ±3 points; per-role numbers are noisy. The full-fold extension was not run because no model was competitive.
- **One family, one prompt.** The prompt was designed for the 3B; larger models may profit from different instructions. No 32B result.
- **Different parallel strategies** change padding and thus can change greedy outputs marginally.

## 6. Consequences for other experiments

| Experiment | Consequence |
|---|---|
| 1.1a | Isolates precision from size on the 3B and on RoBERTa. |
| 5.1b | Do not reuse these runs as "5-shot"; run uncapped; use the best non-quantised model (the 3B) as the main LLM. |
| 1.2, 1.3, 2.1 | The 14B (0.246) is the best result here but is 4-bit and about 7 times slower than the 3B; it is not clearly better than the 3B within noise. |

## 7. Files

| Path | Content |
|---|---|
| `workspace/results/1.1_summary.json` | verdict, conditions, F1 per model, RoBERTa curve on the sample; read by 1.1a and 5.1b |
| `workspace/results/1.1_sample_metrics.csv` | table 3.1 plus cost columns |
| `workspace/results/1.1_roberta_curve_on_sample.csv` | table 3.5 |
| `workspace/runs/llm_qwen2.5-{3b,7b,14b}_fmtA_shots5/` | the three LLM runs (`predictions.csv`, `raw_outputs.jsonl`, `meta.json` with `shots_kept_hist`). The run id says "shots5"; the prompts held about 2 examples |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5_t14/`, `roberta_n*_s*/` | copies of the 1.4 baseline and the 5.1a runs, restored for scoring |
| `workspace/figures/` | all figures, PNG and SVG |
| `workspace/prereg/1.1.md` | the pre-registration |

## 8. Reproduce

Kaggle "GPU T4 × 2", Internet on. The notebook clones the repository as `buster_lib` and restores the 1.4 and 5.1a outputs from the committed `notebooks/1_4/workspace` and `notebooks/5_1a/workspace`. One model per session is safest (`RUN_MODELS`); raw outputs are cached every five documents. With `BUSTER_DRY_RUN=1` the notebook uses synthetic data and a mock LLM to check the plumbing; those numbers mean nothing.
