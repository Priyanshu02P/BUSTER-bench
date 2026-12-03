# 1.3 · Does better serving close the LLM-vs-encoder cost gap?

Status: **run** (Kaggle, 2 × Tesla T4). **Partial:** both vLLM arms failed at start-up, so only the two HF arms were measured.
Notebook: [`1.3_serving_cost.ipynb`](1.3_serving_cost.ipynb) · Pre-registration: [`workspace/prereg/1.3.md`](workspace/prereg/1.3.md) · Summary file: [`workspace/results/1.3_summary.json`](workspace/results/1.3_summary.json)

This document is self-contained: it defines the question, the arms, the metrics and the rule, so it can be read without any other write-up. Background: the paper reports a 554x cost gap between a few-shot LLM and RoBERTa, measured with unbatched Hugging Face generation. The question is how much of that gap is the serving set-up rather than the model.

## Abstract

Qwen2.5-3B-Instruct (fp16, uncapped 5-shot Format A) is served four ways on the 100-document sample: HF unbatched (baseline), HF batched, vLLM without and with prefix caching. Cost is GPU-seconds per document; the reference is RoBERTa-base inference on the same GPU type. Result: **HF batching cuts the LLM cost by 1.8x (ratio 1,672x to 928x against GPU RoBERTa) at equal quality**, far short of the 10x the hypothesis asks for. Both vLLM arms crashed before generating anything, so **the experiment says nothing about vLLM**. The pre-registered hypothesis is **not supported**, for HF only, on one timing repeat.

## Key findings

- **The baseline gap on this hardware is 1,672x**, not 554x (the paper's definition of its ratio is unverified, so the two are not comparable).
- **HF batching halves the cost** (41.6 to 23.1 GPU-seconds per document) and keeps quality: typed F1 0.218 vs 0.216, difference +0.3 points [-0.0, +0.7], 95.8% of mentions identical.
- **The gap stays enormous.** After batching the LLM is still 928x the GPU encoder and 116x the encoder on CPU.
- **vLLM never ran.** Both arms raised `AssertionError: daemonic processes are not allowed to have children`: vLLM starts a child process and the project's data-parallel worker is a daemonic process (`artifacts/serving_logs/`). The summary file kept only the first line, "data-parallel worker 0 failed:".
- **Break-even is about annotation, not inference.** With labels free, RoBERTa pays for its training after 84 (unbatched) or 152 (batched) documents. At an assumed $1 per labelled document (2,270 documents) the break-even moves to about 0.4 to 0.7 million documents at the mid price.

## 1. Design

| | Detail |
|---|---|
| LLM | Qwen2.5-3B-Instruct fp16, Format A, 5-shot uncapped (about 4.2k shot tokens, identical for every request), 768 new tokens, greedy, data-parallel on 2 × T4 |
| Arms | `hf_unbatched` (baseline, restored from the 5.1b 5-shot run by design), `hf_batched`, `vllm_nocache`, `vllm_cache` |
| Encoder | RoBERTa-base inference with the 5.1a windowing, on GPU (100 docs) and CPU (20 docs) |
| Documents | the 100-document FOLD 5 sample; warm-up on 6 FOLD 4 documents, not timed |
| Repeats | 1 per arm (a fresh engine per repeat, so a warm prefix cache cannot flatter repeat 2) |

**Cost.** Wall-clock seconds per document × GPUs allocated × price. Prices are assumptions in `utils/cost.py`: $0.20, $0.50 and $1.00 per GPU-hour (spot, on-demand, managed). The ratio LLM/encoder does not depend on the price when both run on a T4.

**Quality gate.** An arm counts only if its typed F1 is non-inferior to the baseline (margin 3 points, paired bootstrap); otherwise a faster arm would be a different system.

**Support rule (pre-registered).** Best arm = cheapest non-inferior arm. r0 = baseline ratio to GPU RoBERTa, r1 = best arm's ratio. Supported if (a) r0/r1 ≥ 10 and (b) r1 > 10, each on both the fastest and slowest repeat.

## 2. Results

### 2.1 Cost per arm (100 documents)

| Arm | Wall s/doc | GPU-s/doc | $ per 1,000 docs (mid) | × RoBERTa GPU | × RoBERTa CPU |
|---|---|---|---|---|---|
| HF unbatched (baseline) | 20.8 | 41.6 | 5.77 | 1,672 | 209 |
| HF batched | 11.5 | 23.1 | 3.20 | **928** | 116 |
| vLLM, no cache | failed | | | | |
| vLLM, prefix cache | failed | | | | |
| RoBERTa-base GPU | 0.025 | 0.025 | 0.0035 | 1 | |
| RoBERTa-base CPU | 1.24 | 2.48 | 0.028 | | 1 |

Tokens: 1.23 M in and about 22 k out for 100 documents (98% of the work is reading the prompt, which is why prefix caching was the arm to test).

![Cost and ratio](workspace/figures/1.3_cost_and_ratio.png)

### 2.2 Quality

| Arm | Typed F1 [95% CI] | Δ vs baseline (points) | Mention agreement | Parse failures | Gate |
|---|---|---|---|---|---|
| HF unbatched | 21.6 [18.5, 24.8] | | 100% | 5.3% | baseline |
| HF batched | 21.8 [18.7, 24.9] | +0.3 [-0.0, +0.7] | 95.8% | 4.5% | non-inferior |

### 2.3 Break-even volume (mid price)

| Annotation cost per training document | HF unbatched | HF batched |
|---|---|---|
| $0 (training compute only, 29 min on 2 × T4) | 84 docs | 152 docs |
| $1 | 0.39 M docs | 0.71 M docs |
| $5 | 2.0 M docs | 3.5 M docs |
| $20 | 7.9 M docs | 14.2 M docs |

![Break-even](workspace/figures/1.3_break_even.png)

### 2.4 Verdict

**NOT SUPPORTED.** (a) fails: the shrink is 1.8x, not ≥ 10x. (b) holds: the best ratio (928x) stays above 10x. Best arm: `hf_batched`. With one repeat the range has zero width, so timing noise could not make the verdict UNDECIDED; a second repeat is needed before the 1.8x is quoted as precise.

## 3. Limitations

- **No vLLM measurement.** The failure is a launch bug (daemonic worker), not evidence that vLLM is slow on a T4. Do not write "vLLM does not help".
- **One repeat per arm.**
- **Prices and annotation costs are assumptions.** Ratios are robust to them; dollars and break-even volumes are not.
- **One model, one prompt.** A larger LLM costs more per document; a shorter prompt costs less. The prefix-cache case tested here (identical shots for every request) is the best case for caching.
- **Billing.** The LLM is billed for 2 GPUs and the encoder for 1; with data parallel the GPU-seconds per document are the same, so this changes wall-clock, not cost.
- **The paper's 554x definition is unverified** (`cost.PAPER_RATIO_DEFINITION`).

## 4. Files

| Path | Content |
|---|---|
| `workspace/results/1.3_summary.json` | verdict, arms, encoders, quality, failures |
| `workspace/results/1.3_cost_table.csv` | table 2.1 for all three price scenarios |
| `workspace/results/1.3_break_even.csv` | table 2.3 for all scenarios |
| `workspace/decisions/1.3_cost.json` | verdict and best arm |
| `workspace/artifacts/serving_logs/` | the full vLLM tracebacks (CRLF line endings) |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5_nocap/` | baseline (copy of the 5.1b run) |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5_nocap_hf_batched/` | batched arm |
| `workspace/figures/1.3_cost_and_ratio.*`, `1.3_break_even.*` | figures |
| `utils/cost.py`, `utils/serving.py` | cost model and resilient serving chain |

## 5. Reproduce / finish

Kaggle "GPU T4 × 2", Internet on; push `notebooks/5_1b/workspace` before cloning (the baseline is restored from it). To finish 1.3: make the data-parallel workers non-daemonic, or run one vLLM process per GPU with `CUDA_VISIBLE_DEVICES` (spec 09, K8); keep the whole exception text; then rerun the two vLLM arms with 2 repeats each, plus a second repeat of the HF arms.
