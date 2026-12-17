# 01 · Project overview (high level)

## One-paragraph summary

BUSTER-bench is a pre-registered, reproducible study of **entity-role extraction from M&A press releases** (BUSTER benchmark, English SEC EDGAR exhibits). The central question, extending the paper *"Where Do Entity Roles Break?"*: **when does a fine-tuned encoder (RoBERTa-base) beat a few-shot prompted LLM (Qwen2.5-Instruct), why, and what limits each?** So far the evidence says: the encoder wins by a very wide margin at mention level (about 0.68 vs 0.22 typed F1 on a 100-document sample), the LLM's problem is **over-generation (precision ~0.14) and failure to abstain, not role confusion**, and a large part of the LLM's deficit is structural: the text-and-label output format plus label propagation caps even a perfect LLM at 0.483 F1. Neither detect-then-type (2.1) nor extra context (3.1) closes the gap, a predicted deal tuple as a hint helps only marginally (3.3), and at **deal-tuple level** the LLM is ahead of a 100-document RoBERTa (3.3; the full-data RoBERTa is not yet scored that way). Serving configuration (NF4 vs fp16, model- vs data-parallel) moves F1 by about 6.5 points on identical prompts, which every cross-experiment comparison must respect.

## Task

Given an English business-transaction document, find every **mention** and give it one of six roles:

| Role (code) | Meaning |
|---|---|
| `BUYING_COMPANY` | the acquirer |
| `SELLING_COMPANY` | the vendor / divesting party |
| `ACQUIRED_COMPANY` | the target |
| `LEGAL_CONSULTING_COMPANY` | law firm advising any party |
| `GENERIC_CONSULTING_COMPANY` | non-legal advisor (bank, financial advisor, consultancy) |
| `ANNUAL_REVENUES` | annual revenue figure of a company |

## Data (HF `expertai/BUSTER`)

| Split | Folds | Documents | Mentions | Use |
|---|---|---|---|---|
| Train | FOLD_1-3 | 2,270 | 12,486 | RoBERTa training; few-shot example pool |
| Validation | FOLD_4 | 755 | 4,096 | RoBERTa checkpoint choice. **The only fold allowed for tuning.** |
| Test | FOLD_5 | 754 | 4,163 | final scoring, never tuned on |
| LLM sample | 100 docs of FOLD_5, seed 13 | 100 | 542 | every LLM run so far (GPU time). Ids in `notebooks/*/workspace/artifacts/sample_ids.txt` (and every `meta.json`) |

Sample role counts: 224 buying, 47 selling, 203 acquired, 13 legal, 24 other-advisor, 31 revenue. Rare-role cells are very noisy.
BUSTER also has a **silver corpus** (6,196 docs), not used (hypotheses 5.2/5.3 are out of scope).
`data.get_splits` prints a warning if split sizes differ from 2,270/755/754 (the hypotheses doc mentions an unexplained "7-mention discrepancy in FOLD 4", item 4.3, which is out of scope).

## Metrics (evaluator v1.0.0, frozen)

- **Typed exact micro-F1 (primary):** span and role must both match exactly.
- Role macro-F1 (mean of six per-role F1; the one quoted in write-ups), document macro-F1, untyped F1.
- Five-way error taxonomy: correct, wrong_role, boundary, missed, spurious.
- Protocols in code: `exact`, `relaxed` (IoU), `unique` (unique-entity, uses `default_normalise`; the paper's normalisation may differ, flagged in code).
- **Intervals:** paired document bootstrap, 1,000 resamples, one shared index matrix, seed 13. CI at 100 documents is about **±3 points**.
- Extra diagnostics: mention agreement / drift between two runs (`utils/drift.py`), parse-failure rate, share of chunks hitting the output cap, `shots_kept_hist`.

## Systems under test

| System | Details |
|---|---|
| **RoBERTa-base** token classifier | BIO over 6 roles; 5 epochs, lr 3e-5, effective batch 16, 512-token windows, 128 overlap; checkpoint = lowest FOLD_4 val loss; seeds 13/21/42; sizes 25 to 2,270 docs (nested subsets per seed). Full-data reference: **0.709 typed F1 on full FOLD_5** (0.680 on the 100-doc sample; do not mix the two). |
| **Qwen2.5-Instruct** few-shot | 3B (fp16, except 3.1: NF4), 7B and 14B (4-bit NF4 in 1.1). Chunks of 500 words, 100 overlap; greedy; **Format A**: model returns JSON `{text,label}` pairs, majority label per string across chunks, then labels are **propagated to every occurrence** of the string. Shots chosen by greedy label coverage (order stored in `shots_greedy_label_coverage.json`, nested). |
| **Format B** (mention-level) | numbered candidate spans in the prompt, model returns `{index,label}` with `NONE`. Candidates: gold (oracle, diagnostic only) or GLiNER stage 1 (`urchade/gliner_large-v2.1`, labels "company"/"annual revenue amount", threshold 0.3 untuned, 200/40 chunking). Tested in 1.4, rejected. |

## Hardware and compute reality

Kaggle "GPU T4 x 2" (2 x 15 GB), Internet on, 12 h session cap. **No bf16, no FlashAttention-2 on T4.** 3B fp16 fits on one GPU (data-parallel, one replica per GPU); 7B fp16 did not fit; 14B/32B need 4-bit. HF generate at batch size 1 (avoided OOM); measured 4.4 / 4.8 / 10.0 / 20.8 s per document at 0 / 1 / 3 / 5 shots (3B). A vLLM backend exists in code but has **not been used for any reported result**. Also measured: 3B NF4 model-parallel 14-18 s per document (3.1 oracle arms) vs fp16 data-parallel 7.5 s per document (3.3 oracle control); LoRA 1.5B model-parallel about 825 tokens/s.

## Repository layout

```
README.md                       top-level summary of experiments + lessons
utils/                          helper package (imported as buster_lib.utils): config, data, evaluator, stats, prompts,
                                propagation, shots, llm, encoder, drift, candidates, runs, viz, synthetic; 3 test files (13 tests)
notebooks/<id>/                 FINISHED experiments: executed notebook, README.md (hypothesis document), workspace/
  workspace/prereg/             pre-registration (should be committed BEFORE the run)
  workspace/runs/<run_id>/      predictions.csv, meta.json, raw_outputs.jsonl (LLM runs)
  workspace/results|figures|decisions|artifacts/
indev/                          git-ignored, **not in the 2026-12-17 zip**: stale sources, hypotheses doc, its own README
instructions/                   THIS folder
```
Experiment folders present: `1_1`, `1_1a`, `1_2` (attempt, no result), `1_3`, `1_4`, `2_1`, `3_1`, `3_3`, `4_1`, `4_2`, `5_1a`, `5_1b` (each with a README except that `1_1` lacks its executed notebook). Repo size about 54 MB of notebooks/workspaces plus 12 MB `.git`.

## Conventions that matter

- **Run ids:** `llm_<model>_fmt<A|B>_shots<k>[_<tag>]`, `roberta_n<size>_s<seed>[_p-<precision>]`. Tags: `t14` = the 1.4 run, `nocap` = no prompt cap, `p-nf4` etc. = precision arm. **`shots<k>` is nominal; read `shots_kept_hist` in `meta.json`.**
- **Standard prediction schema:** `run_id, document_id, start, end, text, label, confidence, source_stage`; any run can be re-scored on any subset of its `doc_ids_covered`.
- **Pre-registration:** hypothesis, systems, metrics, decision rule in `workspace/prereg/`, applied mechanically by the notebook.
- **Dry run:** `BUSTER_DRY_RUN=1` (default is ON when the env var is unset): synthetic data, mock LLM, outputs in `workspace_DRYRUN/`. Plumbing only; numbers are meaningless.
- **Evaluator is frozen** (`EVALUATOR_VERSION 1.0.0`; "never change this file after Phase 0"). Add new metrics in new modules.
