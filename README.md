# BUSTER-bench: prompted LLMs versus fine-tuned encoders for M&A entity extraction

Priyanshu Patel · November 2026

This repository holds a set of controlled experiments on **BUSTER**, a benchmark of English press releases about company acquisitions. The task is to find every entity mention and give it one of six roles. The experiments ask what limits a prompted LLM on this task, and how it compares with a fine-tuned RoBERTa-base when labelled data is scarce.

Everything here is self-contained. Each experiment has its own hypothesis document next to its notebook, and each defines the data, metrics and protocol it uses.

## The task and the data

| | |
|---|---|
| Source | BUSTER (Hugging Face: `expertai/BUSTER`), EDGAR press releases about business transactions |
| Roles | buying company, selling company, acquired company, legal advisor, other (generic) advisor, annual revenue |
| Gold folds | five folds of about 755 documents each |
| Train | folds 1 to 3: 2,270 documents, 12,486 mentions |
| Validation | fold 4: 755 documents; used for checkpoint choice only |
| Test | fold 5: 754 documents, 4,163 mentions; never used for tuning |
| LLM sample | 100 documents drawn from fold 5 with seed 13, used where LLM runs on all 754 documents are too slow |

**Metrics** (one frozen evaluator, version 1.0.0, shared by every experiment). *Typed exact micro-F1* is the primary score: a predicted mention counts only if span and role both match a gold mention exactly. *Role macro-F1* averages the six per-role F1 values. Every error is classed as wrong role, boundary, missed or spurious (predicted with no gold counterpart). Confidence intervals are 95 % paired-document bootstrap intervals: 1,000 resamples of whole documents with one shared index matrix (seed 13), so document difficulty cancels in differences.

**Seeds.** Sample seed 13, training seeds 13, 21 and 42, bootstrap seed 13.

## Experiments and status

| ID | Question | Status | Headline result | Details |
|---|---|---|---|---|
| **1.4** | Does the output format cap LLM extraction, and does a mention-level format remove the cap? | **run** | A perfect LLM scores only 0.483 typed F1 under the text-and-label format, almost entirely because labels get copied to unannotated occurrences. A mention-level format wins only when given gold spans. | [`notebooks/1_4`](notebooks/1_4/README.md) |
| **5.1a** | How many labelled documents does RoBERTa need? (encoder learning curve) | **run** | Typed F1 rises monotonically from 0.00 (25 documents) to 0.709 (2,270 documents); steep up to 500, flat after 1,000. | [`notebooks/5_1a`](notebooks/5_1a/README.md) |
| **1.1** | Does a bigger few-shot LLM close the gap to RoBERTa? (Qwen2.5 3B, 7B, 14B, 32B) | written, not run | – | `indev/1.1_model_size_sweep_kaggle.ipynb` |
| **5.1b** | LLM shots curve and the crossover against the RoBERTa curve | drafted, not run | – | `indev/5.1b_llm_shots_and_crossover.ipynb` |

Run order: **1.4 → 5.1a → 1.1 → 5.1b**. Each notebook reads files written by the earlier ones: 1.1 needs the 1.4 decision file and the 5.1a runs, and 5.1b needs 1.1 and 5.1a.

## What the finished experiments show

- **The output contract, not the model, caps text-and-label extraction (1.4).** With a perfect model, copying each label to every occurrence of the string gives 0.483 typed F1; relabelling only the gold spans gives 0.996. Strings carrying two roles are rare (1.0 % of mentions). A mention-level format raises F1 by 59.5 points with gold spans but lowers it by 3.5 points [-6.6, -0.4] when spans come from a real detector.
- **The fine-tuned encoder reaches 0.709 typed F1 at full data (5.1a)**, 95 % CI 0.693 to 0.723, role macro-F1 0.736. About 1,000 documents give 0.699. Below 250 documents the results are unstable across seeds and partly under-trained, so the small-data end of the curve is a lower bound.
- **Over-prediction is the common error, but at very different rates.** Spurious predictions are the largest error type for the encoder from 100 training documents upward (about 0.28 per gold mention at full data) and for the 3B few-shot LLM baseline (about 2.6 per gold mention on the 100-document sample).
- **Open question.** Whether the encoder overtakes a few-shot LLM at around 100 labelled documents is not settled by any finished experiment; it is the target of 1.1 and 5.1b. A rough anchor only: the 3B 5-shot baseline scores 0.215 on the 100-document sample, and the encoder at 100 documents averages 0.322 on the full fold with seeds ranging from 0.24 to 0.48. These are different document sets, so they are not a paired comparison.

## Repository layout

```
notebooks/<id>/            one folder per finished experiment
    README.md              hypothesis document: hypotheses, design, results, threats, files
    <notebook>.ipynb       the executed notebook
    workspace/             prereg/, runs/ (predictions + metadata), results/, figures/, decisions/, artifacts/
    outputs/               figures used in the write-up, where present
indev/                     notebooks not yet run (git-ignored)
utils/                     helper package, imported as buster_lib.utils
requirements.txt
```

`utils/` modules: `config` (all hyper-parameters, one place), `data` (loading, chunking, nested subsets, sample draw), `evaluator` (frozen scorer), `stats` (paired document bootstrap), `propagation`, `prompts` (both output formats and parsers), `shots` (greedy label-coverage few-shot selection), `llm` (Hugging Face, vLLM and mock back ends), `encoder` (RoBERTa token classifier), `candidates` (span detector for the mention-level format), `runs` (run schema, resuming, pre-registration helper), `viz`.

Every run directory holds `predictions.csv` in one standard schema (`run_id, document_id, start, end, text, label, confidence, source_stage`) and a `meta.json` with configuration, seeds, serving set-up, GPU, wall-clock time and the ids of the documents it covers, so any run can be re-scored without re-running a model.

## Quick start

```bash
pip install -r requirements.txt
pytest utils/test_evaluator.py      # evaluator unit tests
jupyter lab                         # open a notebook and run all cells
```

Each notebook has a `DRY_RUN` switch near the top. With it on, the notebook uses synthetic documents, a mock LLM and a small linear tagger, runs on a CPU in minutes, watermarks its figures and writes to `workspace_DRYRUN/`. It checks the plumbing only; the numbers mean nothing. Turn it off for the real experiment, which needs the dataset, model weights and GPUs. On Kaggle the notebooks clone this repository as `buster_lib` and pull the committed outputs of earlier experiments from `notebooks/*/workspace`.

## Conventions

- **Pre-registration.** Each experiment writes its hypothesis, systems, metrics and decision rule to `workspace/prereg/` at the start of the run, and the verdict is computed from that rule by code. The file is created by the notebook, so its precedence over the results rests on run order, not on a prior commit.
- **No tuning on the test fold.** Fold 4 is the only place to choose checkpoints or thresholds.
- **One evaluator.** Scoring code is frozen at version 1.0.0; any change would require re-scoring every stored run.
- **Stored outputs.** Raw model text, predictions and metadata are kept for every run, so results can be re-scored and figures redrawn without re-running a model.

## Known limitations of the project so far

- One LLM family (Qwen2.5) and one encoder (RoBERTa-base).
- LLM experiments use a 100-document sample, so intervals are wide and per-role numbers (13 legal-advisor and 31 revenue mentions in the sample) are noisy.
- The 1.1 sweep mixes precision and size at the top end (14B and 32B run in 4-bit on two 15 GB GPUs); this is flagged as a confound in that notebook.
- The span detector used for the mention-level format was not tuned.
