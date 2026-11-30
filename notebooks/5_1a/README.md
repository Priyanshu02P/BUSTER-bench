# 5.1a · Encoder learning curve: how many labelled documents does RoBERTa need?

Status: **run** (Kaggle, 2 × Tesla T4, 21 training runs, about 4.8 GPU-hours of wall-clock).
Notebook: [`5-1a-encoder-learning-curve.ipynb`](5-1a-encoder-learning-curve.ipynb) · Pre-registration: [`workspace/prereg/5.1-encoder.md`](workspace/prereg/5.1-encoder.md)

This document is self-contained. It defines the task, the data, the metrics and the protocol, so it can be read without any other write-up.

## 1. Context

**Task.** BUSTER is a benchmark of English press releases about company acquisitions (SEC EDGAR filings). Each document is annotated with entity mentions of six roles: buying company, selling company, acquired company, legal advisor, other (generic) advisor, and annual revenue. The task is to find every mention and give it the right role.

**Question behind experiment 5.1.** Prompted LLMs need no labelled training data, a fine-tuned encoder does. How many labelled documents does a fine-tuned RoBERTa-base need before it is worth preferring to a few-shot prompted LLM? Experiment 5.1 answers this in two halves:

| Half | Notebook | What it produces |
|---|---|---|
| **5.1a (this one)** | encoder learning curve | RoBERTa quality as a function of training-set size |
| 5.1b | LLM shots and crossover | few-shot LLM quality as a function of number of shots, then the crossover test against 5.1a |

5.1a only builds the encoder side. It does **not** decide the crossover.

## 2. Hypotheses

| ID | Hypothesis | Status | Decision rule |
|---|---|---|---|
| **H5.1** (parent) | RoBERTa trained on 100 documents beats a 5-shot LLM, and the LLM curve is flat by 10 shots. | **Not tested here.** Evaluated in 5.1b. | RoBERTa@100 typed F1 (mean of the three seeds, paired on the same documents) above the 5-shot LLM, **and** the LLM's saturation point (the smallest number of shots after which the next step adds less than 1 F1 point) at most 10 shots. |
| **H5.1a-1** | The encoder learning curve is monotone: more training documents never lower typed F1. | **Supported** (see 4.1). | No tolerance was pre-registered, so it is read strictly: mean F1 and each seed's F1 must be non-decreasing in size. |
| **H5.1a-2** | Descriptive only: the shape of the curve, which roles are learned first, which error types shrink with data. | Reported in 4.2 to 4.4. | None; no thresholds were set. |

## 3. Design

| Item | Value |
|---|---|
| Model | `roberta-base` token classifier, BIO tags over the six roles |
| Training sizes | 25, 50, 100, 250, 500, 1,000, 2,270 documents (2,270 is the whole training pool) |
| Subsets | **Nested** inside each seed: the 50 contain the 25, the 100 contain the 50, and so on. One seeded permutation of the training ids per seed; size *n* is its first *n* items. |
| Seeds | 13, 21, 42. Each seed draws its **own** subsets and its own initialisation, so seed variance mixes subset luck and optimisation luck. |
| Runs | 7 sizes × 3 seeds = 21 |
| Hyper-parameters | identical for every size, no per-size tuning: 5 epochs, learning rate 3e-5, effective batch 16 (micro-batch 4 × accumulation 4), 512-token windows with 128 overlap, weight decay 0.01, 10 % warm-up with linear decay |
| Checkpoint | the epoch with the lowest validation loss |
| Small-data rule | if the best epoch is the last epoch and n ≤ 100, retrain once with 10 epochs and flag the run |
| Data | train: folds 1 to 3 (2,270 documents) · validation: fold 4 (755 documents, checkpoint choice only) · test: fold 5 (754 documents, 4,163 mentions), identical for all 21 runs |
| Hardware | Kaggle 2 × Tesla T4; `torch.nn.DataParallel` splits each micro-batch over both GPUs. The effective batch stays 16. |

**Metrics.** *Typed exact micro-F1* (primary): a predicted mention counts only if its span and its role both match a gold mention exactly. *Role macro-F1*: the mean of the six per-role F1 values, so rare roles weigh as much as frequent ones. *Five-way error breakdown*: correct, wrong role, boundary (overlapping but not exact span), missed, spurious (predicted, no gold counterpart). Confidence intervals are 95 % paired-document bootstrap intervals (1,000 resamples of whole test documents, seed 13). They describe test-set sampling only, not seed-to-seed variation.

## 4. Results

### 4.1 The curve is monotone, steep up to 500 documents and flat after 1,000

![Learning curve of typed F1 against training documents](workspace/figures/5.1a_learning_curve_f1.png)

Mean over three seeds, full test fold:

| Train docs | Typed F1 | s.d. over seeds | 95 % CI (doc bootstrap) | Role macro-F1 | Precision | Recall | Minutes per run |
|---|---|---|---|---|---|---|---|
| 25 | 0.000 | 0.000 | 0.000 to 0.000 | 0.000 | 0.000 | 0.000 | 9.9 |
| 50 | 0.111 | 0.173 | 0.106 to 0.116 | 0.057 | 0.115 | 0.107 | 10.4 |
| 100 | 0.322 | 0.139 | 0.310 to 0.334 | 0.190 | 0.307 | 0.340 | 11.5 |
| 250 | 0.434 | 0.065 | 0.416 to 0.450 | 0.255 | 0.401 | 0.473 | 7.9 |
| 500 | 0.639 | 0.029 | 0.623 to 0.654 | 0.622 | 0.581 | 0.711 | 10.5 |
| 1,000 | 0.699 | 0.004 | 0.684 to 0.713 | 0.717 | 0.665 | 0.739 | 15.8 |
| 2,270 | **0.709** | 0.010 | 0.693 to 0.723 | **0.736** | 0.666 | 0.760 | 29.1 |

Typed F1 per seed:

| Train docs | seed 13 | seed 21 | seed 42 |
|---|---|---|---|
| 25 | 0.000 | 0.000 | 0.000 |
| 50 | 0.023 | 0.000 | 0.310 |
| 100 | 0.246 | 0.238 | 0.483 |
| 250 | 0.412 | 0.382 | 0.507 |
| 500 | 0.630 | 0.617 | 0.672 |
| 1,000 | 0.694 | 0.702 | 0.701 |
| 2,270 | 0.698 | 0.714 | 0.717 |

**H5.1a-1: supported.** Typed F1 does not fall with size in the mean or in any of the three seeds. Role macro-F1 is also non-decreasing in the mean; one seed (42) dips by less than 0.001 between 100 and 250 documents (0.320 to 0.319). That is noise-sized, but it means the strict reading fails for that metric in that seed.

Where the gain happens: +20.6 points from 250 to 500 documents, +6.0 from 500 to 1,000, and only +1.0 from 1,000 to 2,270 (2.3 times the data; the confidence intervals overlap and the difference is about the size of one seed s.d.). **Full-data reference: 0.709 typed F1 (95 % CI 0.693 to 0.723), role macro-F1 0.736.** This is the number later experiments use as the encoder reference.

### 4.2 Small sizes are unstable, and partly under-trained

At 50 and 100 documents the seeds disagree widely (s.d. 17.3 and 13.9 points). At 25 documents **no run learned anything**: all three predict nothing, so precision, recall and F1 are exactly zero and all 4,163 gold mentions count as missed.

The bootstrap interval at 50 documents (0.106 to 0.116) is far narrower than the seed spread (0.000 to 0.310). It reflects only which test documents were drawn, so at small sizes the seed s.d. is the honest uncertainty and the interval should not be quoted alone.

The curve at small sizes is also a **lower bound** on what the encoder can do with that data, for a protocol reason. Every size uses a fixed epoch budget, so the number of optimiser steps grows with the data: roughly 50 steps in total at 25 documents (about 75 training windows, 10 epochs), about 190 at 100 documents, about 225 at 250, and about 2,000 at 2,270. The extended 10-epoch retraining was triggered for 9 of the 21 runs (every run with 100 documents or fewer), and in 7 of those 9 the best validation loss was still at the last epoch. Two of the six runs at 250 and 500 documents also peaked at their last epoch. In all of these runs no later epoch was ever tried, so it is unknown whether they had converged; the loss-curve figure shows each run's trajectory.

![Validation loss per epoch for every size and seed](workspace/figures/5.1a_val_loss_curves.png)

### 4.3 Which roles are learned first

![Per-role typed F1 against training size](workspace/figures/5.1a_per_role_heatmap.png)

Buying company, acquired company and generic advisor are the first roles to appear (non-zero at 50 documents, still weak), legal advisor follows at 100. **Selling company and annual revenue stay at exactly 0.0 F1 up to 250 documents** even though 141 and 41 training mentions were present at that size (seed 13), and jump to 49.0 and 60.3 at 500 documents. This is why role macro-F1 lags typed micro-F1 until 500 documents (0.255 against 0.434 at 250) and then catches up (0.622 against 0.639 at 500). At full data the best role is legal advisor (84.8), and acquired company (66.9) and selling company (67.2) are weakest.

Training mentions per role (seed 13 subsets):

| Train docs | Buying | Selling | Acquired | Legal adv. | Generic adv. | Revenue |
|---|---|---|---|---|---|---|
| 25 | 64 | 18 | 43 | 13 | 13 | 1 |
| 50 | 123 | 28 | 93 | 16 | 24 | 10 |
| 100 | 241 | 64 | 199 | 25 | 36 | 15 |
| 250 | 582 | 141 | 480 | 58 | 91 | 41 |
| 500 | 1,172 | 289 | 953 | 113 | 183 | 85 |
| 1,000 | 2,363 | 567 | 1,879 | 206 | 335 | 180 |
| 2,270 | 5,255 | 1,363 | 4,234 | 426 | 784 | 424 |

The role-level numbers at one or two zero entries are consistent with count and training-budget effects alike; this experiment cannot separate them.

### 4.4 What kinds of mistakes shrink with data

![Error mix against training size](workspace/figures/5.1a_error_mix.png)

Mean count per run over three seeds, on 4,163 gold mentions:

| Train docs | Correct | Wrong role | Boundary | Missed | Spurious |
|---|---|---|---|---|---|
| 25 | 0 | 0 | 0 | 4,163 | 0 |
| 50 | 446 | 311 | 804 | 2,601 | 1,497 |
| 100 | 1,417 | 703 | 892 | 1,150 | 1,721 |
| 250 | 1,969 | 511 | 783 | 900 | 1,694 |
| 500 | 2,961 | 198 | 440 | 564 | 1,505 |
| 1,000 | 3,075 | 119 | 333 | 636 | 1,103 |
| 2,270 | 3,165 | 95 | 324 | 579 | 1,177 |

- **Role confusion nearly disappears with data**: wrong-role errors peak at 703 (100 documents) and fall to 95 (2.3 % of gold mentions) at full data. Given an exact span, the encoder mostly gets the role right.
- **The remaining errors are about finding spans.** At full data, 76.0 % of gold mentions are exactly right, 7.8 % have a boundary error and 13.9 % are missed, and the model additionally emits 1,177 spurious mentions (28.3 % of the gold count).
- **Spurious predictions are the largest error type from 100 documents upward** (missed is larger only at 25 and 50 documents). Over-prediction is therefore not unique to prompted LLMs: a fine-tuned encoder shows it too, at a much lower rate than the few-shot LLM baseline measured elsewhere in this repository (about 0.28 spurious predictions per gold mention here, against about 2.6 for a 3B model with 5 shots in experiment 1.4).
- Time: 8 to 29 minutes per run on 2 × T4; the full-data run costs about 3 times the 500-document run for about 7 points of F1.

![Seed-to-seed variability and training time](workspace/figures/5.1a_variance_and_cost.png)

## 5. What this means for H5.1

The parent hypothesis is **not decided**, and the data here argue for care in how 5.1b tests it.

- A rough anchor only: RoBERTa at 100 documents averages 0.322 typed F1 on the full test fold, while the 5-shot Qwen2.5-3B baseline from experiment 1.4 scores 0.215 on a 100-document sample of that fold. These are different document sets, so the difference is **not** a paired comparison and is not evidence for H5.1.
- At 100 documents the encoder's three seeds range from 0.238 to 0.483. A rule of the form "RoBERTa@100 beats the LLM" can flip on the seed, so 5.1b should report all three seeds, not only the mean, and should score RoBERTa on **the same documents** as the LLM so that the comparison is paired.
- Because the small-size curve is a lower bound (4.2), a crossover found at 100 documents would be conservative towards the encoder, while a crossover not found there would not rule out one at a modest step budget.

## 6. Threats to validity

- **Fixed epochs confound data size with compute** (4.2). A step-matched control (same number of optimiser steps at every size) would separate them. It is not part of the pre-registered protocol, so if run it must be reported as an extra.
- **Convergence rule is partial.** It only covers sizes up to 100 documents and retrains once. Runs at 250 and 500 documents were not extended although two of six peaked at their last epoch.
- **Checkpoint chosen by validation loss, not F1.** At full data this selects epoch 2 of 5 while training loss keeps falling; whether F1 would be higher at a later epoch is not known.
- **Validation set is much larger than the training subsets** (755 documents against 25 to 2,270). A real low-resource user would not have this much validation data, so the small-size end is mildly optimistic.
- **Three seeds** give a rough s.d. only; it is not a confidence interval.
- **One model and one hyper-parameter setting**, tuned for the full data, none per size.
- **Pre-registration timing.** The pre-registration file is written by the notebook at the start of the run, not committed earlier, so its precedence over the results rests on the run order and not on version-control history.
- **Hardware differs from other experiments.** These runs used data-parallel training on two GPUs. The effective batch size is unchanged, but exact numerics can differ from a single-GPU run.

## 7. Files

| Path | Content |
|---|---|
| `workspace/results/5.1a_encoder_curve.csv` | the aggregated curve (table 4.1) |
| `workspace/results/5.1a_encoder_runs.csv` | one row per run (size, seed, P, R, F1, role macro-F1, best epoch, extended flag, seconds) |
| `workspace/results/5.1a_config.json` | sizes, seeds, size of the full training pool |
| `workspace/runs/roberta_n{size}_s{seed}/` | per run: `predictions.csv` (standard schema) and `meta.json` (config, loss history, GPU, ids of scored documents) |
| `workspace/figures/` | all figures, PNG and SVG |
| `workspace/prereg/5.1-encoder.md` | the pre-registration |

Downstream use: notebook 1.1 reads `5.1a_config.json` and the three full-data runs as the encoder reference; notebook 5.1b reads the whole curve for the crossover.

## 8. Reproduce

Open the notebook on a machine with one or two CUDA GPUs and the Hugging Face datasets available, set `DRY_RUN = False`, and run all cells. Finished runs are skipped on restart, so the 21 runs can be spread over several sessions. With `DRY_RUN = True` (the default in a fresh checkout) the notebook uses synthetic data and a small linear tagger to check the plumbing in minutes; those numbers mean nothing and go to `workspace_DRYRUN/`.
