# 2.1 · Detect-then-type: a tuned detector plus an LLM role classifier with NONE

**Status:** done (run 2026-12-03 on Kaggle 2 x T4; README written 2026-12-15 from the committed results files). **Verdicts:** H2.1a **UNDECIDED**, H2.1b **NOT SUPPORTED**, H2.1c descriptive.

## Abstract

Format A (the LLM lists `{text, label}` pairs) over-generates: 2.67 spurious predictions per gold mention at 5 shots (1.1, 5.1b). 2.1 asks whether splitting the job helps: a GLiNER detector proposes candidate spans, the LLM only assigns a role to each candidate or says `NONE` (Format B). The detector was tuned on a 100-document FOLD 4 dev sample, the configuration was frozen and written to `decisions/2.1_frozen.json`, and only then run once on the 100 FOLD 5 report documents. Everything uses Qwen2.5-3B-Instruct fp16, greedy, 5 shots, model-parallel on 2 x T4.

## Key findings

1. **The pipeline does not beat Format A.** Frozen arm S3 scores typed F1 0.220 against 0.216 for Format A (S0): difference +0.4 points, CI [-3.2, +3.8]. The pre-registered rule needed at least +2 points with a CI lower bound above 0, so the verdict is UNDECIDED (the point estimate is far below the rule; the CI cannot exclude +3.8).
2. **Spurious predictions fall but stay far above the target.** 1.99 per gold mention [1.72, 2.30] against the registered limit 1.3 (H2.1b NOT SUPPORTED) and Format A's 2.67 (descriptive: the interval is below 2.67).
3. **The LLM cannot say NONE.** With the gold span present among about 25 candidates per document (S5), the model still labels about half the distractors with a role (NONE rate on distractors 0.49) and typed F1 is 0.344. Giving gold spans only (S4) gives 0.810. So **47 of the 59 points between the realistic pipeline and the oracle are lost to NONE handling with perfect span recall** (S4 - S5 = +46.6 [41.2, 51.9]); 12 points are lost to missed spans (S5 - S3 = +12.4 [9.6, 15.6]).
4. S5's recall is only 0.618 although every gold span is a candidate: about 38% of gold mentions get no role or the wrong one. Not decomposed yet (see `instructions/10_todo.md`).
5. **NONE-aware shots help a little.** Showing the model detector candidates labelled `NONE` in the shots (S3) beats plain gold-only shots (S2) by +4.0 points [+0.9, +6.8] on FOLD 5 (dev: +3.5 [+0.5, +6.8]); S2 is worse than Format A (-3.6 [-7.0, -0.3]).
6. **The detector is the second bottleneck and its threshold does not matter.** Over thresholds 0.2 to 0.5 and windows of 150 and 200 words, recall is 0.53 to 0.66, span precision 0.12 to 0.14, span-F1 only 0.202 to 0.222 on dev. The frozen setting (200 words, threshold 0.3) has recall 0.606 and 23.4 candidates per document.
7. **Still below RoBERTa.** S3 minus RoBERTa (100 training documents, seed mean) = -9.6 points [-12.7, -6.1] (H2.1c, descriptive).

## Design

| Arm | What the LLM sees | Role |
|---|---|---|
| S0 | Format A, 5 shots, no cap (`llm_qwen2.5-3b_fmtA_shots5_nocap`, from 5.1b) | primary comparator |
| S1 | untuned GLiNER at 0.3 (1.4 run) | existing, not re-run |
| S2 | tuned detector, plain shots (gold spans only in the shots) | dev choice S2 vs S3 |
| **S3** | tuned detector + NONE-aware shots (`NoneAwareBank`: shot candidates come from the detector, labelled from gold by exact span, else NONE) | **frozen arm** |
| S4 | gold spans only (1.4 oracle run) | upper bound, leaks the answer |
| S5 | gold spans + tuned-detector distractors, NONE-aware shots | measures NONE handling alone |

Process: G0 long-prompt probe -> detector grid on FOLD 4 dev (GLiNER large v2.1, own process on GPU 0, labels "company" and "annual revenue amount") -> two configurations kept ((i) max recall with at most 30 candidates per document: window 150, threshold 0.2; (ii) best span-F1: window 200, threshold 0.3) -> dev LLM runs choose the configuration and S2 vs S3 -> freeze (`decisions/2.1_frozen.json`, `prereg/2.1_frozen.md`) -> FOLD 5 arms S2, S3, S5 once each. Paired document bootstrap, 1,000 resamples, seed 13; evaluator 1.0.0.

## Results (FOLD 5 sample, 100 documents, typed exact micro-F1)

| Arm | F1 [95% CI] | Precision | Recall | Spurious / gold | Parse failures | NONE rate on distractors | Candidates / doc | s / doc |
|---|---|---|---|---|---|---|---|---|
| S0 Format A | 0.216 [0.185, 0.248] | 0.141 | 0.461 | 2.67 | 5.3% | n/a | n/a | 20.8 |
| S2 tuned detector, plain shots | 0.180 [0.149, 0.208] | 0.121 | 0.352 | 2.44 | 17.4% | 0.32 | 23.2 | 60.8 |
| **S3 frozen** | 0.220 [0.187, 0.253] | 0.154 | 0.384 | 1.99 [1.72, 2.30] | 8.7% | 0.45 | 23.2 | 19.3 |
| S4 gold spans | 0.810 [0.763, 0.855] | 0.845 | 0.777 | 0.00 | 6.0% | 0.00 | 5.4 | 40.8 |
| S5 gold + distractors | 0.344 [0.308, 0.381] | 0.238 | 0.618 | 1.86 [1.60, 2.15] | 12.8% | 0.49 | 25.3 | 72.6 |

Paired contrasts, points (95% CI): S3 - S0 **+0.4 [-3.2, +3.8]**; S3 - S2 +4.0 [+0.9, +6.8]; S2 - S0 -3.6 [-7.0, -0.3]; S5 - S3 +12.4 [+9.6, +15.6]; S4 - S5 +46.6 [+41.2, +51.9]; S4 - S3 +59.0 [+53.9, +64.3]. Dev typed F1: S2 0.178, S3 0.213, S4 0.770, S5 0.292.

## Verdict

| Hypothesis | Rule | Result |
|---|---|---|
| H2.1a | S3 - S0 >= +2 points and CI lower bound > 0 | **UNDECIDED** (+0.4 [-3.2, +3.8]) |
| H2.1b | spurious per gold <= 1.3, CI upper bound < 2.67 | **NOT SUPPORTED** (1.99 [1.72, 2.30]) |
| H2.1c | descriptive | S3 - RoBERTa(n=100) = -9.6 [-12.7, -6.1] |

## What this does and does not show

- **Placement differs inside the primary contrast.** S2, S3, S5 and all dev runs ran model-parallel (`mp` tag; the data-parallel attempt crashed with `worker 0 failed` at 5-shot prompts of about 6k tokens, and the G0 probe recommended `model`). S0 ran data-parallel (5.1b) and S4 is the 1.4 run. Serving alone moves about 18% of mentions at equal F1 (F7), so the S3 - S0 difference mixes the pipeline effect with a placement effect. At 100 documents the CI is about +-3.5 points anyway.
- **Chunking is not shared.** The detector reads windows of 150 or 200 words (overlap 40); the LLM reads its usual 500-word chunks. The roadmap's "one shared chunking" item is therefore not done.
- **Some "distractors" may be right.** A distractor is any detector candidate that does not match a gold span. Company mentions the annotators left unlabelled count as spurious, so S5's NONE rate and spurious count partly measure annotation convention, not model error (cf. the propagation question of 1.4 and hypothesis 4.3).
- One 3B model, one deterministic run per arm, 5 shots. Parse failures reach 17% (S2) and 13% (S5); the cause of the 3x slower S2 and S5 runs was not investigated.
- The G0 probe result (`g0_probe.json`) was not committed (3.1 later committed its own probe, `notebooks/3_1/workspace/artifacts/g0_probe.json`).
- **Used by later experiments (2026-12-17 note):** 3.1 and 3.3 restored this folder's frozen detector (window 200, threshold 0.3) and dev ids. Their results bear on the open questions here: giving the model more context (3.1) did not reduce the abstention problem, and a predicted deal tuple as hint (3.3) removed only a few wrong-role errors (50 to 42) while spurious predictions stayed at about 870. The error anatomy suggested above is on `instructions/10_todo.md` (A0).

## Files

- Notebook: `2-1-detect-then-type.ipynb` (executed). The copy in `indev/` is the pre-run source and differs from it (`PLACEMENT`, `BLOCK_DOCS`, `RUN_PROBE`, `ALLOW_UNREGISTERED`); treat the executed copy as canonical.
- `workspace/prereg/2.1.md` (design, written before any LLM run), `2.1_frozen.md` (freeze, before the FOLD 5 runs); `workspace/decisions/2.1_frozen.json`.
- `workspace/results/`: `2.1_summary.json` (verdicts, frozen configuration, run ids), `2.1_arms.csv`, `2.1_detector_grid.csv`.
- `workspace/artifacts/`: `dev_ids.txt` (100 FOLD 4 ids), `sample_ids.txt`, `detector_cfg.json`, `detector_out.json`, raw detector windows with scores (`detector_raw_w150_o40_t0.2.json`, `..._w200_...`), `detector_worker.py`, detector logs.
- `workspace/runs/`: 8 new LLM runs (5 dev, S2, S3, S5) plus the restored S0 and S4.

## Reproduce

Kaggle GPU T4 x 2, Internet on, `HF_TOKEN`. Push `workspace/` first (the notebook clones the repo and restores 1.4 and 5.1a outputs). Set `PLACEMENT = "model"`. A real run stops after writing the freeze file until it is committed; re-clone and run again (dev runs are skipped). Measured speed in model-parallel: 19 s per document (S3) to 73 s (S5), so the three FOLD 5 arms take roughly 4 hours and the dev runs a similar amount (derived).
