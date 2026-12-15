# 03 · Findings, how far to trust them, and what NOT to claim

## Consolidated findings (strongest first)

| # | Finding | Evidence | Confidence |
|---|---|---|---|
| F1 | RoBERTa (full data) beats every tested few-shot Qwen by 43-46 points typed F1 on the same 100 docs | 1.1; CIs exclude 0 | **High** for "gap is large". Not a statement about all LLMs: one family, one prompt, capped/quantised runs |
| F2 | The LLM problem is **precision**: 1.7-3.1 spurious predictions per gold mention (RoBERTa 0.3); precision flat at 0.12-0.16 across size and shots | 1.1, 5.1b | High |
| F3 | A perfect LLM under Format A is capped at **0.483** on full FOLD_5; loss is occurrence expansion (8,754 spurious), not role conflicts (18 wrong-role) | 1.4 oracle on 754 docs | High (depends on propagation convention; check vs annotation guidelines) |
| F4 | Mention-level Format B does not help once spans come from a real detector (-3.5 points [-6.6,-0.4]); GLiNER@0.3 finds only 61.8% of gold spans | 1.4, 100 docs, one 3B | Medium (detector untuned; one model) |
| F5 | Given the right span, role assignment is largely solved (untyped 0.958 with gold spans, 3B) | 1.4 | Medium (gold spans leak) |
| F6 | More shots buy recall not precision; only 0->1 shot (+7.1) is clearly above noise | 5.1b | Medium (3B only; 10/20 shots missing) |
| F7 | F1 hides prediction churn: same model, different dtype/batch/prompt length -> only 34% of mentions identical at equal F1; 4-bit -> 25-44% identical | 1.1a, 5.1b | High |
| F8 | RoBERTa learning curve: 0.32 @100 docs, 0.64 @500, 0.71 @2,270; flat after 1,000; SELLING and REVENUE learned only at >= 500 | 5.1a, full fold, 3 seeds | High for shape; small end is a lower bound |
| F9 | Crossover with the 5-shot 3B at roughly 50-100 train docs, **seed-dependent** (1 of 3 seeds significant at 100) | 5.1b | Low-Medium |
| F10 | LLM competitive only on LEGAL advisor (F1 67 vs RoBERTa 65; 14B 88.9) | 1.1, 5.1b; 13 mentions | Low (tiny cell) |
| F11 | Quantisation lengthens outputs and raises parse failures (3B: 1.6% -> 7-16%) | 1.1a | Medium |
| F12 | vLLM has not produced any result: both vLLM arms of 1.3 failed (`1.3_summary.json`: "data-parallel worker 0 failed", empty message). 1.3's verdict (NOT SUPPORTED; ratio 1,672x before, 928x after against GPU RoBERTa; HF batched gave only a 1.8x shrink) is therefore HF-only, with **one timing repeat** | `notebooks/1_3/workspace/results/1.3_summary.json` | Medium for "HF batching alone does not close the gap"; **Low** for any statement about vLLM or prefix caching. **The cause of both vLLM failures is known, see F16** |
| F13 | The LoRA code (1.2) has never run on a GPU: module docstrings say UNTESTED, `notebooks/1_2/` holds two unexecuted notebooks, and all seven OOM attempts failed before the first optimizer step | `lora.py`, `lora_worker.py`, user's Kaggle logs 2026-12-02 | High that no LoRA result exists; the cause of the OOMs is **not established** (see below) |
| F14 | The typed `unique` protocol compares, per (document, role), the SET of normalised strings; offsets and repeats are ignored (`evaluator._cell_counts`). So Format A's copy-to-every-occurrence step costs nothing under it, and Format A LLMs should rank higher against token-level systems under `unique` than under `exact`. **Now measured (4.1, F17):** the Format A oracle scores 0.483 exact but 0.996 unique on full FOLD_5, and Format A LLMs do move up under `unique` | `utils/evaluator.py`; `notebooks/4_1/workspace/results/4.1_summary.json`, `notebooks/4_2/workspace/results/4.2_summary.json` | High |
| F15 | Run folders are duplicated across workspaces but are **true copies**: `1_3/.../_t14` differs from the other three copies only by CRLF line endings (1,765 CRs, rows identical); `1_3` and `5_1b` `..._nocap` have identical rows and the same 2,078 s wall clock. **15 distinct LLM run names exist; the docs' 14 predates 1.3, whose `..._nocap_hf_batched` is the 15th.** Empty RoBERTa runs: `n25` x3 **and `n50_s21`** (64-byte files). Near-duplicates that are not copies: `..._t14` vs `..._nocap` share 80.2% of mention keys, `..._nocap_hf_batched` 95.6% | md5 and row comparison of `predictions.csv` and `meta.json` across `notebooks/*/workspace/runs`, 2026-12-03 | High |
| F17 | **The protocol reverses LLM-vs-encoder orders (H4.1a supported).** Panel S (11 systems, 100 docs): 20 of 165 typed contrasts are BH-significant reversals, 18 of them LLM (16 Format A, 2 Format B) vs RoBERTa trained on 50-250 docs, 19 of 20 involving `unique`. Kendall tau-b exact-unique 0.64 [0.45, 0.75]; within RoBERTa (Panel R, full fold) 0.91-0.97. Negative controls (same system served differently) give 0 reversals. 17 of 19 `unique` reversals survive stricter normalisation | `notebooks/4_1/workspace/results/4.1_summary.json`, `4.1_panelS_familyT_contrasts.csv` | **High** that reversals exist for these pairs; Medium for generality (no full-data RoBERTa in Panel S, confounded 1.1 runs used as systems, placeholder normalisation) |
| F18 | **D1 (deal slot F1) ranks like typed `unique`, not like exact.** tau-b D1-unique 0.89, D1-exact 0.60; 9 tier-(ii) reversals vs exact, only 2 vs unique (both with the 3B 1-shot run). Format A oracle D1 = 0.994 | `notebooks/4_2/workspace/results/4.2_summary.json` | Medium-High for "mostly re-expresses unique"; **Low** for the incremental claim over unique (2 contrasts, alias merge not spot-checked) |
| F19 | Strict deal tuples are rare for every system: D2 0.02-0.33 on 100 docs (14B NF4 best, RoBERTa-n250 0.29); on the ~12 docs with all three slots filled RoBERTa (50-250 docs) gets none right | 4.2 `H4.2b` | Low-Medium (small n; RoBERTa only at small sizes) |
| F16 | **vLLM failed for a known reason**: `AssertionError: daemonic processes are not allowed to have children` at `multiprocessing/process.py` `start()`, reached from `VLLMBackend.__init__` inside `llm._dp_worker`. vLLM starts its engine core as a child process and the data-parallel worker is a daemonic process. Both 1.3 arms (`vllm_nocache`, `vllm_cache`) failed at replica 0 within 25 s of each other with the identical traceback. The "empty message" in `1.3_summary.json` is only because the summary kept the first line of the exception. So 1.3 says nothing about vLLM speed, only that this launch path cannot work | `notebooks/1_3/workspace/artifacts/serving_logs/20261202-103955_data_load_other.log` and `..._104020_...` (identical, 84 lines) | High for the cause; **no** evidence about vLLM performance |
| F20 | **The LLM cannot abstain.** With every gold span present among about 25 detector candidates per document and NONE-aware 5-shot prompts (S5), typed F1 is 0.344 against 0.810 with gold spans alone (S4); only 49% of distractors get NONE. 46.6 of the 59 points between the realistic pipeline and the oracle are this NONE cost, 12.4 are missed spans | 2.1 `2.1_summary.json`, `2.1_arms.csv`; 100 docs, one 3B | Medium (some distractors may be true but unannotated mentions; S5 recall is 0.618, not 1) |
| F21 | Detect-then-type equals Format A: S3 0.220 vs 0.216, +0.4 [-3.2, +3.8]; spurious per gold 1.99 vs 2.67 (limit 1.3 missed) | 2.1 | Low-Medium (placement differs between the arms; detector windows 150-200 words vs LLM chunks 500) |
| F22 | GLiNER large v2.1 with labels "company" and "annual revenue amount" is flat over thresholds 0.2-0.5 and windows 150/200: span-F1 0.202-0.222, recall 0.53-0.66, precision 0.12-0.14 (dev). Threshold tuning is not where a gain would come from | 2.1 `2.1_detector_grid.csv`, 100 FOLD 4 docs | Medium-High for "flat"; per-class thresholds and fine-tuning (2.2) untested |
| F23 | Data-parallel serving of 5-shot prompts of about 6k tokens crashed on 2 x T4 (`worker 0 failed`); model-parallel worked at 19-73 s per document. 5.1b's 10-shot failure has the same message `[D]` | 2.1 notebook configuration comment and summary (`placement: model`); 5.1b | Medium that DP fails there; the cause (memory or not) is unverified because no traceback was kept |

## Claims you must NOT make (traps already found)

1. **"5-shot" for any 1.1 or 1.1a run.** They held ~2 examples. Only 1.4 (`..._t14`, bf16, batch 4) and 5.1b (`..._nocap`) are real 5-shot.
2. **"Bigger models are better/worse because of size"** from 1.1: 7B and 14B are NF4, the 3B is fp16. Fix is the redo in roadmap 1.1.
3. **"LLM saturates by 5 shots"** or **"H5.1 supported"**: undecided; saturation check is buggy.
4. **"RoBERTa needs 100 documents"**: say "between 50 and 100, seed-dependent". Also RoBERTa@100 uses a 755-doc validation set and ~90,000 labelled words vs ~2,400 in five shots; the axes are not equivalent.
5. **Mixing the two RoBERTa references.** Full fold (754 docs): 0.709. 100-doc sample: 0.680. LLM runs are only comparable with the 100-doc number (paired).
6. **Interpreting differences of a few points at 100 docs.** CI about ±3 points; step CIs about ±3.2; per-role cells (13 legal, 24 other-advisor, 31 revenue mentions) are noise.
7. **"The output format does not matter."** Only that mention-level B with *this* detector did not beat A. The 0.483 ceiling still means Format A cannot compete with an encoder on this metric.
8. **"Quantisation barely matters"** from F1 alone (F7).
9. **Citing the paper's numbers (554x cost, 12,117 spurious, 7.8-pt H1 margin) as repo-verified.** Paper is not in the zip.
10. **"3B is too big to fine-tune on 2 x T4"** from the 2026-12-02 OOMs. The arithmetic (`08_spec_1.2_lora.md` 2.2) says NF4 at micro-batch 1 needs about 7-8 GiB of 14.5 and fp16 at micro-batch 1 about 10.5-11.5 GiB. Only fp16 at micro-batch 2 should genuinely not fit. The cause (occupied GPU, different code, a larger real peak) is unproven until the full OOM message is read.
11. **Any 1.2 number before gate G0 and G1 in `08_spec_1.2_lora.md` pass.** Format C round-trip ceiling is unmeasured.
12. **"The LoRA model that was evaluated is the model that was trained"** when the adapter was trained on an NF4 base and merged into fp16 (`lora.py` docstring). Measure the validation-loss gap first.
13. **"Protocol X reorders systems A and B"** from point estimates. With 11 systems some swap is certain from noise alone. Only a BH-adjusted bootstrap contrast (spec 09, tier ii) supports it, and only for that pair and those protocols. "Kendall tau below 1" is not evidence.
14. **Counting copies or serving variants as independent systems** (`_t14`, `_hf_batched`, the `p-*` precision arms, the same run id in up to four workspaces). They inflate rank agreement (F15).
15. **"Deal-level" for the 4.2 metrics without the pooling caveat.** BUSTER labels mention roles, not buyer-target links, so a deal object pools a document's mentions; a two-deal document cannot be checked pair by pair.
16. **"vLLM is slower / does not help / failed on T4"** from 1.3. It never started: the data-parallel worker is daemonic (F16). There is no vLLM measurement in the repo.
17. **"LLMs beat RoBERTa under `unique`" without the panel caveat.** 4.1's encoders are RoBERTa at 50, 100 and 250 documents; full-data RoBERTa (0.680 exact on the sample) was excluded by the 0.10-0.50 inclusion rule and appears only in Panel F, where no contrast was tested.
18. **"The deal metric adds new information" (4.2) as a headline.** It mostly agrees with typed `unique` (F18); the incremental claim rests on 2 contrasts and an alias merge whose false-merge rate is unmeasured (G1 pending).
19. **Any H4.2c (human preference) result.** The 60-case sheet exists; no answers were given.

20. **"Detect-then-type does not help" as a general statement.** It is one 3B model, one run per arm, 100 documents, an untuned label set, and a primary contrast that mixes placements. Say "no gain over Format A in this set-up (+0.4 points, CI +-3.5)".
21. **"LLMs cannot assign roles"** or **"role assignment is solved"** from 2.1. With gold spans 0.81 typed F1 (S4, leaks the span); with distractors 0.34. The weak step is abstaining on candidates.
22. **S5 as a "perfect-recall" system.** Every gold span is a candidate, but recall is 0.618: the span is present, not the role.
23. **3.1 or 3.3 results.** Notebooks are written and unexecuted; the spec they cite is missing (see `11_spec_3.1_3.3_reconstructed.md`).

## Known defects and loose ends (fix list)

| Item | Where | Fix |
|---|---|---|
| Saturation default returns last level run | `5.1b` notebook, `sat = next((...), KS[-1])` | return `None`/"undecided" (`supported: null`) when the grid is incomplete or no step < 1 pt |
| Verdict inconsistency ("SUPPORTED (INCOMPLETE)" printed, `supported:false` in JSON) | 5.1b | use three-valued verdict |
| 10-shot failure cause unknown | `str(e).splitlines()[0]` kept only the header; worker traceback lost. `llm.is_oom` searches `type + full str(e)` for "out of memory" and did **not** fire, so do not assume OOM. Failure came within ~1 min of starting the level | rerun one chunk at 10 shots, print the whole traceback. Also check whether backend/GPU memory carried over from earlier levels |
| RoBERTa int8 arm crashed (`cublasLt ran into an error!`) | 1.1a | different bitsandbytes version, or drop the arm and say so |
| 1.1 and 1.1a pre-reg tolerances below CI width | 1.1a TOL 0.005; 1.1 rule (a) with no tolerance | set tolerance >= bootstrap CI half-width (lesson in README) |
| 5.1a prereg written at run time, not committed beforehand | 5.1a | commit prereg before running new experiments |
| Executed 1.1 notebook absent | `notebooks/1_1/` | copy from the Kaggle session |
| H3 rule and H1 margin wording (paper) | hypotheses doc, "Fix these first" | restrict H3 to typed scoring or report "supported for untyped, not typed"; report H1 as "7.8 pts, CI [5.4, 10.0]" |
| GLiNER-vs-LLM confound: chunk 200 vs 500 words, shots 5 vs 3 | paper comparison | share one chunking in 2.1 |
| `unique` protocol normalisation is a placeholder | `evaluator.default_normalise` | swap in the paper's normalisation before reporting unique-entity scores |
| 7-mention discrepancy in FOLD_4 (4.3) | `data.get_splits` warning text | trace when running 4.3 |
| LoRA smoke test does not cover the worst case | `lora_worker.py` | probe runs on the longest of the 96 smoke examples (data cut before the probe); `evaluate()` uses batches of 2 whatever the micro-batch and is not probed, so an OOM can appear at the first epoch end | probe the longest of the full set and of the validation set; evaluation micro-batch = training micro-batch (spec C3) |
| OOM evidence is destroyed | `lora.py`, `lora_worker.py` | `oom.json` holds 500 characters and is deleted at the start of every attempt; the log line has no PyTorch message ("tried to allocate", "other processes") | spec C1 |
| **Probe ran in eval mode (FIXED 2026-12-02, unverified on GPU)** | `lora_worker.py` | `from_pretrained` gives an eval-mode model; HF skips gradient checkpointing in eval mode (checked: 0 vs 2 checkpoint calls); the probe ran before `model.train()`, so it OOMed on memory training never uses. Plausible root cause of all seven OOMs | `model.train()` before the probe; regression test `test_lora_loss.py` |
| Attempts launch back to back with no GPU check | `lora.py` | attempts 18-20 s apart; notebook kernel memory and leftover children are not checked | spec C5 |
| Logged runs are not reproducible from the repo | Kaggle logs vs HEAD `a5e7890` | 7.4 M trainable parameters = attention-only r16 (derived); HEAD hard-codes all seven projections (29.9 M); `max_len` 2048 vs default 2560; the "fix: OOM peft patches" commit was reverted | make `target_modules` a config field, record commit and package versions in `done.json` (spec C4); print the commit on Kaggle (the clone cell does not refresh an existing `buster_lib/`) |
| 11:39 failure undiagnosed | Kaggle, exit code 1 on both ranks | no out-of-memory text; the launcher raises `TrainingError` with a log tail only for non-OOM failures | send `error_rank0.txt` or the `TrainingError` text |
| `LLM.max_new_tokens = 768` is project-wide | `config.py` | truncates Format C (0.55-1.0 k tokens per chunk) | pass `merged_spec`'s 2048 and check `share_at_cap` |
| ~~Docs one snapshot behind the code~~ | `instructions/` | **resolved 2026-12-03**: docs bumped to `20f68ee` | |
| vLLM data-parallel workers are daemonic (cause of both 1.3 vLLM failures, F16) | `llm._dp_worker` / `HFDataParallelBackend` process creation; traceback in `1_3/.../serving_logs` | non-daemonic workers, or one vLLM process per GPU with `CUDA_VISIBLE_DEVICES`; keep the whole exception text, not `splitlines()[0]` (spec 09 K8) |
| **Correction to the `unique` normalisation row above:** no edit of the frozen evaluator is needed | `evaluator.per_doc_counts(..., normalise=callable)` and `score(..., normalise=)` already accept one | pass the paper's function as `normalise=`; leave `default_normalise` alone |
| `stats.paired_diff` and `replicate_metric` never check that two count arrays cover the same documents | `utils/stats.py` takes bare arrays | **handled for 4.1/4.2 (2026-12-03):** `rank_stability.ScoredSystem` carries the document-id tuple and every contrast / tau / table asserts equality. Other notebooks calling `stats` directly are still unchecked |
| LLM `predictions.csv` omit documents with no predictions (96-98 of 100 rows-bearing documents) | every LLM run folder | take coverage from `meta.json -> doc_ids_covered`; a per-document metric must score absent documents as empty, as `per_doc_counts` does |
| `notebooks/1_3/workspace` files have CRLF line endings (`sample_ids.txt`, `predictions.csv`, serving logs); other workspaces do not | git checkout on Windows | read with `.split()` or pandas, never compare bytes or md5 across copies. `data.sample_docs` strips each line and `runs.load_run` uses pandas, so both are CRLF-safe (verified 2026-12-03) |
| DP-to-MP OOM fallback has never fired in a committed run: `oom_backoffs` is 0 in every inspected `meta.json`; 1.1 placed 3B in `data_parallel:2x` (peak 5.75 GiB) and 7B/14B NF4 in `model_parallel:balanced` (peaks 5.1-5.6 and 8.3-9.2 GiB) by configuration | `meta.json -> serving` of the 1.1 runs | treat the fallback as untested until an induced OOM exercises it; `llm.is_oom` already missed the 5.1b 10-shot failure |
| ~~Run counts in the docs one snapshot old~~ | `02_experiment_log.md` | **resolved 2026-12-03**: 15 distinct LLM runs; `roberta_n50_s21` empty too (see F15) | |
| ~~4.x notebooks point at a deleted folder~~ | `notebooks/4_1/...ipynb`, `notebooks/4_2/4.2_deal_metric.ipynb` | **fixed 2026-12-03**: the six `notebooks/4_1_4_2/` paths in each notebook now point at `notebooks/4_1/` or `notebooks/4_2/`; the 4.2 file lost its double `.ipynb` extension. Preflight on the repo finds all 69 files for both. Not re-run end to end (needs the HF dataset); the committed outputs still show the old paths | re-run on the next 4.2 pass and check the summaries are unchanged |
| Prereg 4.1/4.2 still says "Status: DRAFT" | `notebooks/4_1/workspace/prereg/4.1-4.2.md` (copy in `4_2`) | it was committed (`eeed479`) before the run, which is what counts; the label was never flipped | change the status line to "committed `eeed479`, run 2026-12-03" in a logged revision |
| G1 alias spot check not done | `notebooks/4_2/workspace/artifacts/4.2_g1_merge_spotcheck.csv` (50 rows, `false_merge` empty) | the alias merge is kept provisionally; if false merges >= 2%, re-run 4.2 with `alias=False` | fill the column, re-run 4.2 |
| H4.2c not run | `notebooks/4_2/workspace/artifacts/4.2c_answers.csv` (60 rows, `answer` empty) | | rate the sheet blind, re-run 4.2 |
| `g0_probe.json` of 2.1 not committed | `notebooks/2_1/workspace/artifacts/` has no `g0_probe.json` though the notebook skipped the probe on the strength of it | re-run the probe in 3.1 (`RUN_PROBE = True`) and commit the file |
| `indev/2_1_detect_then_type.ipynb` is the pre-run source | differs from the executed copy (`PLACEMENT`, `BLOCK_DOCS`, `RUN_PROBE`, `ALLOW_UNREGISTERED`) | delete it or label it; the executed `notebooks/2_1` copy is canonical |
| Spec cited by 2.1, 3.1, 3.3 is missing | `instructions/09_spec_2.1_3.1_3.3.md` (number 09 is taken) | restore the original, or use `11_spec_3.1_3.3_reconstructed.md` |
| 2.1 primary contrast crosses placement | S3, S2, S5 model-parallel; S0 data-parallel (5.1b) | rerun S0 model-parallel (about 35 min) or report the placement caveat next to F21 |
| Detector and LLM do not share a chunking | 2.1: windows 150/200 words, LLM chunks 500 | the roadmap item "shared chunking" is still open |
| `NoneAwareBank`, `probe_long_prompts`, `require_free_gpus` are copied into three notebooks | 2.1, 3.1, 3.3 | move to `utils/`; not verified that the copies match |
| 5.1b 10/20-shot failure probably the same data-parallel crash `[D]` | same error text as 2.1's DP crash | rerun with `PLACEMENT = "model"` and print the whole traceback if it fails again |
| 3.1 and 3.3 ship with `PLACEMENT = "auto"` | `indev/3_1...`, `indev/3_3...` | set `"model"` (2.1 evidence) |
| Root README links `docs/05_review_prep_notes.md` | file not in the zip (described as private) | remove the link or add the file |
| The 2026-12-15 zip has no `.git` | cannot verify HEAD against `a274ca0` | state the commit when you next upload |

## Lessons the project already wrote down (keep applying)

1. At 100 docs the CI is ±3 points: do not interpret differences of a few points.
2. Pre-registered tolerances must be larger than the CI of the data they apply to.
3. Report mention agreement next to F1; F1 hides churn.
4. Audit effective settings (`shots_kept_hist`, output-cap share, parse failures) before naming a run.
5. Give all seeds, not only the mean, when a rule can flip on a seed.
6. Small-size RoBERTa numbers are a lower bound (fixed epochs).
7. A rank statistic over systems is only as independent as the systems: collapse copies, serving variants and seeds of one configuration before computing it (2026-12-03, spec 09).
8. Name the protocol next to every LLM-vs-encoder number: `exact` and `unique` can give opposite orders for the same pair (4.1).
