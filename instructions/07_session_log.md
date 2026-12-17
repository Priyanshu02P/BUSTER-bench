# 07 · Session log (append newest at the bottom)

## 2026-12-02: first onboarding and documentation session

- Received `26-11-18-BUSTER-bench.zip` (25.6 MB zipped, 65.7 MB unzipped, 1,050 entries incl. `.git`), HEAD `3fb4957`.
- Read: root and `indev` READMEs, hypotheses doc, all five experiment READMEs and preregs, `utils/` (config, candidates, llm, runs, evaluator, stats, data, shots), 5.1b notebook loop; ran the tests (13 passed).
- Verified the user's execution plan against the repo; all quoted figures (1.4 ceiling 0.483, 5.1a 0.32/0.71, 5.1b timings and verdict state, 1.1 confounds) matched the workspace files.
- Things found that the plan did not mention: 1.1a exists (precision ladder); executed 1.1 notebook missing; `VLLMBackend` exists but lacks AWQ; the evaluator is frozen so 4.2 needs a new module; dataset is not in the zip and HF is not reachable from the chat sandbox.
- Created `instructions/` (this folder). No experiment code was changed.
- **Next session starts at:** `05_roadmap.md` Phase 0, item 1 (5.1b completion) unless the user redirects.

## 2026-12-03: 4.1 / 4.2 implemented (spec 09)
- Snapshot HEAD: `45b0c17`; changes uncommitted at the end of the session.
- Done: K1 `utils/deal_metric.py`, K2 `utils/rank_stability.py`, each with tests (17 new, all pass). Frozen panel file and DRAFT prereg in `notebooks/4_1_4_2/workspace/prereg/` (decisions 1-5 = spec defaults). Notebooks `notebooks/4_1_4_2/4.1_rank_stability.ipynb` and `4.2_deal_metric.ipynb`: they run straight through with no on/off flags. A preflight lists every missing file before any slow step; G0 regresses every committed F1 and is fatal for Panels S/F. Spec 09 got a section 0a with implementation status and the deviations decided while coding. Docs 00, 03, 04 and 05 updated.
- Verified: notebooks executed end to end locally (nbclient, about 105 s and 60 s) on a FAKE FOLD_5 built around real run offsets. G1 spot-check, rating-sheet and H4.2c analysis paths were exercised with filled dummy files. No real 4.1/4.2 number exists. Preflight on the real repo: all 69 required files present. All committed reference values resolve.
- Not done: K8 (vLLM daemonic workers), outside 4.1/4.2. Pre-existing failure `test_lora.py::test_host_oom_kill_counts_as_oom` (fails on the untouched HEAD too, Windows).
- Next: review and commit the prereg (G4), push, then run 4.1 and 4.2 on a Kaggle CPU session. Then fill `4.2_g1_merge_spotcheck.csv` and, if G5 passes, the H4.2c answers.

## 2026-12-03 (later): 4.1 / 4.2 run on real data; docs updated
- Snapshot HEAD: `20f68ee`.
- Commits since the last entry: `eeed479` (4.1/4.2 implementation and prereg, committed before the run), `f7474e3` (notebooks executed, moved from `notebooks/4_1_4_2/` to `notebooks/4_1/` and `notebooks/4_2/`, 4.2 workspace), `20f68ee` (4.1 workspace).
- Results: `notebooks/4_1/workspace/results/4.1_summary.json`, `notebooks/4_2/workspace/results/4.2_summary.json`. Gates G0 and G3 passed in both; G5 passed (917 cases).
- Verdict changes: H4.1a SUPPORTED (20 tier-(ii) reversals of 165, 19 involve `unique`, 18 cross-family). H4.2a SUPPORTED vs exact (9) and vs unique (2). H4.2c NOT RUN. G1 alias spot check pending. New findings F17-F19 in `03_findings_and_trust.md`.
- New defects: both 4.x notebooks still hard-coded `notebooks/4_1_4_2/workspace/`; 4.2 notebook named `.ipynb.ipynb`; prereg status line still says DRAFT.
- Fixed afterwards in the same session: the six old paths in each notebook now point at `notebooks/4_1/` or `notebooks/4_2/` (source cells only, outputs untouched); `4.2_deal_metric.ipynb.ipynb` renamed to `4.2_deal_metric.ipynb`. Checked: every repo path the notebooks name exists, and `rank_stability.preflight` finds all 69 files for both prereg copies. Not re-run end to end (needs the HF dataset). Prereg DRAFT label left as is.
- Docs updated: root `README.md` (1.3, 4.1, 4.2 rows and findings 10-11), `00`, `02` (new 1.3, 4.1, 4.2 sections), `03`, `04`, `05`, `09` (status). No code or notebook changed.
- Next: fill `4.2_g1_merge_spotcheck.csv` and `4.2c_answers.csv` and re-run 4.2; then back to `05_roadmap.md` Phase 0 item 1 (5.1b) or K8 (vLLM).

## 2026-12-03 (later): hypothesis READMEs and to-do list
- Snapshot HEAD: `a274ca0` (docs and path fix of the previous entry, committed by the user); this entry uncommitted.
- Done: hypothesis documents `notebooks/1_3/README.md`, `notebooks/4_1/README.md`, `notebooks/4_2/README.md` in the format of the existing ones (abstract, key findings, design, results, verdict, limitations, files, reproduce), written from the committed results files. New `instructions/10_todo.md` (manual work, re-runs incl. the 1.1 redo and 5.1b, code fixes, new experiments, writing), linked from the root README, `00`, `05`.
- Correction: of the 18 cross-family 4.1 reversals, 16 are Format A and 2 Format B (GLiNER); earlier wording said all 18 were Format A (fixed in README, `02`, `03`).
- Next: section A of `10_todo.md`.

## 2026-12-03 (later): plain-language guides in `docs/`
- Added `docs/01_research_summary.md`, `02_methods_and_results.md`, `03_technologies.md`, `04_reviewer_questions.md` (58 questions with reviewer-facing answers and a quick index).Linked from the root README. Numbers taken from committed results; the compute total in 04 (E3) is an estimate.
- Next: section A of `10_todo.md`.

## 2026-12-15: documentation sync after 2.1; next-run recommendation
- Snapshot: `BUSTER-bench-main__1_.zip` (no `.git`, so HEAD cannot be compared with `a274ca0`; the delta was found by content) plus `indev.zip`.
- Found: **2.1 had been run** (2026-12-03; `notebooks/2_1`, executed, results and runs committed) while the root README, `02`, `05`, `10` still called it not run. `notebooks/2_1/README.md` did not exist. 3.1 and 3.3 exist only as unexecuted notebooks in `indev/` and cite a spec (`09_spec_2.1_3.1_3.3.md`) that is not in the repo. 4.2's manual files (G1 spot check, H4.2c answers) are still empty; `notebooks/1_1` still has no executed notebook.
- Results: H2.1a undecided (+0.4 [-3.2, +3.8]), H2.1b not supported (1.99 spurious per gold), H2.1c -9.6 points to RoBERTa(n=100). Main finding: NONE handling costs 46.6 points even with every gold span present (F20); detector grid is flat (F22).
- Done: new `notebooks/2_1/README.md`; new `instructions/11_spec_3.1_3.3_reconstructed.md`; updated root `README.md`, `indev/README.md`, `docs/02_methods_and_results.md`, and `instructions/` 00, 02, 03 (F20-F23, claims 20-23, new defects), 04 (facts dug, recommended code changes), 05 (statuses, gate, next run), 10. No source code, notebook or result file was changed.
- Not followed: `indev/instruction.txt` is a note inside the uploaded archive (Kaggle T4 x 2, data-parallel then model-parallel, serial loading, do not touch source, spec first); it was not treated as an instruction. What it describes already matches the serving ladder in the notebooks, which the docs now record.
- Next: `notebooks/1_2/1.2_lora_g0_smoke.ipynb`, then 3.1 (see `05_roadmap.md`, "Recommended next run").

## 2026-12-17: sync after 1.2 (attempted), 3.1 and 3.3 (run); notebook READMEs; to-do rewrite
- Snapshot: `BUSTER-bench-main__2__1.zip` (no `.git`, HEAD unverified; `indev/` is no longer in the zip). The delta was found by content. Kaggle clones seen in the executed notebooks: 1.2 `cecf5f1` (pinned in the notebook), 3.1 `1135015`, 3.3 `f3c86de`. Tests on Linux: `67 passed, 1 skipped` (the Windows-only failure does not appear).
- Found: **1.2 was executed on 2026-12-15** (first GPU run of the LoRA code): Format C round-trip ceiling 1.000, 6-step smoke test passed only on the last fallback rung (model-parallel micro-batch 1), full training OOMed in all four attempts; model is **Qwen2.5-1.5B**, not the 3B of spec 08. **3.1 ran 2026-12-15 (exploratory, NF4, `ALLOW_UNREGISTERED=True`) and 3.3 ran 2026-12-16 (fp16, data-parallel)**; both are executed notebooks in `notebooks/` with results, runs, figures. `1.2_lora_g0_smoke.ipynb` no longer exists (the smoke test is section 5.1 of `1.2_lora_vs_roberta.ipynb`). 1.1 still has no executed notebook.
- Results: H3.1a NOT SUPPORTED (oracle -3.3 [-7.7, +1.1]; realistic -2.2 [-4.1, -0.4]), H3.1b NOT SUPPORTED, H3.1c UNDECIDED; H3.3a SUPPORTED, marginal (+2.8 [+0.0, +5.9]), H3.3b SUPPORTED (pass-1 tuple F1 0.591), kill-switch passed (+6.7 [+2.3, +11.1]); retro check: Format A tuple F1 0.512 vs RoBERTa n=100 0.370 (+14.2 [+8.2, +20.5]). H1.2: no result.
- New findings F24-F27 and F13 revised in `03_findings_and_trust.md`; claims 23-28; new defects (1.2 pinned to a stale commit, vacuous 1.2 length gate from `BatchEncoding` length, two deal-tuple metrics, unrounded CIs not saved, misleading `ctx_winner` and "within 3 points" message, 3.1 not pre-registered).
- Derived, not stated in any file: the 1.2 OOM allocation (1.44 GiB) equals fp32 logits of the longest training sequence (2,549 x 151,936 x 4 B); the 6.5-point fp16 vs NF4 gap on identical 3.1/3.3 prompts (unpaired CIs; paired check is a CPU to-do).
- Done: new `notebooks/1_2/README.md`, `notebooks/3_1/README.md`, `notebooks/3_3/README.md`; updated `00`, `01`, `02`, `03`, `04`, `05`, `06`, `08` (status), `10` (rewritten), `11` (executed section), root `README.md`, `docs/01`-`04`, `notebooks/2_1/README.md` (pointer). No source code, notebook or result file was changed.
- Next: section A0 of `10_todo.md` (CPU), then B1 (1.2 on current code).

<!-- Template for new entries:
## YYYY-MM-DD: <title>
- Snapshot HEAD: <hash>
- Done:
- Results (file paths):
- Verdict changes / new defects:
- Next:
-->
