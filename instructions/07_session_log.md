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

<!-- Template for new entries:
## YYYY-MM-DD: <title>
- Snapshot HEAD: <hash>
- Done:
- Results (file paths):
- Verdict changes / new defects:
- Next:
-->
