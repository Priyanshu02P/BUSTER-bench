# 07 · Session log (append newest at the bottom)

## 2026-12-02: first onboarding and documentation session

- Received `26-11-18-BUSTER-bench.zip` (25.6 MB zipped, 65.7 MB unzipped, 1,050 entries incl. `.git`), HEAD `3fb4957`.
- Read: root and `indev` READMEs, hypotheses doc, all five experiment READMEs and preregs, `utils/` (config, candidates, llm, runs, evaluator, stats, data, shots), 5.1b notebook loop; ran the tests (13 passed).
- Verified the user's execution plan against the repo; all quoted figures (1.4 ceiling 0.483, 5.1a 0.32/0.71, 5.1b timings and verdict state, 1.1 confounds) matched the workspace files.
- Things found that the plan did not mention: 1.1a exists (precision ladder); executed 1.1 notebook missing; `VLLMBackend` exists but lacks AWQ; the evaluator is frozen so 4.2 needs a new module; dataset is not in the zip and HF is not reachable from the chat sandbox.
- Created `instructions/` (this folder). No experiment code was changed.
- **Next session starts at:** `05_roadmap.md` Phase 0, item 1 (5.1b completion) unless the user redirects.

<!-- Template for new entries:
## YYYY-MM-DD: <title>
- Snapshot HEAD: <hash>
- Done:
- Results (file paths):
- Verdict changes / new defects:
- Next:
-->
