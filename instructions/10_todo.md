# 10 · To-do list: work still to be done

Last updated 2026-12-15 (zip without `.git`; last verified HEAD `a274ca0`). Tick an item (`[x]`) when it is done and add the date and commit; move new items in from `03_findings_and_trust.md` (fix list) and `05_roadmap.md`. Kinds: **GPU** = Kaggle 2 × T4 run, **CPU** = re-scoring or code, **manual** = your own judgement, no code.

**Recommended order (2026-12-15):** (1) `notebooks/1_2/1.2_lora_g0_smoke.ipynb`, (2) 3.1 realistic arm first, (3) the CPU item "2.1 error anatomy" at any time, (4) manual items of section A whenever you have an hour. Blocked on code: 1.1 redo, 1.3 vLLM.

## A0. New CPU work (no GPU, from 2.1)

- [ ] **2.1 error anatomy on saved runs.** From `notebooks/2_1/workspace/runs/*s5*` and `*s3*`: (a) where the 38% of gold mentions that S5 misses go (labelled NONE, wrong role, parse failure, unserved); (b) of the distractors the model labelled with a role, how many are real company mentions the annotators left unlabelled vs non-entities (sample 50 by hand); (c) NONE rate by role. Decides whether F20 is a model failure or an annotation-convention effect. *Done when* a table is added to `notebooks/2_1/README.md` and F20's confidence is updated.
- [ ] **Placement-matched S0.** Re-run S0 (Format A, 5 shots, nocap) model-parallel, or report the placement caveat next to every S3 - S0 number (about 35 min GPU).

## A. Manual work (no GPU, can start now)

- [ ] **4.2 G1 alias spot check.** Fill `false_merge` (1 = wrong merge, 0 = fine) for the 50 rows of `notebooks/4_2/workspace/artifacts/4.2_g1_merge_spotcheck.csv`; commit. Decides whether the alias merge stays (rule: false merges < 2%). *Done when* the column is full and 4.2 is re-run.
- [ ] **4.2 H4.2c human rating.** Open `notebooks/4_2/workspace/artifacts/4.2c_rating_sheet.html` and answer the 60 cases with `left`, `right` or `tie` in `4.2c_answers.csv` (column `answer`). Do not open `4.2c_key.csv` first. A second rater on 20 cases if possible. *Done when* the answers are committed and 4.2 is re-run.
- [ ] **Re-run 4.2 (CPU)** after the two items above; check G0 still passes and the H4.2a numbers are unchanged; update `notebooks/4_2/README.md`, `02_experiment_log.md` (4.2), `03_findings_and_trust.md` (F18).
- [ ] **Prereg 4.1/4.2 status line.** `notebooks/{4_1,4_2}/workspace/prereg/4.1-4.2.md` still says "Status: DRAFT" though it was committed in `eeed479` before the run. Add a logged revision: "committed `eeed479`, run 2026-12-03", same text in both copies.
- [ ] **Check the paper's definitions.** The 554x cost ratio (`cost.PAPER_RATIO_DEFINITION`), the paper's `unique` normalisation rule, and the annotation convention for repeated mentions (decides whether the 0.483 propagation ceiling is "real").
- [ ] **Recover the executed 1.1 notebook** from the Kaggle session and commit it next to `notebooks/1_1/README.md` (only the unexecuted source exists, in `indev/`).

## B. Re-runs (Kaggle 2 × T4 unless marked CPU)

- [ ] **Re-run 1.1 (model-size sweep) properly.** The committed 1.1 is confounded: "5-shot" prompts held about 2 examples (3,072-token cap) and 7B/14B were NF4 while 3B was fp16. Redo with the **same quantisation for every size** (AWQ-int4 for 3B/7B/14B, optional 32B, plus a 3B fp16 anchor), **uncapped real 5-shot prompts**, `shots_kept_hist` checked, and a prereg tolerance ≥ the bootstrap CI half-width (about 3 points). Decide early whether 32B fits the KV cache with ~5k-token prompts. Depends on: vLLM fix (C1) if you want it fast; HF works at about 20.8 s/doc for 3B. *Done when* a new `notebooks/1_1b/` (or similar) has executed notebook, README, results.
- [ ] **Finish 5.1b (10 and 20 shots).** New (derived): the 10-shot error text equals 2.1's data-parallel crash, so try `PLACEMENT = "model"` first. First re-run one chunk at 10 shots and print the whole traceback (the cause of the failure is unknown; it was not detected as OOM). Fix the saturation check (`sat = next((...), KS[-1])` falls back to the last level) so an incomplete grid gives `supported: null` / UNDECIDED. Copy the four finished `*_nocap` runs into the new session, set `SHOTS=(10, 20)`. Decides the second half of H5.1.
- [ ] **Finish 1.3 (vLLM arms).** After fixing C1, re-run `vllm_nocache` and `vllm_cache` with 2 repeats each, plus a second repeat of the HF arms. Until then nothing may be said about vLLM.
- [ ] **1.1a RoBERTa int8 arm** (crashed with `cublasLt ran into an error!`): retry with another bitsandbytes version, or drop the arm and say so in `notebooks/1_1a/README.md`.
- [ ] **1.2 LoRA, gate G0 (smoke test).** Run `notebooks/1_2/1.2_lora_g0_smoke.ipynb` on a fresh kernel (check `nvidia-smi` < 1 GiB used on both GPUs, print the clone's commit). This verifies the 2026-12-02 fixes on a GPU (probe in train mode, chunked loss, full OOM text). If it OOMs, keep the full `oom_*.json` text. Then gate G1 (Format C round-trip ceiling) and the full `1.2_lora_vs_roberta.ipynb`. Spec: `08_spec_1.2_lora.md`.
- [ ] **Re-run 4.1 once (CPU)** to confirm the path fix of 2026-12-03 reproduces `4.1_summary.json`.

## C. Code fixes

- [ ] **C1 vLLM launch (spec 09 K8).** vLLM starts a child process and the data-parallel worker is daemonic (`AssertionError: daemonic processes are not allowed to have children`). Make the workers non-daemonic, or run one vLLM process per GPU with `CUDA_VISIBLE_DEVICES`. Keep the whole exception text instead of `str(e).splitlines()[0]`. Files: `utils/llm.py` (`_dp_worker`), `utils/serving.py`.
- [ ] **C2 vLLM for the 1.1 redo:** AWQ/GPTQ path in `ModelSpec`, a `max_model_len` that fits 2 × T4, timing and token instrumentation. Verify kernels on T4 (no bf16, no FlashAttention-2).
- [ ] **C3 5.1b saturation and verdict** (see B): three-valued verdict, no fall-back to the last level.
- [ ] **C4 `LLM.max_new_tokens = 768` is project-wide**; Format C (1.2) needs about 2,048. Pass `merged_spec`'s value and check `share_at_cap`.
- [ ] **C5 Document-alignment check outside 4.1/4.2.** `stats.paired_diff` and `replicate_metric` take bare arrays; notebooks other than 4.1/4.2 do not check that two systems cover the same documents.
- [ ] **C6 Known test failure** `utils/test_lora.py::test_host_oom_kill_counts_as_oom` on Windows (also fails on the untouched HEAD).
- [ ] **C7 Use the paper's normalisation** for `unique` once known: pass it as `normalise=` to `evaluator.per_doc_counts` / `score` (do not edit the frozen evaluator), then re-run 4.1/4.2.

## D. New experiments (plan: `05_roadmap.md`)

- [ ] **FOLD 4 dev sample (100 docs)** for all tuning (GLiNER threshold, retrieval k, prompts). FOLD 5 stays for reporting.
- [x] **2.1 detect-then-type** run 2026-12-03, README 2026-12-15 (`notebooks/2_1`). Still open from it: shared chunking for GLiNER and the LLM; the error anatomy (A0); whether 2.2 means detector fine-tuning (the threshold grid is flat).
- [ ] **3.1 context conditions** (notebook built in `indev/`, spec card `11_spec_3.1_3.3_reconstructed.md`; set `PLACEMENT = "model"`, `BLOCK_DOCS = 1`, re-run the G0 probe and commit `g0_probe.json`; read the realistic arm first; plan two Kaggle sessions, derived from 2.1's 19-73 s per document) (isolated, lead, retrieved, full), then **3.3 two-pass** (deal tuple, then tagging).
- [ ] **4.1 Panel S+** (add 2.1's S3, typed F1 0.22, inside the 0.10-0.50 inclusion rule) once new systems exist (1.1 redo, LoRA arms, detect-then-type), ideally on the full fold and with full-data RoBERTa inside the tested panel. Do not edit Panel S.
- [ ] **4.4 five-seed RoBERTa variance** (3 seeds exist in 5.1a).
- [ ] **4.3** (disagreement flags annotation errors, manual); trace the 7-mention FOLD 4 discrepancy then.
- [ ] Not started and lower priority: 2.2-2.6, 3.2, 3.4, 3.5, 5.2, 5.3, 6.1.

## E. Writing

- [ ] **Paper fixes** from the hypotheses doc: restrict the H3 rule to typed scoring (or report "supported for untyped, not typed"); report H1 as "7.8 points, CI [5.4, 10.0]"; fix the GLiNER-vs-LLM chunking confound (200 vs 500 words, 5 vs 3 shots) in 2.1.
- [ ] **README for 1.2** once it runs (1.3, 4.1, 4.2 got theirs on 2026-12-03).
- [ ] Keep `07_session_log.md` and this list current after every session.
- [ ] **Restore or replace the lost spec** `09_spec_2.1_3.1_3.3.md` (cited by 2.1, 3.1, 3.3); a reconstruction is in `11_spec_3.1_3.3_reconstructed.md`.
- [ ] **Move helpers to `utils/`** (`NoneAwareBank`, `probe_long_prompts`, `require_free_gpus`; three copies today) and delete the stale `indev/2_1_detect_then_type.ipynb`.
- [ ] **README for 3.1 and 3.3** after they run (2.1 got its README on 2026-12-15).
