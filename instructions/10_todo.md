# 10 · To-do list: work still to be done

Last updated 2026-12-17 (zip without `.git`, so the HEAD is unverified; last verified HEAD `a274ca0`; the executed notebooks cloned `buster_lib` at `cecf5f1` (1.2), `1135015` (3.1) and `f3c86de` (3.3)). Tick an item (`[x]`) when it is done and add the date and commit; move new items in from `03_findings_and_trust.md` (fix list) and `05_roadmap.md`. Kinds: **GPU** = Kaggle 2 x T4 run, **CPU** = re-scoring or code, **manual** = your own judgement, no code.

**Scope (2026-12-17): only 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3 are being tested** (priority order; 1.1a belongs to 1.1, 5.1a/5.1b to 5.1). Items for other hypotheses were removed from this list; do not re-add them without a scope change (`05_roadmap.md`, Scope).

**Recommended order (2026-12-17):**
1. **CPU, one sitting, no GPU:** section A0 (1.2 notebook fixes, the tuple re-score of full-data RoBERTa, the paired fp16-vs-NF4 comparison, 2.1 error anatomy). They decide what the next GPU hours should buy.
2. **GPU: `notebooks/1_2` again** on the **current** code (unpinned), reading the probe line first (B1). It is the only gate of Paper 1 that has no result, and the previous attempt tested a stale snapshot.
3. **GPU: 3.1 oracle arm in fp16** (about 1.3 h, derived) if you want to quote any context result (B2).
4. Manual items of section A whenever you have an hour.
5. Blocked on code: 1.1 redo (C2), 1.3 vLLM (C1).

## A0. New CPU work (no GPU)

- [ ] **1.2 notebook fixes before any rerun** (`notebooks/1_2/1.2_lora_vs_roberta.ipynb`): (a) replace `git checkout --detach cecf5f1` by the current commit and print it; (b) the version gate must also require `selective_ce`, `oom_{a.strategy}` and `probe train ok` in `lora_worker.py`; (c) fix the token statistics (`apply_chat_template(..., tokenize=True)` returns a `BatchEncoding` under transformers 5.x, so mean, p99 and max printed as 2: use `return_dict=False` or `["input_ids"]`), recompute the `<= 2%` gate and `estimate_training` (about 4.9 h, derived). *Done when* a dry run prints real token statistics and the smoke cell would print the longest sequence of the FULL training set.
- [ ] **Score full-data RoBERTa under the deal-tuple metric.** 3.3's H3.3b compares pass-1 tuples with RoBERTa **n=100** (0.370). Score `roberta_n2270_s{13,21,42}` (in `notebooks/1_1a` and `notebooks/1_2` workspaces) with the 3.3 tuple metric **and** with `utils/deal_metric.py` D1/D2/D3, on the same 100 documents. Also report Format A, 14B and pass 1 under D1. Decides whether any "LLM at deal level" claim survives a strong encoder. *Done when* a table is added to `notebooks/3_3/README.md`.
- [ ] **Reconcile the two deal-tuple metrics.** 3.3 has its own normaliser and micro-F1 of three string sets (Format A 0.512); 4.2's D1 merges aliases and stop-lists generic references. Pick one for the paper, or show the relation on the saved runs. *Done when* both give a stated mapping in `notebooks/3_3/README.md`.
- [ ] **Paired fp16 vs NF4 comparison of 3.1's isolated oracle run.** Two saved runs on identical prompts (`..._ctx-isolated-oracle` fp16 data-parallel in `notebooks/3_3/workspace/runs`, `..._ctx-isolated-oracle-nf4-mp` in `notebooks/3_1`): paired F1 difference with CI, mention agreement, wrong-role / missed / parse-failure counts. F25 rests on two unpaired CIs. *Done when* the numbers replace the unpaired statement in F25 and in `notebooks/3_1/README.md`.
- [ ] **Exact H3.3a lower bound.** `3.3_summary.json` stores only rounded strings (`+2.8 [+0.0, +5.9]`). Recompute T-pred - T0-s1 from the two saved runs and store unrounded point, lower, upper. If the lower bound is below zero, change the 3.3 verdict to UNDECIDED.
- [ ] **2.1 error anatomy on saved runs.** From `notebooks/2_1/workspace/runs/*s5*` and `*s3*`: (a) where the 38% of gold mentions that S5 misses go (labelled NONE, wrong role, parse failure, unserved); (b) of the distractors the model labelled with a role, how many are real company mentions the annotators left unlabelled vs non-entities (sample 50 by hand); (c) NONE rate by role. Decides whether F20 is a model failure or an annotation-convention effect. 3.3's cross-tab (49% correct even with the right tuple name) makes this more urgent. *Done when* a table is added to `notebooks/2_1/README.md` and F20's confidence is updated.
- [ ] **Placement-matched S0.** Re-run S0 (Format A, 5 shots, nocap) model-parallel, or report the placement caveat next to every S3 - S0 number (about 35 min GPU). The same caveat now applies across 3.1 (NF4, model-parallel) vs 3.3 (fp16, data-parallel).

## A. Manual work (no GPU, can start now)

- [ ] **4.2 G1 alias spot check.** Fill `false_merge` (1 = wrong merge, 0 = fine) for the 50 rows of `notebooks/4_2/workspace/artifacts/4.2_g1_merge_spotcheck.csv`; commit. Decides whether the alias merge stays (rule: false merges < 2%). *Done when* the column is full and 4.2 is re-run.
- [ ] **4.2 H4.2c human rating.** Open `notebooks/4_2/workspace/artifacts/4.2c_rating_sheet.html` and answer the 60 cases with `left`, `right` or `tie` in `4.2c_answers.csv` (column `answer`). Do not open `4.2c_key.csv` first. A second rater on 20 cases if possible. *Done when* the answers are committed and 4.2 is re-run.
- [ ] **Re-run 4.2 (CPU)** after the two items above; check G0 still passes and the H4.2a numbers are unchanged; update `notebooks/4_2/README.md`, `02_experiment_log.md` (4.2), `03_findings_and_trust.md` (F18).
- [ ] **Prereg 4.1/4.2 status line.** `notebooks/{4_1,4_2}/workspace/prereg/4.1-4.2.md` still says "Status: DRAFT" though it was committed in `eeed479` before the run. Add a logged revision: "committed `eeed479`, run 2026-12-03", same text in both copies.
- [ ] **Prereg status of 3.1.** `notebooks/3_1/workspace/prereg/3.1.md` says the run was not pre-registered. Leave the text, and add a logged line stating it is exploratory and that a confirmatory fp16 run (B2) would be registered first.
- [ ] **Check the paper's definitions.** The 554x cost ratio (`cost.PAPER_RATIO_DEFINITION`), the paper's `unique` normalisation rule, and the annotation convention for repeated mentions (decides whether the 0.483 propagation ceiling is "real").
- [ ] **Recover the executed 1.1 notebook** from the Kaggle session and commit it next to `notebooks/1_1/README.md` (the unexecuted source was in `indev/`, which is not in the 2026-12-17 zip either).

## B. Re-runs (Kaggle 2 x T4 unless marked CPU)

- [ ] **B1. 1.2 LoRA, again, on current code.** After A0's notebook fixes: (1) fresh kernel, `nvidia-smi` below 1 GiB on both GPUs, print the clone's commit; (2) smoke test: the probe line must report the **longest sequence of the full set (2,549 tokens)**, not 1,835; (3) if it passes, the full run (about 4.9 h, resumable, one session); (4) if it OOMs, keep the full text of every `oom_<strategy>_mb<k>_rank<r>.json`; only then consider NF4 (new tag) or `max_len` 2048; (5) merge, evaluate on the 100-document sample with `max_new_tokens` 1,664, compute the verdict. Model so far: Qwen2.5-1.5B (the 2026-12-15 attempt); decide whether 3B is still intended (spec 08) before spending the hours. *Done when* a `notebooks/1_2/README.md` verdict section replaces "attempted, no result". Spec: `08_spec_1.2_lora.md`.
- [ ] **B2. 3.1 oracle arm in fp16 (replication).** Rerun the five oracle conditions in fp16 (data-parallel works up to about 5k tokens per prompt; `full` has p99 6.1k and may need the model-parallel step: tag runs by placement and do not mix) with `ALLOW_UNREGISTERED = False` and the prereg committed first. About 5 x 750 s (derived from the fp16 isolated run) if data-parallel holds. Decides whether F24 (context does not help) survives full-precision weights. Optional second arm: realistic, isolated vs retrieved, only if the oracle replication shows any effect.
- [ ] **Re-run 1.1 (model-size sweep) properly.** The committed 1.1 is confounded: "5-shot" prompts held about 2 examples (3,072-token cap) and 7B/14B were NF4 while 3B was fp16. Redo with the **same quantisation for every size** (AWQ-int4 for 3B/7B/14B, optional 32B, plus a 3B fp16 anchor), **uncapped real 5-shot prompts**, `shots_kept_hist` checked, and a prereg tolerance >= the bootstrap CI half-width (about 3 points). The 3.1/3.3 pair adds a reason: 3B NF4 vs fp16 differ by 6.5 points on identical prompts (F25). Decide early whether 32B fits the KV cache with ~5k-token prompts. Depends on: vLLM fix (C1) if you want it fast; HF works at about 20.8 s/doc for 3B. *Done when* a new `notebooks/1_1b/` (or similar) has executed notebook, README, results.
- [ ] **Finish 5.1b (10 and 20 shots).** The 10-shot error text equals 2.1's data-parallel crash, so try `PLACEMENT = "model"` first. First re-run one chunk at 10 shots and print the whole traceback (the cause was not detected as OOM). Fix the saturation check (`sat = next((...), KS[-1])` falls back to the last level) so an incomplete grid gives `supported: null` / UNDECIDED. Copy the four finished `*_nocap` runs into the new session, set `SHOTS=(10, 20)`. Decides the second half of H5.1.
- [ ] **Finish 1.3 (vLLM arms).** After fixing C1, re-run `vllm_nocache` and `vllm_cache` with 2 repeats each, plus a second repeat of the HF arms. Until then nothing may be said about vLLM.
- [ ] **1.1a RoBERTa int8 arm** (crashed with `cublasLt ran into an error!`): retry with another bitsandbytes version, or drop the arm and say so in `notebooks/1_1a/README.md`.
- [ ] **Re-run 4.1 once (CPU)** to confirm the path fix of 2026-12-03 reproduces `4.1_summary.json`.

## C. Code fixes

- [ ] **C1 vLLM launch (spec 09 K8).** vLLM starts a child process and the data-parallel worker is daemonic (`AssertionError: daemonic processes are not allowed to have children`). Make the workers non-daemonic, or run one vLLM process per GPU with `CUDA_VISIBLE_DEVICES`. Keep the whole exception text instead of `str(e).splitlines()[0]`. Files: `utils/llm.py` (`_dp_worker`), `utils/serving.py`.
- [ ] **C2 vLLM for the 1.1 redo:** AWQ/GPTQ path in `ModelSpec`, a `max_model_len` that fits 2 x T4, timing and token instrumentation. Verify kernels on T4 (no bf16, no FlashAttention-2).
- [ ] **C3 5.1b saturation and verdict** (see B): three-valued verdict, no fall-back to the last level.
- [ ] **C4 `LLM.max_new_tokens = 768` is project-wide**; Format C (1.2) needs about 1,664 (the notebook's own computation). Pass `merged_spec`'s value and check `share_at_cap`.
- [ ] **C5 Document-alignment check outside 4.1/4.2.** `stats.paired_diff` and `replicate_metric` take bare arrays; notebooks other than 4.1/4.2 (now including 3.1 and 3.3) do not check that two systems cover the same documents.
- [ ] **C6 Windows test failure** `utils/test_lora.py::test_host_oom_kill_counts_as_oom` fails on Windows (also on the untouched HEAD); on Linux the suite gives `67 passed, 1 skipped` (2026-12-17).
- [ ] **C7 Use the paper's normalisation** for `unique` once known: pass it as `normalise=` to `evaluator.per_doc_counts` / `score` (do not edit the frozen evaluator), then re-run 4.1/4.2.
- [ ] **C8 Summary files must store unrounded numbers.** `3.1_summary.json` and `3.3_summary.json` keep verdict evidence as rounded strings; add `point`, `lo`, `hi` as floats (the +0.0 lower bound of H3.3a cannot be audited).
- [ ] **C9 3.3 retro message.** `d.point > -EPS_MIN` prints "within 3 points of RoBERTa" for a +14.2-point lead; print the signed difference and a three-way label (ahead / within tolerance / behind).
- [ ] **C10 3.1 summary field `ctx_winner`.** It reads `"lead+retrieved"` although no condition won; remove it or rename it `pass1_context_design`.
- [ ] **C11 Pin policy for notebooks.** Pinning an old commit (1.2) hid every later fix. Pin only to a commit you name in the README and print it in the first cell; the default should be the current HEAD.
- [ ] **C12 Move helpers to `utils/`:** `NoneAwareBank`, `probe_long_prompts`, `require_free_gpus`, the tuple metric of 3.3 and the context builders of 3.1 (all defined inside notebooks; copies in 2.1, 3.1, 3.3).

## D. Further work inside the ten in-scope hypotheses (plan: `05_roadmap.md`)

- [ ] **FOLD 4 dev sample (100 docs)** for all tuning (GLiNER threshold, retrieval k, prompts). FOLD 5 stays for reporting. (2.1 built `dev_ids.txt`; keep using it.)
- [x] **2.1 detect-then-type** run 2026-12-03, README 2026-12-15 (`notebooks/2_1`). Still open from it: shared chunking for GLiNER and the LLM; the error anatomy (A0); detector fine-tuning (hypothesis 2.2) is out of scope, so the detector stays as frozen.
- [x] **3.1 context conditions** run 2026-12-15 (`notebooks/3_1`, exploratory, NF4): context did not help, realistic arm -2.2 [-4.1, -0.4]. README 2026-12-17. Open: the fp16 replication (B2).
- [x] **3.3 two-pass** run 2026-12-16 (`notebooks/3_3`): H3.3a marginal (+2.8 [+0.0, +5.9]), H3.3b supported, pass-1 tuple F1 0.591. README 2026-12-17. Open: strong-RoBERTa tuple baseline and the unrounded bound (A0).
- [ ] **Deal-level head-to-head (new, derived from 3.3).** Pass-1 tuples vs RoBERTa n=2,270 on the full FOLD 5 (754 documents) under D1 and the 3.3 tuple metric. The pass-1 prompt is short (about 1,870 tokens per document), so the GPU cost is small relative to a full-fold Format A run. Decides whether a deal-tracker framing changes the paper's headline (the encoder wins on mentions; who wins on deals?). Do after A0's RoBERTa tuple score.
- [ ] **Two-pass with a better detector or without detector.** 3.3's mention gain is capped by detector recall 0.618 and 869 spurious predictions; a hint cannot fix either. Only worth running after 2.1 error anatomy says whether the "spurious" are real unannotated mentions.
- [ ] **4.1 Panel S+** (add 2.1's S3, typed F1 0.22, inside the 0.10-0.50 inclusion rule; consider 3.1/3.3 arms as separate systems **only after** collapsing serving variants, lesson 7) once new systems exist (1.1 redo, LoRA arms), ideally on the full fold and with full-data RoBERTa inside the tested panel. Do not edit Panel S.
- ~~4.3, 4.4, 2.2-2.6, 3.2, 3.4, 3.5, 5.2, 5.3, 6.1~~ **out of scope (2026-12-17)**. The 7-mention FOLD 4 discrepancy warning in `data.get_splits` stays unexplained; it only matters if the scope grows.

## E. Writing

- [ ] **Paper fixes** from the hypotheses doc: restrict the H3 rule to typed scoring (or report "supported for untyped, not typed"); report H1 as "7.8 points, CI [5.4, 10.0]"; fix the GLiNER-vs-LLM chunking confound (200 vs 500 words, 5 vs 3 shots) in 2.1.
- [ ] **Decide the paper's framing for the context and two-pass results.** 3.1 (no gain), 3.3 (marginal mention gain, strong tuple-level result vs a weak encoder) and 2.1 (no gain) together say "the LLM's mention-level problems are detection and abstention, not context". State that, with the serving caveat (F25), or hold the context claims until B2.
- [x] **README for 3.1 and 3.3** (2026-12-17).
- [x] **README for 1.2** describing the attempt (2026-12-17). **Rewrite it with the verdict after B1.**
- [ ] Keep `07_session_log.md` and this list current after every session.
- [ ] **Restore or replace the lost spec** `09_spec_2.1_3.1_3.3.md` (cited by 2.1, 3.1, 3.3); a reconstruction with an "executed" section is in `11_spec_3.1_3.3_reconstructed.md`.
- [ ] **Delete the stale `indev/` sources** if they still exist on your disk (`indev/` is not in the 2026-12-17 zip; the executed `notebooks/2_1`, `3_1`, `3_3` are canonical).
