# 05 · Roadmap: hypothesis status and execution plan

Source of hypotheses: `indev/BUSTER Paper Extension Hypotheses.md` (23 items in 6 groups; ranking there is by impact, feasibility, manual work, learning). The execution order below was proposed in the planning conversation of 2026-12-02 and cross-checked against the repo. **Status (2026-12-17): partly executed** (2.1, 3.1, 3.3 run; 1.2 attempted; Phase 0 item 1 and the vLLM work still open). Confirm with the user before treating it as agreed. The concrete open items (with done criteria) are in `10_todo.md`.

## Scope (decided 2026-12-17)

**Only ten hypotheses are being tested, in this priority order: 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3** (stated by the user on 2026-12-17; it matches the 40-byte priority file that was in `indev/`; 1.1a is part of 1.1, 5.1a and 5.1b are the two halves of 5.1). Every other hypothesis (2.2-2.6, 3.2, 3.4, 3.5, 4.3, 4.4, 5.2, 5.3, 6.1) is **out of scope**: do not plan, build or propose work for them unless the user changes the scope. All ten in-scope hypotheses have now been attempted; what remains is finishing them (1.2 has no result, 1.1 needs its redo, 5.1 lacks 10/20 shots, 1.3 lacks vLLM, 4.2 lacks manual checks, 3.1 wants an fp16 replication).

| Priority | ID | State (2026-12-17) | What is left |
|---|---|---|---|
| 1 | 1.2 | attempted, **no result** | rerun on current code (`10_todo.md` B1) |
| 2 | 1.1 | run, confounded | redo with uniform quantisation and real 5 shots (B) |
| 3 | 2.1 | done, not supported | error anatomy (CPU, A0); placement-matched S0 |
| 4 | 3.1 | done, exploratory, not supported | fp16 replication (B2) |
| 5 | 4.2 | done, partial | manual G1 spot check and H4.2c rating (A) |
| 6 | 1.4 | done, H1 supported, H2 refuted | nothing |
| 7 | 3.3 | done, H3.3a marginal, H3.3b supported | strong-RoBERTa tuple baseline, exact bound (A0) |
| 8 | 4.1 | done | one CPU re-run to confirm the path fix |
| 9 | 5.1 | undecided (5.1a done, 5.1b partial) | 10 and 20 shots, saturation fix |
| 10 | 1.3 | done, partial (HF only) | vLLM arms (needs C1) |

## Status of all 23 hypotheses (reference; only the ten above are in scope)

| ID | Topic | Status | Note |
|---|---|---|---|
| 1.1 | LLM size sweep | **run, confounded** | redo needed (uniform quantisation, real 5 shots) |
| 1.2 | LoRA-tuned LLM vs RoBERTa | **attempted 2026-12-15, no result** | Format C ceiling 1.000; smoke test passed (1.5B, model-parallel mb1), full run OOM x4 on a **pinned stale snapshot** (`cecf5f1`); rerun on current code, `notebooks/1_2/README.md`; spec `08_spec_1.2_lora.md` |
| 1.3 | Cost under vLLM + prefix caching | **run, partial: not supported (HF only)** | HF batching shrinks the ratio 1.8x (1,672x -> 928x); both vLLM arms failed (daemonic workers, F16); one repeat |
| 1.4 | Output format / propagation | **done, hypothesis refuted** (mention-level -3.5 pts); ceiling 0.483 | |
| 2.1 | Detect-then-type (GLiNER -> LLM role classifier with NONE) | **run: undecided / not supported** | `notebooks/2_1`; S3 0.220 vs Format A 0.216 (+0.4 [-3.2, +3.8]); the LLM cannot abstain: gold spans + distractors 0.344 vs gold only 0.810 |
| 2.2 | Per-class thresholds + short GLiNER fine-tune | **out of scope** (was: not started) | threshold grid is flat (span-F1 0.20-0.22), so only fine-tuning or a different candidate source can move recall (0.6) and precision (0.14) |
| 2.3 | Deal-structure constraints / ILP | **out of scope** (was: not started) | |
| 2.4 | Guideline-enriched prompts | **out of scope** (was: not started) | |
| 2.5 | Hand-label 300 ACQUIRED->SELLING errors | **out of scope** (was: not started) | manual |
| 2.6 | ANNUAL_REVENUES regex candidates + LLM owner | **out of scope** (was: not started) | needs full fold (18 sample mentions) |
| 3.1 | Retrieved deal-relevant context (isolated/lead/retrieved/full) | **run 2026-12-15, exploratory: not supported** | `notebooks/3_1`; oracle -3.3 [-7.7, +1.1], realistic -2.2 [-4.1, -0.4]; NF4 3B, not pre-registered; fp16 replication open |
| 3.2 | Wrong-role vs distance to deal sentence | **out of scope** (was: not started) | |
| 3.3 | Two-pass LLM (deal tuple, then tag) | **run 2026-12-16: H3.3a supported (marginal), H3.3b supported** | `notebooks/3_3`; +2.8 [+0.0, +5.9] mention-level; pass-1 tuple F1 0.591 vs Format A 0.512 vs RoBERTa n=100 0.370; strong-RoBERTa tuple baseline missing |
| 3.4 | Does full context help only at larger sizes | **out of scope** (was: not started) | |
| 3.5 | Long-context encoder / windows | **out of scope** (was: not started) | 87% of docs exceed 512 tokens |
| 4.1 | Rank stability across protocols (>= 8 systems) | **done, supported** | `notebooks/4_1`; 20/165 BH-significant reversals in Panel S, 19 involve `unique`; tau-b exact-unique 0.64; controls clean |
| 4.2 | Deal-level tuple metric | **done, partial: H4.2a supported** | `notebooks/4_2`; D1 tracks `unique` (tau-b 0.89); G1 spot check and H4.2c rating still to fill, then re-run |
| 4.3 | Disagreement flags annotation errors | **out of scope** (was: not started) | manual |
| 4.4 | 5-seed RoBERTa variance | **out of scope** (was: partial (3 seeds exist in 5.1a)) | |
| 5.1 | RoBERTa@100 beats 5-shot; LLM flat by 10 shots | **undecided** | 5.1a done; 5.1b needs 10/20 shots |
| 5.2 | Silver data | **out of scope** (was: not started) | |
| 5.3 | LLM pseudo-labels | **out of scope** (was: not started) | |
| 6.1 | Out-of-domain | **out of scope** (was: not started) | stretch |
| (1.1a) | Precision ladder | done, partial | not in hypotheses doc |

Suggested paper bundles (hypotheses doc, trimmed to the scope): **Paper 1** = 1.1 + 1.2 + 1.3 + 4.1 + 5.1 (fair quality-cost study, with 1.4 and 4.2 as the measurement story); the 2.1 / 3.1 / 3.3 results form a second, negative-result thread (detection and abstention, not context, are the bottleneck). Paper 2 and Paper 3 of the hypotheses doc (2.2-2.4, 3.2-3.4) are out of scope.

## Recommended next run (2026-12-17)

What changed since 2026-12-15: 3.1 and 3.3 ran (context: no gain; two-pass: marginal gain, strong tuple-level result against a weak encoder) and 1.2 was attempted (no result, stale pin). The 3.1 and 3.3 runs also exposed that **serving configuration alone moves F1 by 6.5 points** (F25).

1. **CPU first (no GPU), `10_todo.md` A0:** (a) fix the 1.2 notebook (unpin `cecf5f1`, repair the token statistics); (b) score full-data RoBERTa under the deal-tuple metric and reconcile the two tuple metrics; (c) paired fp16-vs-NF4 comparison of the saved isolated oracle runs; (d) exact H3.3a bound; (e) the 2.1 error anatomy. They decide whether the context and two-pass results are findings or serving artefacts, and whether the deal-level story is worth GPU hours.
2. **GPU, 1.2 again on current code** (`10_todo.md` B1): about 4.9 h of training (derived) in one session if the corrected smoke test shows the 2,549-token probe passing. It is the only unfinished gate of Paper 1; every other Paper 1 component already has a result or a named fix.
3. **GPU, optional: 3.1 oracle arm in fp16** (B2, about 1.3 h derived): the only way to say anything about context beyond "NF4 3B".
4. Blocked on code, not on you: 1.1 redo (C2), 1.3 vLLM arms (C1). 5.1b 10/20 shots can be retried with `PLACEMENT = "model"`.
5. Manual, any time: 4.2 spot check and rating (section A).

## Execution plan

### Phase 0: foundation (about 1 week, mostly CPU)
1. **Finish 5.1b.** Print the full 10-shot traceback (rerun one chunk); make saturation return "undecided" (`supported: null`) when the grid is incomplete or no step < 1 pt; run 10 and 20 shots. Restore the four finished `*_nocap` runs by copying them, then `SHOTS=(10,20)`.
2. **Make vLLM with prefix caching the default engine.** Measured on HF: 20.8 s/doc at 5 shots, so one full-fold (754 docs) 5-shot configuration is about **4.4 h**; 0-shot is 4.4 s/doc. Extend `VLLMBackend`/`ModelSpec` for AWQ-int4 and sane `max_model_len`; instrument timing and tokens for 1.3. Verify vLLM kernels on T4 (compute 7.5; no bf16, no FA2).
3. **(Done 2026-12-03, except the G1 spot check and H4.2c rating)** **Implement the 4.2 deal-level metric** as a new module (not in the frozen evaluator). Deal tuple per document = sets of normalised BUYING, ACQUIRED, SELLING strings; exact and partial-credit variants; apply retroactively to every saved run (CPU only).
4. **Create a FOLD_4 dev sample (100 docs)** for all tuning (GLiNER threshold, retrieval k, prompts). The FOLD_5 100-doc sample is for reporting only.

### Phase 1: fair LLM-vs-encoder study (1.3, 1.1, 1.2)
- **1.3 first:** cost per 1,000 documents under vLLM with prefix-cached shots; break-even volume vs RoBERTa; price range. Keep HF unbatched as the "naive" row.
- **1.1 redo:** same quantisation for every size so size is the only variable (official AWQ-int4 for 3B/7B/14B/32B plus a 3B fp16 anchor), uncapped real 5-shot prompts, log `shots_kept_hist`. A 32B model on 2 x T4 is tight on KV cache with ~5k-token prompts: decide early whether to cut context or drop 32B. Optionally add one Qwen3-class model. Use tolerances >= CI half-width in the prereg.
- **1.2 LoRA:** because Format A caps a perfect LLM at 0.483, a LoRA model emitting `{text,label}` pairs would be a straw man. Run two arms: (a) generative with inline tagging or mention-level output; (b) decoder with a token-classification head (LoRA on Qwen, same 2,270 train docs). Compare both with RoBERTa and few-shot on a quality-cost Pareto plot. QLoRA 3B first, 7B if budget allows.

### Phase 2: attack over-generation (2.1, 3.1, 3.3)
- **2.1:** first the **oracle-candidate diagnostic on FOLD_4 only** (upper bound for role assignment; shows how stage-1 recall caps the pipeline). Then tune the GLiNER threshold on FOLD_4 and run the LLM as a role classifier with a NONE option (Format B). Use one shared chunking for GLiNER and the LLM (also resolves the 200/500-word and 5/3-shot confound).
- **3.1: done (2026-12-15, exploratory).** Context conditions gave no gain; realistic arm worse. Open: fp16 replication.
- **3.3: done (2026-12-16).** Marginal mention gain, pass-1 tuples strong versus RoBERTa n=100. Open: full-data RoBERTa at tuple level; the deal-level head-to-head (`10_todo.md` D). Lesson for Phase 2: the detector (recall 0.62) and abstention (2.1) cap every stage-1 pipeline; neither context nor a tuple hint touches them.

### Phase 3: scale and statistics (4.1, writing)
- Re-score finalists on the **full 754-doc FOLD_5** (hours with vLLM, not days).
- **4.1:** first pass done on 11 existing systems (2026-12-03). Re-run as Panel S+ once new systems exist (1.1 redo, LoRA arms, detect-then-type, context variants), ideally on the full fold, and with full-data RoBERTa inside the tested panel.

## Gates (decide before continuing)

| After | Question | If yes / if no |
|---|---|---|
| Phase 1 | Does a LoRA model match RoBERTa on typed F1? | yes: story changes from "encoder wins" to "encoder wins on cost"; settle the framing before writing |
| 2.1 oracle test | Do oracle candidates give only a small gain over the current pipeline? | **Observed 2026-12-03 (recorded 12-15): no, the gain is large** (+59.0 points, S4 - S3). So the literal "small gain" branch does not apply. Reading: 46.6 of the 59 points are lost to NONE handling even with every gold span present (S4 - S5), 12.4 to missed spans (S5 - S3). The gate wording is ambiguous; my reading is that the next lever is abstention / candidate precision, not role assignment and not detector thresholds (flat grid). 2.2 therefore means fine-tuning or a new candidate source, not threshold tuning |
| 3.1 | Does retrieved context beat isolated by >= 2 points? | **No (2026-12-15)**: -3.3 oracle, -2.2 realistic. Context is dropped as a lever for this set-up; replicate in fp16 before writing it up as general |
| 3.3 kill-switch | Is the oracle tuple bound >= +2 points? | **Yes (2026-12-16)**: +6.7 [+2.3, +11.1]; pass 1 ran. Real gain on stage-1 spans +2.8 [+0.0, +5.9]: below what justifies more two-pass work on mentions; the tuple output itself is the useful product |
| 5.1b rerun | Is the LLM curve flat by 10 shots? | decides the second half of H5.1; seeds still decide the crossover, consider the full-fold re-score |

## Risks

- **Compute:** T4 only, 12 h Kaggle cap, no bf16/FA2. Every run must be resumable (existing runner already is).
- **Noise:** 100-doc CI ±3 points; use the full fold for any decision between systems within a few points.
- **Serving drift between experiments:** NF4 vs fp16 and model- vs data-parallel change typed F1 by about 6.5 points on identical prompts (F25); keep one serving configuration per comparison and name it in every table.
- **Pinned or stale code on Kaggle:** 1.2 tested a pinned old snapshot; print the commit in the first cell of every notebook.
- **Format A ceiling (0.483):** any Format A LLM number must be read against it.
- **Prereg discipline:** commit the prereg file before each run; tolerances >= CI half-width; report mention agreement next to F1.
- **Paper confounds to fix cheaply:** H3 rule restricted to typed scoring (or report "supported for untyped, not typed"); H1 margin wording; matched chunking for GLiNER vs LLM.

## Compute reference (measured)

| Item | Cost |
|---|---|
| 3B fp16, 2 x T4 data-parallel, HF, 100 docs | 4.4 / 4.8 / 10.0 / 20.8 s per doc at 0 / 1 / 3 / 5 shots; ~67 min for the four levels |
| 7B NF4 / 14B NF4 model-parallel | 21.2 / 49.4 s per doc (capped ~2-shot prompts) |
| RoBERTa training, 2 x T4 | 8-29 min per run (full data ~29 min); 21 runs ~4.8 h |
| 1.4 (3 LLM runs, 1 T4) | ~5.5 GPU-hours |
| 3B NF4 model-parallel, Format B, 3 shots, 100 docs (3.1) | oracle arms 14 to 18 s per doc; realistic arms 46 to 48 s per doc; five oracle arms plus two realistic about 4.7 h |
| 3B fp16 data-parallel, Format B, 3 shots, 100 docs (3.3) | isolated oracle 749 s total (7.5 s per doc); stage-1 arms 2,245 to 2,361 s (22 to 24 s per doc) |
| LoRA 1.5B fp16, model-parallel mb1 (1.2 smoke) | about 825 tokens per second; full run estimate about 4.9 h (derived: 5,674 chunks x 1,278 tokens x 2 epochs) |
| Planned (not measured) | 10-shot prompt ~9,180 tokens, 20-shot ~17,530 tokens per chunk |
