# 05 · Roadmap: hypothesis status and execution plan

Source of hypotheses: `indev/BUSTER Paper Extension Hypotheses.md` (23 items in 6 groups; ranking there is by impact, feasibility, manual work, learning). The execution order below was proposed in the planning conversation of 2026-12-02 and cross-checked against the repo. **Status: proposed, not yet started.** Confirm with the user before treating it as agreed. The concrete open items (with done criteria) are in `10_todo.md`.

## Status of all 23 hypotheses

| ID | Topic | Status | Note |
|---|---|---|---|
| 1.1 | LLM size sweep | **run, confounded** | redo needed (uniform quantisation, real 5 shots) |
| 1.2 | LoRA-tuned LLM vs RoBERTa | code written, not run | must account for the 0.483 Format A ceiling; `notebooks/1_2/` holds two unexecuted notebooks; spec `08_spec_1.2_lora.md` |
| 1.3 | Cost under vLLM + prefix caching | **run, partial: not supported (HF only)** | HF batching shrinks the ratio 1.8x (1,672x -> 928x); both vLLM arms failed (daemonic workers, F16); one repeat |
| 1.4 | Output format / propagation | **done, hypothesis refuted** (mention-level -3.5 pts); ceiling 0.483 | |
| 2.1 | Detect-then-type (GLiNER -> LLM role classifier with NONE) | **run: undecided / not supported** | `notebooks/2_1`; S3 0.220 vs Format A 0.216 (+0.4 [-3.2, +3.8]); the LLM cannot abstain: gold spans + distractors 0.344 vs gold only 0.810 |
| 2.2 | Per-class thresholds + short GLiNER fine-tune | not started | threshold grid is flat (span-F1 0.20-0.22), so only fine-tuning or a different candidate source can move recall (0.6) and precision (0.14) |
| 2.3 | Deal-structure constraints / ILP | not started | |
| 2.4 | Guideline-enriched prompts | not started | |
| 2.5 | Hand-label 300 ACQUIRED->SELLING errors | not started | manual |
| 2.6 | ANNUAL_REVENUES regex candidates + LLM owner | not started | needs full fold (18 sample mentions) |
| 3.1 | Retrieved deal-relevant context (isolated/lead/retrieved/full) | **built, not run** | `indev/3_1_retrieved_context.ipynb`; card `11_spec_3.1_3.3_reconstructed.md`; oracle headroom only about 19 points |
| 3.2 | Wrong-role vs distance to deal sentence | not started | |
| 3.3 | Two-pass LLM (deal tuple, then tag) | **built, not run** | `indev/3_3_two_pass.ipynb`; needs 3.1's isolated run; kill-switch on the oracle bound; highest novelty, highest risk |
| 3.4 | Does full context help only at larger sizes | not started | |
| 3.5 | Long-context encoder / windows | not started | 87% of docs exceed 512 tokens |
| 4.1 | Rank stability across protocols (>= 8 systems) | **done, supported** | `notebooks/4_1`; 20/165 BH-significant reversals in Panel S, 19 involve `unique`; tau-b exact-unique 0.64; controls clean |
| 4.2 | Deal-level tuple metric | **done, partial: H4.2a supported** | `notebooks/4_2`; D1 tracks `unique` (tau-b 0.89); G1 spot check and H4.2c rating still to fill, then re-run |
| 4.3 | Disagreement flags annotation errors | not started | manual |
| 4.4 | 5-seed RoBERTa variance | partial (3 seeds exist in 5.1a) | |
| 5.1 | RoBERTa@100 beats 5-shot; LLM flat by 10 shots | **undecided** | 5.1a done; 5.1b needs 10/20 shots |
| 5.2 | Silver data | not started | |
| 5.3 | LLM pseudo-labels | not started | |
| 6.1 | Out-of-domain | not started | stretch |
| (1.1a) | Precision ladder | done, partial | not in hypotheses doc |

Suggested paper bundles (from the hypotheses doc): **Paper 1** = 1.1 + 1.2 + 1.3 + 4.1 + 5.1 (fair quality-cost study); **Paper 2** = 2.1-2.4 (detect-then-type); **Paper 3** = 3.1-3.4 (evidence-aware context).

## Recommended next run (2026-12-15)

1. **`notebooks/1_2/1.2_lora_g0_smoke.ipynb`** (Kaggle T4 x 2, fresh kernel, `nvidia-smi` below 1 GiB on both GPUs, push patched `utils/` first). It is first on your own priority list, it is the only unrun gate of Paper 1 ("does LoRA match RoBERTa" changes the framing of every other result), it is cheap, and it verifies fixes that have never touched a GPU. If it passes, run `1.2_lora_vs_roberta.ipynb` in the next session.
2. **`indev/3_1_retrieved_context.ipynb`** (then move to `notebooks/3_1`), with `PLACEMENT = "model"`, `BLOCK_DOCS = 1`, `RUN_PROBE = True` once (commit `g0_probe.json`). Read its realistic arm first; the oracle arm has about 19 points of headroom.
3. **CPU, any time:** the 2.1 error anatomy of `10_todo.md` (where S5's missing 38% of gold mentions go, and how many "distractors" are unannotated true mentions). It costs no GPU and decides whether abstention is a model problem or an annotation-convention problem before you spend GPU hours on 3.3.
4. Blocked on code, not on you: 1.1 redo (C2), 1.3 vLLM arms (C1). 5.1b 10/20 shots can be retried now with `PLACEMENT = "model"`.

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
- **3.1:** four conditions on identical chunks: isolated, lead, retrieved, full. Check full-context prompts fit the context window at 5 shots (prompt truncation already bit once).
- **3.3:** two-pass (deal tuple, then mention tagging conditioned on it); build after 3.1 to reuse retrieval/prompt code.

### Phase 3: scale and statistics (4.1, writing)
- Re-score finalists on the **full 754-doc FOLD_5** (hours with vLLM, not days).
- **4.1:** first pass done on 11 existing systems (2026-12-03). Re-run as Panel S+ once new systems exist (1.1 redo, LoRA arms, detect-then-type, context variants), ideally on the full fold, and with full-data RoBERTa inside the tested panel.

## Gates (decide before continuing)

| After | Question | If yes / if no |
|---|---|---|
| Phase 1 | Does a LoRA model match RoBERTa on typed F1? | yes: story changes from "encoder wins" to "encoder wins on cost"; settle the framing before writing |
| 2.1 oracle test | Do oracle candidates give only a small gain over the current pipeline? | **Observed 2026-12-03 (recorded 12-15): no, the gain is large** (+59.0 points, S4 - S3). So the literal "small gain" branch does not apply. Reading: 46.6 of the 59 points are lost to NONE handling even with every gold span present (S4 - S5), 12.4 to missed spans (S5 - S3). The gate wording is ambiguous; my reading is that the next lever is abstention / candidate precision, not role assignment and not detector thresholds (flat grid). 2.2 therefore means fine-tuning or a new candidate source, not threshold tuning |
| 5.1b rerun | Is the LLM curve flat by 10 shots? | decides the second half of H5.1; seeds still decide the crossover, consider the full-fold re-score |

## Risks

- **Compute:** T4 only, 12 h Kaggle cap, no bf16/FA2. Every run must be resumable (existing runner already is).
- **Noise:** 100-doc CI ±3 points; use the full fold for any decision between systems within a few points.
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
| Planned (not measured) | 10-shot prompt ~9,180 tokens, 20-shot ~17,530 tokens per chunk |
