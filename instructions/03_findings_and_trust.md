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

## Lessons the project already wrote down (keep applying)

1. At 100 docs the CI is ±3 points: do not interpret differences of a few points.
2. Pre-registered tolerances must be larger than the CI of the data they apply to.
3. Report mention agreement next to F1; F1 hides churn.
4. Audit effective settings (`shots_kept_hist`, output-cap share, parse failures) before naming a run.
5. Give all seeds, not only the mean, when a rule can flip on a seed.
6. Small-size RoBERTa numbers are a lower bound (fixed epochs).
