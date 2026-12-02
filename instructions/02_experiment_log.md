# 02 · Experiment log: what was run, what came out, what it changes

## Tally

| | Count |
|---|---|
| Experiment notebooks executed | **5**: 1.4, 5.1a, 1.1, 1.1a, 5.1b |
| Fully complete | 3 (1.4, 5.1a, 1.1) |
| Partial | 2 (1.1a: RoBERTa int8 arm failed; 5.1b: 10- and 20-shot levels did not run) |
| Pre-registered hypotheses with a verdict | 1.4 (H1 supported, H2 **refuted**, H3 descriptive), 5.1a (H5.1a-1 supported), 1.1 (supported under the written rule, weakly), 1.1a (**not supported / mixed**), 5.1 (**undecided**) |
| LLM runs (distinct, 100-doc sample) | 14: 3 (1.4: A, B-oracle, B-stage1) + 3 (1.1: 3B/7B/14B) + 4 (1.1a: 3B fp16 re-run, int8, NF4, FP4) + 4 (5.1b: 0/1/3/5-shot nocap) |
| RoBERTa runs | 26: 21 (5.1a: 7 sizes x 3 seeds) + 5 (1.1a precision arms of seed 13: fp32, fp16, fp16-bs3, NF4, FP4) |
| Failed runs | RoBERTa int8 (`cublasLt ran into an error!`, not investigated); 5.1b 10-shot (`RuntimeError: data-parallel worker 0 failed:`, traceback lost); 20-shot not attempted |
| Hypotheses (of 23 in the hypotheses doc) addressed | 1.4 and 1.1 (with caveats); 5.1 half-done (5.1a done, 5.1b partial); the other 20 not started (see `05_roadmap.md`) |
| Not in the hypotheses doc | 1.1a (added after the 1.1 confound was found) |

Order of execution (git): 1.4 (11-29) -> 5.1a (11-30) -> 1.1 (11-30) -> 1.1a (12-01) -> 5.1b (12-01).

---

## 1.4 · Output format and label propagation  (done) `notebooks/1_4`

**Question.** Does the `{text,label}` + propagate-to-all-occurrences contract cap LLM accuracy, and does a mention-level format (Format B) fix it?
**Design.** (1) Oracle: gold annotations pushed through Format A post-processing, full FOLD_5 (754 docs), with *expand* vs *collapse-on-gold-spans* variants. (2) Exposure of same-string/two-role conflicts. (3) Controlled format comparison, Qwen2.5-3B bf16, 5-shot, 100 docs: Format A vs B-gold-spans vs B-GLiNER-spans (threshold 0.3). Cost: about 5.5 GPU-hours on one T4.
**Outcome.**

| Result | Number |
|---|---|
| Perfect-LLM ceiling under Format A (expand) | **0.483** typed F1 (CI 0.470-0.498); precision 0.319, recall 0.991 |
| Same, collapse on gold spans only | 0.996 (so role conflicts alone cost about 0.4 point) |
| Cause | 8,754 *spurious* predictions from copying labels to unannotated occurrences; only 18 wrong-role |
| Role conflicts (same string, two gold roles) | 17/754 docs (2.3%), 41/4,163 mentions (1.0%) |
| Format A (3B, 100 docs) | 0.215 [0.186, 0.246]; parse failures 5.7% |
| Format B, gold spans (leaks answer) | 0.810; untyped 0.958 |
| Format B, GLiNER spans (realistic) | **0.180**; difference to A **-3.5 points [-6.6, -0.4]**; parse failures 13.6% |
| GLiNER stage 1 | finds 61.8% of gold spans exactly, 23.2 candidates per doc |

**Verdicts.** H1 (propagation caps F1) supported. H2 (mention-level format helps by >= 2 points) **not supported**. Decision file: `chosen_format: "A"`.
**Impact.**
- Reframes the "LLM over-generation" story: much of it is a **pipeline artifact** (occurrence expansion), not model confusion. Role assignment given the right span is nearly solved (untyped 0.958 with gold spans on a 3B).
- Every Format A result is **structurally capped at 0.483 on the full fold**; RoBERTa (0.709) is not. So an LLM-vs-encoder comparison under Format A is not apples to apples. This constrains 1.1 (done), 1.2 (LoRA arm design) and 2.1.
- Span detection (stage 1 recall 61.8%) is the bottleneck of any detect-then-type design. 2.1 needs a better detector (tuned on FOLD_4).
**Caveats.** One 3B model, one run; GLiNER threshold untuned; parse failures count as misses; the ceiling depends on the propagation convention (`propagation.py`) and should be checked against annotation guidelines; the 0.483 is on the full fold, the 0.499 on the sample.

---

## 5.1a · RoBERTa learning curve  (done) `notebooks/5_1a`

**Question.** How many labelled documents does RoBERTa-base need? **Design.** Sizes 25/50/100/250/500/1,000/2,270 x seeds 13/21/42 = 21 runs, nested subsets per seed, identical hyper-parameters, tested on full FOLD_5. About 4.8 h wall-clock on 2xT4 (8-29 min per run).
**Outcome (mean of 3 seeds, full fold).**

| Train docs | 25 | 50 | 100 | 250 | 500 | 1,000 | 2,270 |
|---|---|---|---|---|---|---|---|
| Typed F1 | 0.000 | 0.111 | 0.322 | 0.434 | 0.639 | 0.699 | **0.709** |
| Seed s.d. | 0 | 0.173 | 0.139 | 0.065 | 0.029 | 0.004 | 0.010 |

- Monotone (H5.1a-1 supported). Steepest 250 -> 500 (+20.6), flat after 1,000 (+1.0 for 2.3x data).
- At 25 docs **nothing was learned** (all three seeds predict nothing). At 100 docs seeds range 0.238-0.483.
- SELLING and REVENUE stay at exactly 0 F1 up to 250 docs, jump at 500 (49.0, 60.3). Wrong-role errors peak at 703 (100 docs) and fall to 95 at full data; remaining errors are span finding: at full data 76.0% exact, 7.8% boundary, 13.9% missed, plus 1,177 spurious (0.28 per gold mention).
**Impact.** Provides the encoder reference (0.709 full fold; 0.680 on the 100-doc sample) used by everything else, and the data-efficiency half of 5.1. Shows over-prediction is not LLM-only, just 10x rarer in RoBERTa.
**Caveats.** Fixed epoch budget confounds data size with compute (small sizes are a *lower bound*; 9/21 runs hit the extended 10-epoch rule, 7 of those still at the last epoch); checkpoint chosen by val loss not F1; 755-doc validation set is unrealistically large for the small-data end; the prereg file was written by the notebook at run time, not committed earlier.

---

## 1.1 · Model-size sweep  (done, confounded) `notebooks/1_1`

**Question.** Does a bigger few-shot LLM close the gap? **Design.** Qwen2.5 3B (fp16, data-parallel), 7B and 14B (**4-bit NF4**, model-parallel), Format A, 100 docs, "5-shot" with a **3,072-token prompt cap** and **256 max new tokens**. RoBERTa reference = full-data mean of 3 seeds scored on the same documents.
**Outcome.**

| System | Typed F1 [95% CI] | Precision | Recall | Spurious per gold mention | s/doc |
|---|---|---|---|---|---|
| Qwen 3B (fp16) | 0.217 [0.183, 0.252] | 0.159 | 0.343 | 1.7 | 6.8 |
| Qwen 7B (NF4) | 0.217 [0.189, 0.248] | 0.145 | 0.432 | 2.4 | 21.2 |
| Qwen 14B (NF4) | 0.246 [0.217, 0.277] | 0.155 | 0.590 | 3.1 | 49.4 |
| RoBERTa (2,270 docs) | **0.680** [0.638, 0.722] | 0.640 | 0.727 | 0.3 | n/a |

Paired gap to RoBERTa: -46.3, -46.3, -43.4 points, all CIs exclude 0. Size buys **recall, not precision**. Gains concentrate in rare roles (14B legal advisor 88.9 F1 vs RoBERTa 65.0 on 13 mentions); buying/selling/acquired stay at 10-26 F1 for all sizes.
**Verdict.** Supported under the written rule, but condition (a) "F1 does not fall with size" passed on a +0.04-point step: the rule had no tolerance. The conclusion rests on (b) gap and (c) spurious rate.
**Impact.** Answers "the gap is not a size problem at 3-14B" for this prompt/format, and surfaces the 3 confounds that drove 1.1a and the 5.1b redesign.
**Caveats (do not skip).**
1. **"5-shot" held about 2 examples** (`shots_kept_hist`: 2 examples for 221/245 chunks, 3 for 23, 1 for one). Never cite as 5-shot.
2. 7B and 14B are 4-bit; the 3B->7B->14B trend is **not interpretable as pure size** (1.1a).
3. No 32B result; no full-fold extension (no model "competitive"); executed notebook is missing from the folder.

---

## 1.1a · Weight-precision ladder  (done, partial) `notebooks/1_1a`

**Question.** Holding the model fixed, how much do predictions and F1 change with fp32/fp16/int8/NF4/FP4? **Design.** RoBERTa seed 13 on full FOLD_5 and Qwen2.5-3B on the 100-doc sample (same capped set-up as 1.1), noise arms = re-run / other batch size.
**Outcome.**

| 3B arm | F1 | Delta vs fp16 | Mention agreement with fp16 | Parse failures |
|---|---|---|---|---|
| fp16 | 0.217 | | 100% | 1.6% |
| int8 | 0.194 | -2.4 [-5.4, +0.7] | 43.8% | 7.3% |
| NF4 | 0.212 | -0.5 [-3.5, +2.9] | 29.2% | 15.9% |
| FP4 | 0.160 | **-5.8 [-9.0, -2.7]** | 25.5% | 11.4% |

RoBERTa: fp32 vs fp16 free (+0.01); NF4 -0.71 (not significant), FP4 -1.98 (significant); 99.8% of word-level tags unchanged under NF4 but 25% of exact mentions differ. int8 arm crashed.
**Verdict.** Not supported as a whole (3B violates the "no gain" condition: NF4 > int8 by 1.85 points, noise-sized); RoBERTa int8 missing, so strictly "not supported or mixed".
**Impact.** **F1 hides prediction churn**: 56-75% of the 3B's mentions change under quantisation while F1 barely moves. Explains why 1.1's size trend is uninterpretable and motivates reporting mention agreement everywhere. Quantisation also makes outputs longer and less parseable.
**Caveats.** Tolerance 0.005 is far below the 100-doc CI (about ±3), so rule (c) tested ordering of point estimates; the LLM noise arm is 0 by construction (identical re-run); bitsandbytes only (no AWQ/GPTQ); RoBERTa single seed.

---

## 5.1b · LLM shots curve and crossover  (done, partial) `notebooks/5_1b`

**Question.** Where does RoBERTa overtake a few-shot LLM, and does the LLM saturate by 10 shots? **Design.** Qwen2.5-3B fp16, Format A, **uncapped** prompts, 768 new tokens, shots 0/1/3/5 (10 failed, 20 skipped), 100 docs; RoBERTa from 5.1a re-scored on the same docs. 67 minutes for four levels.
**Outcome.**

| Shots | 0 | 1 | 3 | 5 |
|---|---|---|---|---|
| Typed F1 | 0.115 | 0.186 | 0.205 | 0.216 |
| Precision / recall | 0.116/0.114 | 0.138/0.284 | 0.141/0.373 | 0.141/0.461 |
| Spurious (542 gold) | 425 | 891 | 1,148 | 1,447 |
| Seconds per doc | 4.4 | 4.8 | 10.0 | 20.8 |

- Only the first step (+7.1) is clearly real (step CI about ±3.2). More shots buy recall, not precision.
- **Crossover:** RoBERTa seed-mean beats the 5-shot LLM from 100 docs (+10.0 [+6.1, +13.7]), 10.4 points *below* at 50 docs. **Fragile:** per seed at 100 docs +1.5 [-2.8,+5.4], +3.2 [-0.9,+7.0], +25.2 [+20.4,+30.0]; only seed 42 is significant. Quote "between 50 and 100 documents, seed-dependent".
- Mention churn between shot levels is large (identical: 11.9%, 40.0%, 41.7%); serving noise (1.4 run vs new 5-shot) is small (82% identical, ΔF1 -0.1).
- Legal advisor is the one role where the 5-shot LLM (F1 67) matches full-data RoBERTa (65).
**Verdict.** **Undecided.** Half 1 holds; half 2 (LLM flat by 10 shots) untestable. The notebook printed "SUPPORTED (INCOMPLETE)" while the JSON says `supported:false`; neither is a result. The printed "saturation = 5" is a **bug**: `sat = next((...), KS[-1])` falls back to the last level run.
**Impact.** Gives the data-efficiency crossover and the cost-of-shots curve; confirms 1.1/1.4 numbers are not interchangeable with real 5-shot runs; first measured cost data (20.8 s/doc at 5 shots on HF), which makes a full-fold LLM run about 4.4 h per configuration and motivates vLLM + prefix caching.
**To finish.** See `05_roadmap.md` Phase 0 item 1.

---

## Cross-experiment dependencies

`1.4` decision file (chosen format, sample ids, shot order) -> read by 1.1, 1.1a, 5.1b.
`5.1a` runs -> read by 1.1 (reference), 1.1a, 5.1b (crossover).
`1.1` runs/summary -> read by 1.1a, 5.1b.
Each notebook restores these from committed `notebooks/<id>/workspace` on Kaggle; **push before cloning**.
