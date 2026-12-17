# 02 · Experiment log: what was run, what came out, what it changes

## Tally

| | Count |
|---|---|
| Experiment notebooks executed | **12**: 1.4, 5.1a, 1.1, 1.1a, 5.1b, 1.3, 4.1, 4.2, 2.1, **3.1, 3.3, 1.2 (attempt, no result)** |
| Fully complete | 7 (1.4, 5.1a, 1.1, 4.1, 2.1, 3.1, 3.3) |
| Partial | 4 (1.1a: RoBERTa int8 arm failed; 5.1b: 10- and 20-shot levels did not run; 1.3: both vLLM arms failed; 4.2: G1 spot check and H4.2c human rating not filled) |
| Failed | 1 (**1.2**: smoke test passed, full LoRA training OOM in all four attempts, no evaluation) |
| Pre-registered hypotheses with a verdict | 1.4 (H1 supported, H2 **refuted**, H3 descriptive), 5.1a (H5.1a-1 supported), 1.1 (supported under the written rule, weakly), 1.1a (**not supported / mixed**), 5.1 (**undecided**), 1.3 (**not supported**, HF only), H4.1a (**supported**), H4.2a (**supported**, both lines; alias merge not yet spot-checked), H4.2c (not run), 2.1 (H2.1a **undecided**, H2.1b **not supported**, H2.1c descriptive), **3.1 (exploratory, not registered: H3.1a/b NOT SUPPORTED, H3.1c UNDECIDED), 3.3 (H3.3a SUPPORTED marginal, H3.3b SUPPORTED, H3.3c descriptive)**; 1.2 has no verdict |
| LLM runs (distinct) | **34**: 3 (1.4: A, B-oracle, B-stage1) + 3 (1.1: 3B/7B/14B) + 4 (1.1a: 3B fp16 re-run, int8, NF4, FP4) + 4 (5.1b: 0/1/3/5-shot nocap) + 1 (1.3: `..._nocap_hf_batched`) + 8 (2.1: S2, S3, S5 on the FOLD 5 sample; 5 dev runs on 100 FOLD 4 documents; S0 and S4 are reused from 5.1b and 1.4) + **7 (3.1: five oracle conditions, two realistic, all NF4 model-parallel)** + **4 (3.3: fp16 `ctx-isolated-oracle`, `tuple-gold-oracle`, `t0-t30w200`, `tuple-pred-t30w200`)**; the pass-1 tuple outputs are a JSONL artifact, not a run. 4.1/4.2 made no new runs (CPU re-scoring). The distinct ids in the folders also include `t14`, precision and 1.3 variants of the same configurations (see F15). **1.2 produced a 6-step smoke adapter only, not an evaluated run** |
| RoBERTa runs | 26: 21 (5.1a: 7 sizes x 3 seeds) + 5 (1.1a precision arms of seed 13: fp32, fp16, fp16-bs3, NF4, FP4) |
| Failed runs | 2.1: the first data-parallel attempt crashed (`worker 0 failed`, traceback not kept) so every 2.1 LLM run is model-parallel; RoBERTa int8 (`cublasLt ran into an error!`, not investigated); 5.1b 10-shot (`RuntimeError: data-parallel worker 0 failed:`, traceback lost); 20-shot not attempted; **1.2: 3 of 4 smoke attempts and 4 of 4 full attempts OOM (tracebacks kept in `notebooks/1_2/workspace/artifacts/*/logs`); 3.1 G0: the 10,000-token probe OOMed (log kept)** |
| Hypotheses in scope (10: 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3) | **all ten attempted**: 1.4, 1.1 (with caveats), 1.3 (HF only), 2.1 (undecided / not supported), 3.1 (not supported), 3.3 (supported, marginal), 4.1, 4.2 (partial); 5.1 half-done (5.1a done, 5.1b partial); 1.2 attempted, no result. The other 13 of the 23 are out of scope (see `05_roadmap.md`) |
| Not in the hypotheses doc | 1.1a (added after the 1.1 confound was found) |

Order of execution (git, then Kaggle log timestamps for the last three): 1.4 (11-29) -> 5.1a (11-30) -> 1.1 (11-30) -> 1.1a (12-01) -> 5.1b (12-01) -> 1.3 (12-02) -> 4.1, 4.2, 2.1 (12-03; 2.1's README written 12-15) -> **1.2 attempt (12-15, morning), 3.1 (12-15, afternoon), 3.3 (12-16)**; READMEs of 1.2, 3.1, 3.3 written 12-17.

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

## 1.3 · Serving cost  (done, partial) `notebooks/1_3`

**Question.** Does better serving (HF batching, vLLM with and without prefix caching) shrink the LLM/encoder cost ratio by at least 10x? **Design.** Qwen2.5-3B fp16, real 5-shot, 100 docs, 2 x T4; RoBERTa-base inference on GPU and CPU as the reference. One timing repeat.
**Outcome.** HF unbatched 41.6 s/doc (GPU-seconds), HF batched 23.1; RoBERTa GPU 0.025, CPU 2.5. Ratio against GPU RoBERTa 1,672x before, 928x after (shrink 1.8x); against CPU RoBERTa 116x. Batched F1 0.218 vs 0.216, non-inferior, 95.8% mention agreement. Both vLLM arms failed at start-up (`03_findings_and_trust.md` F12, F16: daemonic data-parallel workers).
**Verdict.** NOT SUPPORTED (shrink < 10x), **for HF only**. Nothing is known about vLLM.
**Caveats.** One repeat, so the range has zero width; prices are assumptions (the ratio does not depend on them on the same GPU type). Hypothesis document: `notebooks/1_3/README.md`; numbers in `workspace/results/1.3_summary.json`.

---

## 4.1 · Rank stability across scoring protocols  (done) `notebooks/4_1` (README there)

**Question.** Does the choice of protocol (typed exact, relaxed, unique) reverse the order of two systems beyond resampling noise? **Design.** CPU re-scoring of committed runs (spec `09_...`, prereg `workspace/prereg/4.1-4.2.md`, committed in `eeed479` before the run, still labelled DRAFT). Panel S: 11 systems on the 100-doc sample (8 Format A/B Qwen runs, RoBERTa at 50/100/250 docs as seed means), chosen by typed exact F1 between 0.10 and 0.50. Controls: Panel F (S + RoBERTa 500/1,000/2,270, 14 systems), Panel R (RoBERTa 4 sizes x 3 seeds, full FOLD_5), negative controls N_llm (one 3B configuration served three ways) and N_enc (one RoBERTa at three precisions). Paired contrast c = [X(A)-X(B)] - [Y(A)-Y(B)], B = 20,000, BH-FDR q = 0.05 per family. Runtime 99 s.
**Gates.** G0 regression of 30 committed F1 values: passed. G3 null check and both negative controls: clean (0 tier-(ii) reversals).
**Outcome.**

| Result | Number |
|---|---|
| Panel S, typed family | 165 contrasts; tier (i) point reversals 22, **tier (ii) BH-significant 20**, tier (iii) both deltas significant 6; max CI half-width 0.046 |
| Where the 20 are | 18 cross-family (16 Format A and 2 Format B LLM vs RoBERTa n50/n100/n250), 2 within-LLM (3B 1-shot vs Format B GLiNER); 19 of 20 involve `unique` |
| Direction | `unique` lifts Format A LLMs relative to RoBERTa, e.g. 14B NF4 exact 0.246 vs RoBERTa-n100 0.315, unique 0.532 vs 0.335 (confirms F14) |
| H4.1b shares of tier (ii) | cross-family 25% (18/72), within-LLM 2.4% (2/84), within-encoder 0/9 (S) and 1% (2/198, Panel R: n1000 vs n2270 seeds, deltas under 1 point) |
| Kendall tau-b, Panel S | exact-relaxed 0.93 [0.82, 1.00]; exact-unique **0.64 [0.45, 0.75]**; relaxed-unique 0.64 [0.38, 0.71] |
| Kendall tau-b, Panel R / F | R: 0.94 / 0.97 / 0.91; F: 0.96 / 0.78 / 0.78 |
| Untyped sensitivity family | supported (24 tier-(ii)) |
| Strict normalisation (legal suffixes stripped) | 17 of the 19 `unique` reversals survive |

**Verdict.** H4.1a SUPPORTED (tier-(ii) reversal present, negative controls clean). H4.1b: reversals concentrate in cross-family pairs (exploratory). H4.1c descriptive.
**Impact.** A Format A LLM vs encoder comparison is protocol-dependent: `exact` punishes propagation, `unique` forgives it. Any paper table must name the protocol and should show both. Within RoBERTa the protocols agree.
**Caveats.** The encoders in Panel S are small-data RoBERTa (inclusion rule), never full-data; Panel S uses the confounded 1.1 runs (capped, NF4) as systems; `unique` uses the placeholder `default_normalise`; 100 documents.

---

## 4.2 · Deal-level tuple metric  (done, partial) `notebooks/4_2` (README there)

**Question.** Does a deal-level score (buyer, target, seller per document) rank systems differently from mention-level F1? **Design.** `utils/deal_metric.py`: entity keys = normalised strings minus leading "the" and legal suffixes, generic references stop-listed, aliases merged by token prefix; D1 = slot-level micro-F1 over clusters, D2 = strict tuple (every slot exact), D3 = core tuple (buyer + target). Same panels, bootstrap and BH as 4.1 (Family D: D1 vs typed exact, D1 vs typed unique). Runtime 67 s.
**Gates.** G0 (18 values) passed. G1 alias audit: 310 merged pairs on FOLD_4 gold, **spot check not filled** (status "pending", alias merge kept provisionally). G3 negative controls clean. G5: 917 disagreement cases over 55 pairs (passed, so H4.2c is eligible).
**Outcome.**

| Result | Number |
|---|---|
| Format A oracle, full FOLD_5 | exact 0.483, unique 0.996, **D1 0.994**, D2 0.975, D3 0.981 |
| H4.2a, Family D | 110 contrasts, **11 tier-(ii)**: 9 vs typed exact (all LLM vs RoBERTa-n100/n250, LLM favoured by D1), 2 vs typed unique (both involve 3B 1-shot) |
| D1 per system | LLMs 0.26 (0-shot) to **0.69** (14B NF4); RoBERTa n50/n100/n250 0.18 / 0.43 / 0.60 |
| D2 strict per system | 0.02 to 0.33 (14B best); RoBERTa-n250 0.29 |
| D2 on docs with all three slots filled (12 docs) | RoBERTa 0 at every size; LLMs 0 to 0.50 (tiny n) |
| Kendall tau-b, Panel S | D1-exact 0.60 [0.38, 0.67]; **D1-unique 0.89 [0.64, 0.93]**; D2-D1 0.85 |
| H4.2c | human rating sheet built (60 cases, `artifacts/4.2c_rating_sheet.html`), `4.2c_answers.csv` empty: NOT RUN |

**Verdict.** H4.2a SUPPORTED against exact and (incrementally) against unique. H4.2b descriptive. H4.2c not run.
**Impact.** The deal view is close to `unique` with three roles: most of its "new" ranking comes from forgiving occurrence expansion, not from deal structure. The incremental claim over `unique` rests on 2 contrasts. The 0.483 ceiling is an exact-protocol artefact (the oracle scores 0.994 D1).
**Caveats.** A deal pools a document's mentions (no buyer-target links in BUSTER); alias rule heuristic and not spot-checked; placeholder normalisation; per-slot cells small at 100 docs.

---

## 2.1 · Detect-then-type  (done, hypothesis not supported) `notebooks/2_1` (README there)

**Question.** Does a tuned GLiNER detector plus an LLM that only assigns a role or `NONE` (Format B) beat Format A 5-shot? **Design.** Qwen2.5-3B fp16, 5 shots, 100 FOLD 4 documents for all tuning (detector grid 4 thresholds x 2 windows, then dev LLM runs choose configuration and S2-vs-S3), freeze to `decisions/2.1_frozen.json`, then FOLD 5 arms S2, S3, S5 once each (S0 Format A and S4 gold spans reused). All new runs model-parallel (`mp`).
**Outcome.**

| Result | Number |
|---|---|
| S3 (frozen: window 200, thr 0.3, NONE-aware shots) vs S0 Format A, typed F1 | 0.220 vs 0.216: **+0.4 [-3.2, +3.8]** (rule: >= +2 and CI lower bound > 0) |
| Spurious per gold mention | S3 1.99 [1.72, 2.30]; Format A 2.67; target 1.3 |
| S4 gold spans / S5 gold + ~25 distractors | 0.810 / 0.344; NONE rate on distractors 0.49 |
| Decomposition | NONE cost with perfect recall (S4 - S5) +46.6 [41.2, 51.9]; missed-span cost (S5 - S3) +12.4 [9.6, 15.6]; NONE-aware shots (S3 - S2) +4.0 [0.9, 6.8] |
| Detector grid (dev) | recall 0.53-0.66, precision 0.12-0.14, span-F1 0.202-0.222: flat across thresholds |
| H2.1c | S3 - RoBERTa(n=100, seed mean) = -9.6 [-12.7, -6.1] |

**Verdict.** H2.1a UNDECIDED, H2.1b NOT SUPPORTED, H2.1c descriptive.
**Impact.** The oracle test of the roadmap gate says role assignment is not the weak step when the span is right (0.81), but the model cannot reject wrong candidates even when the right one is present. The problem moves from "LLM over-generates" to "LLM does not abstain"; a better detector alone cannot fix that (flat grid, recall capped near 0.6).
**Caveats.** One 3B model, one deterministic run per arm, 100 documents. The primary contrast S3 - S0 crosses placements (model-parallel vs data-parallel). Detector windows (150-200 words) differ from LLM chunks (500 words). Distractors may include real but unannotated companies. S5 recall is 0.618, so "perfect recall" refers to span presence, not to correct roles.

---

## 3.1 · Retrieved deal-relevant context  (done, exploratory, hypothesis not supported) `notebooks/3_1` (README there)

**Question.** Does text from outside the 500-word chunk (lead, retrieved deal sentences, random control, full document) fix role assignment, and is any gain content or length? **Design.** Qwen2.5-3B, **NF4 4-bit weights, fp16 compute, model-parallel**, Format B, 3 shots (same isolated shots in every arm; only the query gets context), 100 FOLD 5 docs. Oracle-span arm (5 conditions) and realistic arm (frozen 2.1 detector, isolated vs retrieved). `ALLOW_UNREGISTERED = True`: **not pre-registered**. Compute about 4.7 GPU-hours (derived).
**Outcome.**

| Result | Number |
|---|---|
| Oracle typed F1: isolated / lead / retrieved / random / full | 0.610 / 0.613 / 0.577 / 0.598 / 0.581 |
| H3.1a retrieved - isolated | **-3.3 [-7.7, +1.1]** NOT SUPPORTED |
| Realistic arm, retrieved - isolated | **-2.2 [-4.1, -0.4]** (0.198 vs 0.176), NOT SUPPORTED |
| H3.1b retrieved - random | -2.1 [-5.1, +1.1] NOT SUPPORTED |
| H3.1c retrieved - full | -0.4 [-5.7, +4.8], epsilon 5.2, token ratio 0.80: UNDECIDED (the 0.5 ratio is unreachable: shots dominate the prompt) |
| Wrong-role errors vs isolated | lead -3, retrieved +34 [+14, +54], random +28, full +25 |
| G1 facts | 61% of chunks are non-first; 12% of gold mentions after the first chunk; lead covers 81% of BUYING/ACQUIRED |
| G0 probe | 512 to 7,880-token prompts served; 10,000 tokens OOM (peak 14.28 GiB) |

**Verdicts.** H3.1a, H3.1b NOT SUPPORTED; H3.1c UNDECIDED. **Impact.** Closes the "more context" lever for this 3B set-up and suggests (derived) that extra text raises wrong-role errors while lowering abstention. Together with 2.1, the remaining failures are detection and abstention. **Caveats.** NF4 (F25: fp16 scores 6.5 points higher on the same prompts), one model, hand-written retriever, exploratory, parse failures 18-25% of oracle-arm chunks, `ctx_winner` field is not a result.

---

## 3.3 · Two-pass LLM, deal tuple first  (done, H3.3a marginal) `notebooks/3_3` (README there)

**Question.** Does a document-level deal tuple (pass 1) written once and used as a hint (pass 2) improve mention labelling, and is the tuple itself accurate? **Design.** Qwen2.5-3B **fp16, data-parallel**, 3 shots in both passes, 100 FOLD 5 docs, frozen 2.1 detector. Retro CPU check; kill-switch T-gold - T0 on oracle spans; pass 1 (150 lead words + 3 best deal sentences, 3 shots); arms T0-s1 and T-pred.
**Outcome.**

| Result | Number |
|---|---|
| Retro tuple F1 (saved runs): Format A / Format B stage 1 / RoBERTa n=100 | 0.512 / 0.406 / 0.370; Format A - RoBERTa **+14.2 [+8.2, +20.5]** |
| Kill-switch | T0 0.675, T-gold 0.742, bound **+6.7 [+2.3, +11.1]**: passed |
| Pass 1 | tuple F1 **0.591 [0.545, 0.638]**, P 0.557, R 0.630, 0/100 parse failures, 187,106 prompt tokens |
| H3.3a (stage-1 spans) | T0-s1 0.222 vs T-pred 0.250: **+2.8 [+0.0, +5.9]** SUPPORTED, marginal |
| H3.3b | pass 1 minus Format A +7.9 [+2.3, +13.4], minus Format B +18.5 [+13.2, +24.1], minus RoBERTa n=100 +22.1 [+17.1, +27.3]: SUPPORTED |
| H3.3c | gold name in tuple: 167/339 correct (49%); not in tuple: 27/135 (20%) |

**Impact.** Moves the LLM-vs-encoder story from mentions to deals: with the right metric the LLM is ahead of a *small-data* RoBERTa, and a one-call tuple is the strongest deal source tested. The mention-level gain of the hint is small, capped by detector recall (0.618) and 869 spurious predictions. **Caveats.** RoBERTa comparator is n=100, not 2,270; 3.3's tuple metric is not 4.2's D1; lower bound of H3.3a is at the rounding edge and unrounded values were not saved; one deterministic 3B run; pass-2 shots carry gold tuples while queries carry predicted ones; the retro message "within 3 points" understates a +14.2 lead.

---

## 1.2 · LoRA-tuned LLM vs RoBERTa  (attempted, no result) `notebooks/1_2` (README there)

**Question.** Does a LoRA-tuned LLM trained on the same 2,270 documents match RoBERTa on ACQUIRED and SELLING at much higher cost? **Design.** Qwen2.5-**1.5B**-Instruct, fp16 LoRA r16 on seven projections, Format C, effective batch 16, micro-batch 2, max length 2,560, one seed; fallback chain DDP mb2, DDP mb1, model-parallel mb2, model-parallel mb1.
**Outcome.** Format C round-trip ceiling **1.000**. Smoke test (96 chunks, longest 1,835 tokens): three attempts OOM, **model-parallel mb1 passed** (6 steps, val loss 0.0507, ~825 tokens/s). Full run (5,674 chunks, longest 2,549 tokens): **four OOMs, no step**; `oom.json`: 1.44 GiB requested with 122 MiB free. No merge, inference, score or verdict. **The notebook pins `cecf5f1` (old worker); the 1.44 GiB equals fp32 logits of the longest sequence (derived); the length gate and time estimate were vacuous (BatchEncoding length bug).**
**Impact.** No change to any verdict. Establishes that the Format C pipeline is lossless, the current worker's fixes are still untested on a GPU, and one full run needs about 4.9 h (derived) at the observed speed. **Caveats.** Do not cite as a LoRA result; 1.5B not 3B; see the README's next steps.

---

## Cross-experiment dependencies

`1.4` decision file (chosen format, sample ids, shot order) -> read by 1.1, 1.1a, 5.1b.
`5.1a` runs -> read by 1.1 (reference), 1.1a, 5.1b (crossover).
`1.1` runs/summary -> read by 1.1a, 5.1b.
`1.1`, `1.3`, `1.4`, `1.1a`, `5.1a`, `5.1b` runs and results tables -> read by 4.1 and 4.2 (panel systems and G0 reference values in `prereg/4.1-4.2_panels.json`).
`1.4` and `5.1a`/`5.1b` outputs -> read by 2.1; `2.1` frozen detector, dev ids and detector caches -> read by 3.1 and 3.3 (both run); `3.1_summary.json` -> restored by 3.3 (3.3 re-ran its own fp16 `isolated` control because 3.1's run is NF4 model-parallel); `1.3` summary, RoBERTa n=2,270 runs and few-shot runs -> restored by 1.2.
Each notebook restores these from committed `notebooks/<id>/workspace` on Kaggle; **push before cloning**.
