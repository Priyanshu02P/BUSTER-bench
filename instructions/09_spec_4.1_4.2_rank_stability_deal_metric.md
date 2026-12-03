# 09 · Spec: hypotheses 4.1 (rank stability across scoring protocols) and 4.2 (deal-level tuple metric)

**Status:** RUN on real data 2026-12-03 at commit `eeed479` (prereg committed in that commit, before the run). Results: `notebooks/4_1/workspace/results/4.1_summary.json` (H4.1a SUPPORTED) and `notebooks/4_2/workspace/results/4.2_summary.json` (H4.2a SUPPORTED on both lines; G1 spot check pending; H4.2c not run). Summaries in `02_experiment_log.md`. The folder `notebooks/4_1_4_2/` named below was later split into `notebooks/4_1/` and `notebooks/4_2/`; the notebooks' paths were updated to match. Design first written 2026-12-03 against HEAD `00c324b`.
**Tags:** `[M]` measured (a committed file or log says so) · `[D]` derived (my arithmetic or reading, not run) · `[P]` proposed.
The sections below were written before the run and are kept as the design record; `[M]` tags there refer to files committed before 4.1/4.2 ran.

## 0a. Implementation status (2026-12-03)

| Item | Where | State |
|---|---|---|
| K1 deal metric | `utils/deal_metric.py` (v1.0.0) + `utils/test_deal_metric.py` (9 tests) | done, CPU-tested |
| K2 rank stability | `utils/rank_stability.py` (v1.0.0) + `utils/test_rank_stability.py` (8 tests) | done, CPU-tested |
| Panels (section 3) | `notebooks/{4_1,4_2}/workspace/prereg/4.1-4.2_panels.json` (identical copies): S (11), F (14), R (12), N_llm (3), N_enc (3); each system carries the committed typed exact F1 that G0 regresses against | frozen draft |
| Prereg (G4) | `notebooks/{4_1,4_2}/workspace/prereg/4.1-4.2.md` | committed in `eeed479` before the run; text still says DRAFT; defaults for decisions 1-5 |
| K4 notebooks | now `notebooks/4_1/4-1-rank-stability-across-scoring-protocol.ipynb`, `notebooks/4_2/4.2_deal_metric.ipynb` | executed on real data 2026-12-03; internal paths updated to the new folders afterwards |
| K5 G0 regression | in both notebooks; also the Format A oracle exact ceiling (0.482904) in 4.2 | done |
| K7 docs | `00`, `03`, `04`, `05`, `07` updated | done |
| K9 CR-insensitive ids | `data.sample_docs` already strips every line (read 2026-12-03) | no change needed |
| K8 vLLM daemonic workers | outside 4.1/4.2 | **not done** |

**How the notebooks behave.** Both run top to bottom with no on/off switches (no "allow unregistered" or "run full" flags). Before anything slow, a **preflight** cell checks that every file is present and raises one error listing all missing files. That covers every run folder's `predictions.csv` and `meta.json`, the reference tables, `sample_ids.txt` and the prereg. Gates that fail on their own evidence stop the notebook: G0 regression in Panel S/F, the selftests, G2 unit tests, the G3 null check, and the oracle ceiling. A failed negative control does not stop the run; it turns the verdicts into "NO VERDICT". The prereg is only reported (committed or not, draft or not, md5 in the summary), never enforced. Run folders are copied (predictions + meta only) from their canonical workspace into the notebook's workspace, never overwriting. G1's spot check and H4.2c's answers are files you fill and commit: `workspace/artifacts/4.2_g1_merge_spotcheck.csv` (column `false_merge`) and `4.2c_answers.csv` (column `answer`). The notebook picks them up from the repo on the next run. Until then G1 is recorded as "pending" (alias merge kept) and H4.2c as "NOT RUN".

**Deviations from the text below, decided while implementing:**
- The contrast table's per-pair delta CIs use the full B = 20,000 matrix; per-system CIs use its first 1,000 rows (asserted equal to the project matrix).
- G0 is fatal only for Panels S and F (the spec's two named regressions are in them); mismatches in R / N references are printed, not fatal.
- Panel N is split into `N_llm` (sample) and `N_enc` (full fold), each with its own BH correction; "clean" = no tier-(ii) reversal in either.
- The alias merge is transitive (union-find). Gold and predicted clusters match one-to-one, first on a shared key, then on prefix-related keys, so `alias=False` still matches "acme" to "acme technologies" across gold and prediction.
- D2/D3 "match" = every slot has no false positive and no false negative under that cluster matching (empty equals empty).
- G5 disagreement uses per-document micro-F1 (seed mean for RoBERTa; documents with no gold and no prediction are ties).
- The robustness normalisation for `unique` is `deal_metric.deal_key` (default normalise + leading "the" + legal suffixes); metric name `unique_typed_strictnorm`.

## 0. Answer first

1. **Both hypotheses are CPU-only.** They re-score predictions already saved in `workspace/runs/*/predictions.csv`. Run the notebook with **no accelerator**; the data-parallel / model-parallel / serial-loading policy (section 8) only matters if you later add new systems from 1.1, 1.2 or 2.1.
2. **The "8 or more systems of similar quality" requirement is already met.** Section 3 freezes **Panel S: 11 systems** with typed exact F1 between 0.11 and 0.42 on the 100-document sample `[M]`. No new GPU run is needed to start.
3. **"Kendall's tau falls below 1" is not a usable test.** Any single swap of two near-tied systems, including one caused by resampling noise alone, makes tau < 1. The primary test is instead a **paired-bootstrap contrast on each pair of systems** (does the order difference between two protocols exceed noise?), with FDR control and `B = 20,000` (section 6). Tau is reported as an effect size only.
4. **4.2 must beat a cheaper alternative to be worth reporting.** The typed `unique` protocol already scores sets of normalised strings per document and role `[M]`. A deal metric adds only (a) restriction to BUYING/ACQUIRED/SELLING, (b) merging aliases into one entity, (c) an all-or-nothing tuple variant. If deal-level rankings equal typed-`unique` rankings, say so; do not present 4.2 as new information.
5. **The strict tuple metric will probably floor for the LLM runs** (they emit 1.7-3.1 spurious predictions per gold mention, `03_findings_and_trust.md` F2): any extra entity in a slot breaks an exact match. So the primary 4.2 ranking metric is partial-credit slot F1 (D1), with the strict tuple (D2) reported next to it. This is open decision 1.
6. **Two things I found that change the plan** (details in section 12): the `unique` protocol is blind to Format A's string propagation, so it can reorder Format A LLMs against encoders by construction `[D]`; and the vLLM failure cause is in the committed 1.3 log (`AssertionError: daemonic processes are not allowed to have children`), contradicting the docs' "empty message".

## 1. Hypotheses (from the hypotheses doc, operationalised)

> *4.1: With 8 or more systems of similar quality, protocol choice changes typed rankings in some pairs, and Kendall's tau across protocols falls below 1. Re-run the H3 analysis with bootstrap rank stability.*
> *4.2: A deal-level tuple metric (exact match on buyer, target and seller per document) ranks systems differently from mention-level F1 and better reflects what a deal-tracking product needs. Compare the rankings and correlate each with a small human utility rating.*

| Id | Claim | Evidence it needs | Verdict possible on 100 docs? |
|---|---|---|---|
| **H4.1a** (primary) | In Panel S, at least one pair of systems has its typed order reversed between two of the three typed protocols (exact, relaxed, unique), and the order difference exceeds noise (BH-adjusted contrast, section 6) | per-run `per_doc_counts` under 3 protocols, shared bootstrap indices | Yes for SUPPORTED. NOT SUPPORTED only if all contrasts are precise enough (rule in 6.3), else UNDECIDED |
| **H4.1b** (exploratory) | Reversals concentrate in pairs that cross families (Format A string-level LLM vs token-level RoBERTa) and are rarer within one family (Panel R, 754 docs). Mechanism: `unique` ignores offsets, so Format A propagation costs nothing there `[D]` | the same contrasts, split by pair type | Descriptive only. Label as exploratory in the write-up |
| **H4.1c** (descriptive) | Kendall tau-b between protocol rankings, with bootstrap interval | point and replicate rankings | Yes, but it is an effect size, not a test |
| **H4.2a** (primary for 4.2) | Deal-level partial-credit F1 (D1) reverses the order of at least one Panel S pair relative to **typed exact**, and (incremental claim) relative to **typed unique** | D1 counts, shared indices | Same as H4.1a |
| **H4.2b** (reported, no verdict) | Strict tuple match (D2) and core tuple (D3) per system; expected to floor for most LLM systems `[D]` | D2, D3 counts | CI is wide (Bernoulli per document); report as is |
| **H4.2c** (gated) | A human prefers the system that D1 ranks higher over the one that typed exact ranks higher, on document pairs where the two metrics disagree | blinded pairwise preferences, about 60 pairs | Only after G5; likely UNDECIDED at that n (section 7) |

**Repair the H3 wording first** (the hypotheses doc already says to). The paper's own untyped unique-entity score swaps GLiNER and Qwen (61.2 vs 55.1) while typed scoring does not. So report typed and untyped **separately**: H4.1a is stated for the typed family; the untyped family is a pre-declared sensitivity analysis. Do not merge them into one "rankings differ" sentence.

## 2. Why the design differs from the one-line hypothesis

- With 3 systems there are 6 orderings (the paper's power problem). With 11 there are about 4 x 10^7, so some reordering is near certain from noise. The question is therefore **does the protocol change the order by more than resampling does**, which is a contrast question, not a tau question.
- 55 pairs x 3 typed protocol pairs = **165 contrasts** in Panel S. At alpha 0.05 uncorrected, about 8 would be "significant" by chance. Hence BH-FDR, and hence `B = 20,000` (with `B = 1,000` the smallest attainable p is 0.001, too coarse for any correction over 165 tests).
- The project convention "1,000 resamples, seed 13" stays for the per-system CIs in every table (so they match 1.1, 5.1b). The 20,000-row matrix uses the same seed; its first 1,000 rows should equal the 1,000-row matrix `[D]` because numpy draws sequentially. Gate G0 asserts this instead of assuming it.

## 3. Systems and panels

A **system** is one configuration (model, format, shots, training size), not one folder. Run folders are duplicated across workspaces by design, and several runs are the same configuration served differently; counting them separately would be pseudo-replication that inflates agreement.

### 3.1 Panel S (primary, 100-doc FOLD_5 sample, 11 systems, frozen at pre-registration)

Inclusion rule, written before any 4.1 number exists: **typed exact micro-F1 on the sample is between 0.10 and 0.50 in a committed results table, one run per configuration.** The values below are `[M]` from `5.1b_llm_shots.csv`, `1.1_sample_metrics.csv`, `1.1_roberta_curve_on_sample.csv`, and `02_experiment_log.md` (1.4).

| # | System | Run id (canonical copy) | Typed exact F1 |
|---|---|---|---|
| 1 | Qwen2.5-3B fp16, Format A, 0-shot, uncapped | `llm_qwen2.5-3b_fmtA_shots0_nocap` (`notebooks/5_1b`) | 0.115 |
| 2 | same, 1-shot | `..._shots1_nocap` (`5_1b`) | 0.186 |
| 3 | same, 3-shot | `..._shots3_nocap` (`5_1b`) | 0.205 |
| 4 | same, 5-shot | `..._shots5_nocap` (`5_1b`; byte-identical rows in `1_3`) | 0.216 |
| 5 | 3B fp16, capped prompt, about 2 effective shots | `llm_qwen2.5-3b_fmtA_shots5` (`1_1`; identical in `1_1a`, `5_1b`) | 0.217 |
| 6 | 7B NF4, capped | `llm_qwen2.5-7b_fmtA_shots5` (`1_1`) | 0.217 |
| 7 | 14B NF4, capped | `llm_qwen2.5-14b_fmtA_shots5` (`1_1`) | 0.246 |
| 8 | 3B, Format B on GLiNER spans | `llm_qwen2.5-3b_fmtB_shots5_t14stage1` (`1_4`) | 0.180 |
| 9 | RoBERTa-base, 50 train docs, mean of 3 seeds | `roberta_n50_s{13,21,42}` | 0.112 |
| 10 | RoBERTa-base, 100 train docs, 3 seeds | `roberta_n100_s{13,21,42}` | 0.315 |
| 11 | RoBERTa-base, 250 train docs, 3 seeds | `roberta_n250_s{13,21,42}` | 0.415 |

RoBERTa configurations are scored as the **mean over seeds** inside each bootstrap replicate (`stats.replicate_metric` accepts a list of count arrays, `[M]` read from `stats.py`). Caveats to carry into the write-up: systems 1-8 share one model family, so Panel S has two families, not eleven independent ones; systems 5-7 are the confounded 1.1 runs (`03_findings_and_trust.md` traps 1-2); system 9 includes one seed that predicts nothing (`roberta_n50_s21` is an empty file).

**Excluded, with the reason on record:** `..._fmtB_shots5_t14oracle` (uses gold spans, leaks the answer); `roberta_n25_*` (empty predictions, F1 = 0 under every protocol, only ties); `llm_qwen2.5-3b_fmtA_shots5_t14` (5-shot bf16 batch 4, near-duplicate of system 4, about 80% identical mention keys, Jaccard 0.802 `[M]`); `..._nocap_hf_batched` (Jaccard 0.956 with system 4); the four `..._p-*` quantisation arms (same model, different weights precision; see Panel N).

### 3.2 Control panels (reported next to Panel S, never merged into it)

| Panel | Contents | Documents | Purpose |
|---|---|---|---|
| **F** (all non-degenerate) | Panel S plus RoBERTa n=500, 1000, 2270 (typed F1 0.612, 0.670, 0.680 on the sample) | 100 | Shows what a mixed-quality panel does to tau: RoBERTa sits above every LLM, so tau looks high for a trivial reason |
| **R** (within-family) | RoBERTa n in {250, 500, 1000, 2270} x seeds {13, 21, 42}, 12 runs, scored per seed | **754** (full FOLD_5; every RoBERTa run covers it `[M]`) | Same error profile, differing only in data volume: tests H4.1b's prediction that protocols rarely reorder such systems |
| **N** (negative control) | pairs of the *same* configuration served differently: 5-shot nocap vs `hf_batched` vs `t14`; RoBERTa n2270 s13 `fp32` / `fp16` / `fp16-bs3` | 100 / 754 | **A BH-significant reversal here means a bug, a procedure that over-rejects, or serving noise that the protocols weigh differently (finding F7: F1 hides churn). Investigate before any verdict.** Gate G3 |

### 3.3 Adding systems later

The hypotheses doc expects 1.1-redo, 1.2 (Format C LoRA) and 2.1 (detect-then-type) to add systems "for free". They will form **Panel S+** and be reported separately; Panel S membership is frozen at pre-registration so that adding systems cannot change an earlier verdict.

## 4. Data and inputs

- Gold: HF `expertai/BUSTER`, FOLD_5 for reporting. **Not in the zip and not reachable from the chat sandbox**, so G0 needs the Kaggle session (internet on) or an uploaded JSONL.
- Document list: the 100 ids of `sample_ids.txt` (identical set in all four workspaces; the `1_3` copy has CRLF line endings, so read ids with `.split()` or `.strip()`). **Take LLM document coverage from `meta.json -> doc_ids_covered`, never from `predictions.csv`**: LLM prediction files list only 96-98 of the 100 documents because documents with no predictions leave no rows `[M]`.
- All systems must be scored on the **same document list in the same order**. `stats.paired_diff` and `replicate_metric` operate on bare arrays and never check document identity `[M]`, so a misaligned list gives plausible, wrong numbers. The new module must assert it (section 13, K2).
- Tuning (alias rule, stoplist) uses **FOLD_4 gold only**, with no system predictions. FOLD_5 is never looked at for design choices.

## 5. Metrics

### 5.1 Protocol family for 4.1 (existing, frozen evaluator `1.0.0`)

`evaluator.per_doc_counts(preds, gold_docs, protocol, typed, normalise)` returns an int array `(n_docs, n_labels, 3)` of (tp, fp, fn) `[M]`. Typed has 6 label cells (`config.ROLES`), untyped has 1 (`ENTITY`).

| Protocol | Counting unit `[M]` |
|---|---|
| `exact` | span (character offsets) equal; counts per cell with multiplicity |
| `relaxed` | one-to-one greedy matching at IoU >= 0.5 within a cell |
| `unique` | per (document, role) cell, the **set** of normalised strings; offsets and duplicates ignored |

- **Typed family (H4.1a):** exact, relaxed, unique, each typed. Reference protocol for "the ranking": typed exact.
- **Untyped family (sensitivity):** the same three untyped. Reported in its own table.
- Normalisation for `unique`: `per_doc_counts` takes a `normalise=` callable, so the paper's rule can be passed in without editing the frozen evaluator `[M]`. Until it is known, results use `default_normalise` and are labelled "placeholder normalisation". Report whether the reversals survive a stricter normalisation (legal suffixes stripped) as a robustness line.

### 5.2 Deal-level metrics for 4.2 (new module, section 13 K1)

**Deal object per document** = for each slot in {BUYING_COMPANY, ACQUIRED_COMPANY, SELLING_COMPANY}, a set of **entity clusters**. Advisors and ANNUAL_REVENUES are excluded (87% of sample mentions are in the three slots: 474 of 542 `[M]`); an extended variant with advisors is out of scope.

- **Entity key** = `default_normalise(text)` then lowercase legal-suffix and leading-"the" stripping `[P]` (suffix list fixed in the prereg).
- **Alias merge** (within one document and one slot): two keys merge when the token list of one is a prefix of the other's (for example "acme" and "acme technologies"); a cluster's key is its longest member. A stoplist of generic references (for example "the company", "the buyer") is dropped from both gold and predictions `[P]`. Both rules are tuned on FOLD_4 **gold** only: count merges, spot-check 50 merged pairs, accept if under 2% false merges (G1).
- Cluster matching between gold and prediction is one-to-one on equal or prefix-related keys.

| Metric | Definition | Counts array shape |
|---|---|---|
| **D1** slot-level F1 (primary rank metric) | micro-F1 over (document, slot) cells of matched clusters | `(docs, 3, 3)`; works with the existing `micro_f1` stat unchanged |
| **D2** strict tuple | share of documents where all three slot cluster-sets equal gold (empty equals empty) | `(docs, 1, 3)` = (match, mismatch, 0) with a custom stat; `replicate_metric` accepts any callable `[M]` |
| **D3** core tuple | as D2 on (BUYING, ACQUIRED) only | same |

Also report D2 restricted to documents with at least one gold entity in every slot, so a system cannot score by predicting nothing on documents with empty slots.

**Limits to state in the write-up, not hide:** (1) BUSTER annotates mention roles only, with no buyer-target links, so the deal object **pools a document's mentions**; a document with two deals cannot be checked pair by pair. (2) The alias rule is a heuristic. (3) A string that carries two gold roles (17 of 754 documents, `02_experiment_log.md` 1.4) sits in two slots by construction.

## 6. Statistics and decision rules

### 6.1 Procedure (applied mechanically by the notebook)

1. Score every run under every metric into one count array each; assert identical document lists.
2. `idx = stats.bootstrap_indices(n_docs, B=20000, seed=13)`. Per-system CIs for tables use `idx[:1000]`.
3. For a metric `m` and system `s`: `rep_m(s) = replicate_metric(counts_s_m, idx, stat)`, shape `(B,)`.
4. For a pair `(A, B)` and two metrics `(X, Y)`: `delta_X = rep_X(A) - rep_X(B)`, `delta_Y` likewise, and the **contrast** `c = delta_X - delta_Y`. Bootstrap p = `2 * min(mean(c <= 0), mean(c >= 0))`, floored at `1/B`.
5. BH-FDR at 0.05 within each family: Family T (the three typed protocols, all pairs) and Family D (D1 vs typed exact, D1 vs typed unique). Panels are corrected separately.
6. **Reversal tiers** (report all three): (i) point reversal, `sign(delta_X) != sign(delta_Y)` on the original documents, descriptive and expected to be common; (ii) **significant reversal**, tier (i) and the contrast survives BH (this is the decision tier); (iii) strict reversal, tier (ii) and both `delta_X` and `delta_Y` have CIs excluding 0.
7. Kendall tau-b (ties handled) between each protocol pair, on point estimates and per replicate (percentile interval). Reported as effect size.
8. Per-system context for every reversed pair: `error_breakdown` (spurious, wrong-role, boundary, missed), spurious per gold mention, parse-failure rate, mention agreement. A reversal is an observation; this is where the explanation comes from.

### 6.2 Cost `[D]`

Counts arrays are tiny. Scoring about 40 runs x 9 metrics is minutes of CPU; relaxed matching is the slowest. The bootstrap with `B = 20,000` over 100 documents is seconds per system and metric; over 754 documents the index matrix is about 120 MB and a block of 100 replicates about 11 MB, fine on Kaggle CPU.

### 6.3 Verdicts (three-valued; lesson 2 of `03_findings_and_trust.md`)

| Hypothesis | SUPPORTED | NOT SUPPORTED | UNDECIDED |
|---|---|---|---|
| H4.1a | at least one tier-(ii) reversal in Panel S, typed family, **and** Panel N shows none | no tier-(ii) reversal **and** every contrast CI half-width is at most 0.03 (3 points, the project tolerance), **and** Panel N clean | otherwise. Expected default if nothing is significant, because a difference-in-differences at 100 documents is noisier than a single paired difference |
| H4.2a | at least one tier-(ii) reversal D1 vs typed exact. The incremental claim "beyond typed unique" is a separate line with its own verdict | none and all half-widths at most 0.03 | otherwise |
| H4.1b, H4.1c, H4.2b | no verdict (exploratory / descriptive) | | |

If Panel N is not clean, **no verdict is issued**; fix the procedure first.

## 7. Human utility study (H4.2c), gated

Only run if G5 shows that D1 and typed exact disagree on at least 30 (document, system-pair) cases. Manual work: about 90 minutes for 60 pairs.

- **Unit:** one document, two systems. Show each system's deal as a small table (buyers, targets, sellers; nothing else), labels hidden, left/right randomised with a stored seed.
- **Selection:** 60 pairs drawn at random from the disagreement set (the two metrics order the systems oppositely on that document), at least one non-empty table, spread over at least 10 distinct system pairs.
- **Question:** "Which table would you rather give an analyst building a deal tracker?" Answers: left, right, tie.
- **Analysis:** among non-tie answers, the share that picks the system D1 ranks higher; exact binomial 95% interval. SUPPORTED if the lower bound is above 0.5, NOT SUPPORTED if the upper bound is below 0.5, else UNDECIDED. At about 50 non-tie answers a 60% preference gives an interval of roughly 45-74% `[D]`, so UNDECIDED is the likely outcome unless the preference is strong. Say so before collecting.
- **Limits:** one rater who knows the hypotheses; ask a second rater for a 20-pair subset if possible. The rater must not see document ids or system names.

## 8. Compute, GPU and loading policy (Kaggle T4 x 2)

**4.1 and 4.2 as specified need no GPU.** Start the notebook with the accelerator set to none, so no GPU quota is spent. The policy below applies only to generating extra systems for Panel S+.

| Rule you gave | What the repo does `[M]` unless marked | Status |
|---|---|---|
| Data-parallel first | `HFDataParallelBackend`, one replica per GPU. 1.1 metadata: 3B fp16 `data_parallel:2x`, peak 5.75 GiB per GPU | working, used in reported runs |
| On CUDA OOM, model-parallel | `serving.ResilientBackend`: data-parallel then model-parallel, retries the same requests after an OOM at load or generate, attempts recorded in `meta.json -> serving.attempts` (documented in `04_code_map.md`, not re-read here). 1.1 metadata: 7B and 14B NF4 ran `model_parallel:balanced`, peaks 5.07-5.56 and 8.31-9.21 GiB | **the OOM fallback itself has never fired in a committed run**: `oom_backoffs` is 0 in every `meta.json` I read. It is untested by evidence. Note `llm.is_oom` missed the 5.1b 10-shot failure (`03_findings_and_trust.md`) |
| Load models serially | Inference: replica g+1 starts only after replica g is ready; the traceback in the committed 1.3 log shows the source comment "replica g is fully loaded before g+1 starts" in `llm.py` at line 342, so this was the code that ran on Kaggle. Training: ranks load one after the other with a barrier (real log, `08_spec_1.2_lora.md` 2.1). Merge: one process | confirmed from log and docs. `serving.prefetch_weights` exists but is not called by the training worker |
| vLLM | both 1.3 vLLM arms failed at replica 0 | **cause now known** (`AssertionError: daemonic processes are not allowed to have children`, `notebooks/1_3/workspace/artifacts/serving_logs/*.log`): vLLM starts its engine as a child process, and the data-parallel worker is a daemonic process. Do not use vLLM through the data-parallel backend until that is fixed (K8) |

Before any GPU step: restart the kernel, `nvidia-smi` must show under 1 GiB used on both GPUs, print the commit of `/kaggle/working/buster_lib`, set `HF_TOKEN`.

## 9. Gates, in order

| Gate | Check | Pass | If it fails |
|---|---|---|---|
| **G0** (CPU, needs dataset) | Load FOLD_4 and FOLD_5; `evaluator.selftest`; sample ids equal every run's `doc_ids_covered`; **regression**: typed exact F1 of system 4 equals 0.2157 and of `roberta_n2270` (3-seed mean on the sample) equals 0.6801 as in the committed CSVs; first 1,000 rows of the 20,000-row index matrix equal `bootstrap_indices(n, 1000)` | all equal to 1e-9 | wrong dataset version, wrong document order, or changed loader: stop |
| **G1** (CPU, FOLD_4 gold only) | Alias and stoplist analysis: distinct surface strings per slot, merges, 50-pair false-merge spot check, share of documents with an empty SELLING slot, documents with several entities per slot. Also, on FOLD_5 gold, the Format A oracle under typed `unique` (`propagation.oracle_propagation` then score) | false merges under 2%; the oracle number is recorded (my prediction `[D]`: far above the 0.483 exact ceiling) | simplify the alias rule, or drop D1's alias merge and say so |
| **G2** | Unit tests of the new modules: gold-vs-gold = 1.0 for D1, D2, D3; empty prediction scores 0; a document absent from the predictions counts as all-missed; alias examples; counts shapes | pass | do not run |
| **G3** | Panel N negative control and a null check: scoring the same run against itself as system and reference gives contrast 0 | no significant reversal | bug, over-rejecting procedure, or real serving-noise sensitivity (F7); no verdicts until explained |
| **G4** | Prereg committed with: panel list, inclusion rule, alias rule and stoplist, B, FDR level, 0.03 tolerance, verdict table | committed **before** any Panel S, F or R number is looked at (G0-G3 use no panel results and may run first) | do not report verdicts |
| **G5** | Run Panels S, F, R and the untyped family; count D1-vs-exact disagreement cases | at least 30 cases to justify section 7 | skip H4.2c, say why |

## 10. Open decisions for you

The draft prereg takes the recommended default for each (D1 primary; B = 20,000; Panel S frozen; run H4.2c if G5 passes; no full-fold LLM scoring). Edit the prereg before committing it if you decide otherwise; the notebooks read B, q and the tolerance from their config cell and the panels from the JSON.

1. **Primary 4.2 rank metric: D1 (partial credit) or D2 (strict, the hypothesis wording)?** I recommend D1 primary with D2 reported, for power. Pick before the prereg.
2. **`B = 20,000` for contrasts** while per-system CIs keep 1,000: accept this documented deviation?
3. **Panel S frozen as in 3.1, additions later as Panel S+?** Any change to the inclusion rule must be made before the prereg.
4. **Run H4.2c at all?** One rater, UNDECIDED likely. It costs 90 minutes and adds the only utility evidence the hypothesis asks for.
5. **Full-fold scoring for the LLM systems?** Not planned: LLM runs exist only on 100 documents, and a full-fold run is about 4.4 h per configuration on HF (`05_roadmap.md`). Panel R is the only full-fold analysis.

## 11. Claims not to make

- "Protocol X reorders systems A and B" from point estimates alone (tier i). Only tier ii survives, and it is for the named pair under the named protocols.
- Anything about "all LLMs": Panel S is one model family (Qwen2.5) plus one encoder, with three confounded runs.
- "Deal-level" for D1-D3 without the pooling caveat (no buyer-target links in the labels), or "deal-level metric is better" without the human study.
- That 4.2 adds information over typed `unique` unless the incremental test says so.
- Treating the seven RoBERTa serving variants, the `t14` run or the `hf_batched` run as extra independent systems.
- Citing the paper's 61.2 vs 55.1 untyped swap as repo-verified. The paper is not in the zip.
- A strict-tuple number for the LLM systems without its floor context.

## 12. Facts dug for (the docs did not have them)

Rule you set: do not read source unless a doc lacks a fact; say which. I read **`utils/evaluator.py` and `utils/stats.py` in full**, nothing else under `utils/` (I ran one `grep` on `config.py` for constant names and printed no code). Everything else came from data files (`meta.json`, `predictions.csv`, results CSV/JSON, logs). All are now recorded in `03_findings_and_trust.md` and `04_code_map.md`.

| Fact missing from the docs | Needed because | Found in |
|---|---|---|
| Exact behaviour of `default_normalise` (docs only said "placeholder") | 4.2 builds its entity key on it; 4.1 `unique` depends on it | `evaluator.py` |
| `unique` is a set comparison per (document, role) cell, untyped = one cell per document | explains why it is blind to Format A propagation; defines D1's relationship to it | `evaluator.py` |
| `per_doc_counts` accepts `normalise=`, so the paper's normalisation needs no edit to the frozen file (the fix list said to edit `default_normalise`) | 4.1 robustness line, and avoids breaking the freeze | `evaluator.py` |
| `replicate_metric` takes any `stat` callable and a list of seed arrays; `paired_diff` has no document-alignment check; `bootstrap_indices` takes `B` | D2 and the contrast design reuse the bootstrap unchanged; alignment must be asserted by us | `stats.py` |
| LLM `predictions.csv` omit zero-prediction documents (96-98 of 100) | per-document metrics need the full list, from `meta.json` | run folders |
| 15 distinct LLM run names (the docs' 14 predates 1.3's `hf_batched` run); `roberta_n50_s21` is empty as well as `n25_*` | panel construction | run folders |
| Same run id, different bytes: `1_3` copies carry CRLF; identical after stripping CR. `5_1b` and `1_3` `..._nocap` rows are identical | which copy is canonical, what counts as "the same system" | run folders |
| Measured typed F1 for each candidate system on the sample | to freeze Panel S by a rule | results CSVs |
| vLLM failure cause, from the committed log | reverses "empty message" in the docs; matters for the GPU policy | `1_3/.../serving_logs/` |
| `oom_backoffs` is 0 in every run: the DP-to-MP fallback has not been exercised | you asked me to check the OOM / serial-loading policy | run `meta.json` |

**Verified while writing K2 (2026-12-03):** `runs.load_run(ws, run_id) -> (preds dict, meta)` reads `predictions.csv` with pandas (CRLF-safe); `runs.evaluate_run` refuses documents outside `doc_ids_covered`; `data.sample_docs(docs, id_file=...)` strips every line, so CRLF id files read correctly (K9 needs no change). **Still unverified:** how `serving.ResilientBackend` classifies a worker failure with an empty message (not needed for 4.1/4.2).

## 13. Code changes (status as of 2026-12-03; see 0a)

| Id | File | Change | Why |
|---|---|---|---|
| **K1** (done) | new `utils/deal_metric.py` + `utils/test_deal_metric.py` | `deal_key`, `build_deal(mentions)`, `deal_counts_slots(preds, docs)` -> `(docs, 3, 3)`, `deal_counts_strict(preds, docs, slots)` -> `(docs, 1, 3)`, `strict_acc_stat(sums)`. Slot columns by label name, never by index. Documents missing from `preds` count as empty. Own selftest: gold vs gold = 1.0 | 4.2. The evaluator is frozen, so this must be a new module (`04_code_map.md`, "Where new code should go") |
| **K2** (done) | new `utils/rank_stability.py` + `utils/test_rank_stability.py` | `score_run(preds, docs)` returning the nine count arrays with an `assert` on document-id equality across systems; `contrast_table(counts, metric_x, metric_y, idx)`; `bh_fdr`; `kendall_table`; panel definitions read from a small JSON listing run ids | 4.1. Removes the silent-misalignment risk of `stats.paired_diff` |
| **K3** (kept) | `utils/stats.py` | **No change.** `replicate_metric` and `paired_diff` already take the custom stat and `B` | Listed so nobody edits it |
| **K4** (done: two notebooks, 4.1 and 4.2) | new `notebooks/4_1_4_2/` | CPU notebook; prereg at `workspace/prereg/4.1-4.2.md` committed first; the restore cell copies each Panel run from **one canonical workspace** (3.1 table) and reads text files with CR-insensitive parsing | Run folders repeat across workspaces; `1_3` is CRLF |
| **K5** (done) | new notebook cell or small function | The G0 regression (0.2157 and 0.6801) and the index-prefix assert | Catches a wrong dataset or ordering before any verdict |
| **K6** (kept) | `evaluator.py` | **Do not edit.** Pass `normalise=` to `per_doc_counts` | Freeze (`06_working_agreements.md` rule 4) |
| **K7** (done) | `instructions/00_START_HERE.md`, `05_roadmap.md`, `07_session_log.md` | Bump the snapshot to `00c324b`; mark 4.1 and 4.2 "specified, not run"; add a session entry for 2026-12-03 | Docs are one commit behind and one snapshot behind |
| **K8** (open) | `utils/llm.py` / `utils/serving.py` (outside 4.1/4.2) | Make the data-parallel workers non-daemonic, or run vLLM replicas as separate processes with one visible GPU each; `VLLM_ENABLE_V1_MULTIPROCESSING=0` may avoid the child process `[D, from my memory of vLLM, unverified]`. Print the full traceback in the exception text (the committed `RuntimeError` kept only the header) | Unblocks any vLLM cost claim in 1.3; not needed for 4.1/4.2 |
| **K9** (not needed) | `utils/data.py` or notebook | `sample_docs` already strips each line (verified) | `1_3/.../sample_ids.txt` has CRLF |
