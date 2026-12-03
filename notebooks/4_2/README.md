# 4.2 · Does a deal-level metric rank systems differently from mention-level F1?

Status: **run** (CPU only, re-scoring of committed runs, 67 s). **Partial:** the G1 alias spot check and the H4.2c human rating are not filled in.
Notebook: [`4.2_deal_metric.ipynb`](4.2_deal_metric.ipynb) · Pre-registration: [`workspace/prereg/4.1-4.2.md`](workspace/prereg/4.1-4.2.md) (committed in `eeed479` before the run; shared with 4.1) · Summary file: [`workspace/results/4.2_summary.json`](workspace/results/4.2_summary.json) · Metric code: `utils/deal_metric.py` · Design: `instructions/09_spec_4.1_4.2_rank_stability_deal_metric.md`

This document is self-contained: it defines the question, the metric, the systems and the rule, so it can be read without any other write-up. Background: the product question behind BUSTER is deal tracking (who bought whom, from whom). Mention-level F1 rewards finding every occurrence of a name; an analyst needs one correct entry per role. The typed `unique` protocol already scores sets of normalised strings per document and role, so a deal metric must add something beyond it to be worth reporting.

## Abstract

Each document is reduced to a deal table with three slots (buyer, target, seller), each a set of entities after normalisation, stop-listing of generic references ("the company") and merging of aliases ("Acme" = "Acme Technologies"). D1 is slot-level F1 over those entities; D2 asks for the whole table to be exactly right; D3 asks for buyer and target only. The same eleven systems as 4.1 are scored. Result: **D1 reorders 9 system pairs relative to typed exact and 2 relative to typed unique** (BH q = 0.05), so H4.2a is **supported on both lines**. But D1 ranks systems much like `unique` (Kendall tau-b 0.89) and unlike `exact` (0.60): **most of what the deal view changes is already in `unique`**. Strict deal tables are rare for every system (D2 at most 0.33). A perfect Format A LLM scores 0.483 typed exact but 0.994 D1. The alias merge has not been spot-checked yet, and the human-preference test was not run.

## Key findings

- **D1 favours the LLMs over small-data RoBERTa where `exact` did not.** All 9 reversals against exact are an LLM gaining on RoBERTa n100 or n250 (for example 14B NF4: 0.246 vs 0.315 exact, 0.694 vs 0.428 D1).
- **D1 is close to typed `unique`.** tau-b D1-unique 0.89 [0.64, 0.93], D1-exact 0.60 [0.38, 0.67]. Only 2 contrasts reverse against unique, both involving the 3B 1-shot run; that is the whole evidence for the incremental claim.
- **Strict deal tables are hard.** D2 ranges from 0.02 (RoBERTa n50) to 0.33 (14B NF4). On the 12 sample documents with all three slots filled, RoBERTa (50 to 250 training documents) gets no table right; the LLMs get 0 to 6.
- **The propagation ceiling vanishes at deal level.** Gold pushed through Format A post-processing (full FOLD 5): exact 0.483, unique 0.996, D1 0.994, D2 0.975, D3 0.981.
- **Alias merging is active.** On FOLD 4 gold it merges 310 key pairs (155 buyer, 107 target, 33 seller); its false-merge rate is unmeasured (G1 pending).

## 1. Design

### 1.1 The deal object and metrics

| Step | Rule (`utils/deal_metric.py`, v1.0.0) |
|---|---|
| Slots | BUYING_COMPANY, ACQUIRED_COMPANY, SELLING_COMPANY (advisors and revenue are ignored) |
| Entity key | `evaluator.default_normalise`, then leading "the" and trailing legal suffixes (Inc, Corp, Ltd, N.A., ...) stripped; a key is never emptied |
| Stoplist | generic references (`STOPLIST`) are dropped |
| Alias merge | keys that are token prefixes of each other are merged (union-find, transitive) |
| Matching | gold and predicted clusters match one-to-one, first on a shared key, then on prefix-related keys |
| **D1** (primary) | micro-F1 over matched clusters, pooled over the three slots |
| **D2** | share of documents whose whole table is exact (every slot: no false positive, no false negative; empty equals empty) |
| **D3** | as D2, buyer and target only |
| D2 all slots | D2 on the documents whose gold fills all three slots (12 of the sample) |

### 1.2 Systems, statistics, gates

Panels S (11 systems, primary), F (14) and the negative controls N_llm and N_enc are the ones of 4.1 (see `notebooks/4_1/README.md`, 1.1). Same contrast, bootstrap (B = 20,000, seed 13) and BH-FDR (q = 0.05). Family D = D1 vs typed exact and D1 vs typed unique, 55 pairs each (110 contrasts).

| Gate | What | Result |
|---|---|---|
| G0 | 18 committed F1 values recomputed exactly | passed |
| G1 | alias audit on FOLD 4 gold; 50 merged pairs to label by hand, alias merge kept only if false merges < 2% | **pending** (50 rows unlabelled; merge kept provisionally) |
| G2 | unit tests and deal selftest on real gold (gold vs gold = 1.0) | passed |
| G3 | negative controls, Family D | clean (0 tier-(ii)) |
| G5 | at least 30 (document, system pair) cases where D1 and exact disagree on the preferred system | passed: 917 cases over 55 pairs |

### 1.3 Support rules (pre-registered)

| Hypothesis | SUPPORTED | NOT SUPPORTED | UNDECIDED |
|---|---|---|---|
| H4.2a, vs exact (primary) | ≥ 1 tier-(ii) reversal of D1 vs typed exact | none, and all CI half-widths ≤ 0.03 | otherwise |
| H4.2a, vs unique (incremental) | ≥ 1 tier-(ii) reversal of D1 vs typed unique | same | otherwise |
| H4.2b | descriptive | | |
| H4.2c | lower bound of the exact binomial 95% CI of "prefers the D1-favoured table" > 0.5 among non-tie answers (60 cases) | upper bound < 0.5 | otherwise |

## 2. Results

### 2.1 Per-system scores (100 documents)

| System | Typed exact | Typed unique | **D1** [95% CI] | D2 | D3 | D2 all slots (12 docs) |
|---|---|---|---|---|---|---|
| Q3B fp16 0-shot | 0.115 | 0.163 | 0.259 [0.18, 0.34] | 0.07 | 0.13 | 0.08 |
| Q3B fp16 1-shot | 0.186 | 0.310 | 0.529 [0.46, 0.60] | 0.17 | 0.28 | 0.17 |
| Q3B fp16 3-shot | 0.205 | 0.361 | 0.555 [0.49, 0.62] | 0.20 | 0.29 | 0.17 |
| Q3B fp16 5-shot | 0.216 | 0.383 | 0.580 [0.51, 0.65] | 0.21 | 0.28 | 0.17 |
| Q3B fp16 capped (1.1) | 0.217 | 0.369 | 0.542 [0.48, 0.60] | 0.16 | 0.20 | 0.08 |
| Q7B NF4 capped (1.1) | 0.217 | 0.443 | 0.614 [0.56, 0.67] | 0.22 | 0.30 | 0.25 |
| Q14B NF4 capped (1.1) | 0.246 | 0.532 | **0.694** [0.64, 0.75] | **0.33** | **0.39** | **0.50** |
| Q3B Format B, GLiNER spans | 0.180 | 0.343 | 0.462 [0.41, 0.51] | 0.04 | 0.14 | 0.00 |
| RoBERTa n50 (3 seeds) | 0.112 | 0.131 | 0.180 [0.16, 0.20] | 0.03 | 0.05 | 0.00 |
| RoBERTa n100 (3 seeds) | 0.315 | 0.335 | 0.428 [0.39, 0.46] | 0.12 | 0.12 | 0.00 |
| RoBERTa n250 (3 seeds) | 0.415 | 0.436 | 0.596 [0.54, 0.65] | 0.29 | 0.30 | 0.00 |

![D1 vs typed exact](workspace/figures/4.2_d1_vs_exact.svg)

### 2.2 H4.2a: reversals (Family D, Panel S)

110 contrasts, **11 tier-(ii)**, largest CI half-width 0.088.

| Against | Pairs (D1 favours the first system) |
|---|---|
| typed exact (9) | 3B 1-shot, 3-shot, 5-shot, capped, 7B, 14B and Format B GLiNER vs RoBERTa n100; 7B and 14B vs RoBERTa n250 |
| typed unique (2) | 3B 1-shot vs RoBERTa n100; 3B 1-shot vs Format B GLiNER |

### 2.3 Rank agreement (effect size)

| Metrics | Panel S (11) | Panel F (14) |
|---|---|---|
| D1 vs typed exact | 0.60 [0.38, 0.67] | 0.76 [0.60, 0.80] |
| D1 vs typed unique | **0.89** [0.64, 0.93] | 0.93 [0.78, 0.96] |
| D2 vs typed exact | 0.60 [0.37, 0.70] | 0.74 [0.60, 0.81] |
| D2 vs D1 | 0.85 [0.60, 0.91] | 0.89 [0.74, 0.93] |

### 2.4 G1: what the key and alias rules do (FOLD 4 gold)

| Slot | Docs with the slot | Distinct surface forms | Distinct keys | Clusters after alias merge | Docs with more than one entity |
|---|---|---|---|---|---|
| Buyer | 728 | 1,334 | 1,000 | 845 | 104 |
| Target | 577 | 1,066 | 826 | 719 | 118 |
| Seller | 233 | 360 | 289 | 256 | 20 |

In FOLD 4 gold, 24% of documents have no target and 69% no seller, so empty slots weigh heavily in D2/D3. The spot-check sheet includes merges that need judgement, for example "guaranty bancshares" with "guaranty bank trust n a" (a holding company and its bank, not prefix-related, so joined transitively through a third key). G1 must be labelled before the alias rule is trusted.

### 2.5 Verdicts

| Hypothesis | Verdict |
|---|---|
| H4.2a vs typed exact | **SUPPORTED** (9 reversals) |
| H4.2a vs typed unique | **SUPPORTED** (2 reversals), weak |
| H4.2b | descriptive (table 2.1) |
| H4.2c | **NOT RUN**: rating sheet with 60 blind cases built, no answers |

## 3. What it means

- Read against `exact`, the deal view looks like new information; read against `unique`, it mostly is not. Report D1 next to typed unique, and do not headline "the deal metric changes the ranking" without that comparison.
- What the deal view genuinely adds is the strict table (D2/D3): no system produces a correct deal table for more than a third of documents, and RoBERTa at 250 documents is level with the LLMs on D2 despite a far lower spurious rate.
- The 0.483 Format A ceiling is not a ceiling on deal extraction (oracle D1 0.994).

## 4. Limitations

- **A deal pools a document's mentions.** BUSTER labels roles, not buyer-target links, so a document with two deals cannot be checked pair by pair.
- **Alias rule is a heuristic and not yet audited** (G1 pending). If the false-merge rate is ≥ 2%, the rule says re-run with `alias=False`.
- **Placeholder normalisation** (`default_normalise`).
- **Small cells.** D2 all-slots rests on 12 documents; D2/D3 are shares of 100 documents (CI about ±8 points).
- **Same panel caveats as 4.1:** no full-data RoBERTa in Panel S; the 1.1 runs are confounded (about 2 effective shots, 7B/14B NF4).
- **The prereg file still says "Status: DRAFT"**, although it was committed before the run.

## 5. Manual work still to do

1. **G1:** open `workspace/artifacts/4.2_g1_merge_spotcheck.csv`, put 1 (false merge) or 0 in `false_merge` for all 50 rows, commit.
2. **H4.2c:** open `workspace/artifacts/4.2c_rating_sheet.html`, answer each of the 60 cases with `left`, `right` or `tie` in `workspace/artifacts/4.2c_answers.csv` (column `answer`), without looking at `4.2c_key.csv`; commit. A second rater on 20 cases if possible.
3. Re-run the notebook: it picks up both files from the repo and fills in G1 and H4.2c in `4.2_summary.json`.

## 6. Files

| Path | Content |
|---|---|
| `workspace/results/4.2_summary.json` | gates, G1 summary, oracle, verdicts, per-system D metrics, tau |
| `workspace/results/4.2_panelS_systems.csv` | table 2.1 with CIs |
| `workspace/results/4.2_panelS_familyD_contrasts.csv` | every Family D contrast with p, BH p and tiers |
| `workspace/results/4.2_kendall.csv` | table 2.3 |
| `workspace/results/4.2_g5_disagreements.csv` | the 917 disagreement cases (per-document D1 and exact for both systems) |
| `workspace/results/4.2_negative_control_N_llm.csv`, `..._N_enc.csv`, `4.2_panelS_context.csv` | controls and error context |
| `workspace/artifacts/4.2_g1_merge_spotcheck.csv` | G1 sheet (to fill) |
| `workspace/artifacts/4.2c_rating_sheet.html`, `4.2c_answers.csv`, `4.2c_key.csv` | H4.2c sheet, answers (to fill), hidden key |
| `workspace/figures/4.2_d1_vs_exact.svg` | figure |
| `utils/deal_metric.py`, `utils/test_deal_metric.py` | metric code and tests |

## 7. Reproduce

CPU is enough. The notebook clones the repo as `buster_lib`, checks that all input files exist, copies the panel runs, downloads BUSTER from Hugging Face (FOLD 4 gold for G1, FOLD 5 for scoring) and runs top to bottom. Filled manual files in `notebooks/4_2/workspace/artifacts/` are restored automatically (a local copy is never overwritten).
