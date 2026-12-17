# BUSTER-bench

Experiments on **entity-role extraction from M&A press releases** (the BUSTER benchmark): when does a fine-tuned encoder beat a prompted LLM, and what limits each of them? Everything is pre-registered, scored by one frozen evaluator, and reproducible from the saved prediction files.

**New to the project?** Start with the plain-language guides in [`docs/`](docs/): [research summary](docs/01_research_summary.md), [methods and results](docs/02_methods_and_results.md), [technologies](docs/03_technologies.md), [reviewer questions and answers](docs/04_reviewer_questions.md) (plus private [review prep notes](docs/05_review_prep_notes.md)).

## Task, data, metrics

- **Task.** Find every mention in an English business-transaction document (SEC EDGAR press releases) and give it one of six roles: buying company, selling company, acquired company, legal advisor, other (generic) advisor, annual revenue.
- **Data.** Hugging Face `expertai/BUSTER`. Train: FOLD 1 to 3 (2,270 documents). Validation: FOLD 4 (755; checkpoint choice only). Test: FOLD 5 (754 documents, 4,163 mentions), never tuned on. LLM runs use a **100-document sample** of FOLD 5 (seed 13, 542 mentions), the same documents in every experiment.
- **Metrics.** *Typed exact micro-F1* (primary: span and role must both match), role macro-F1 (mean of the six per-role F1), document macro-F1, untyped F1, and a five-way error breakdown (correct, wrong role, boundary, missed, spurious). Confidence intervals and differences are **paired document bootstraps** (1,000 resamples, one shared index matrix, seed 13).
- **Systems.** RoBERTa-base token classifier (5.1a recipe); Qwen2.5-Instruct few-shot (Format A: the model returns `{text, label}` pairs, labels are copied to all occurrences of a string).

## Experiments

**Scope.** Ten hypotheses are being tested, in priority order: 1.2, 1.1, 2.1, 3.1, 4.2, 1.4, 3.3, 4.1, 5.1, 1.3 (1.1a belongs to 1.1; 5.1a and 5.1b are the two halves of 5.1). All ten have been attempted; the others of the 23 in the hypotheses document are out of scope.

| ID | Question | Status | Headline result | Document |
|---|---|---|---|---|
| **1.4** | Does the output format limit LLM extraction? | done | A perfect LLM is capped at 0.483 F1 by label propagation (expansion to unannotated occurrences, not role conflicts). A mention-level format does not help once spans must be detected (-3.5 points). | [`notebooks/1_4`](notebooks/1_4/README.md) |
| **5.1a** | How many labelled documents does RoBERTa need? | done | Typed F1 0.32 at 100 documents (seed range 0.24 to 0.48), 0.64 at 500, 0.71 at 2,270. | [`notebooks/5_1a`](notebooks/5_1a/README.md) |
| **1.1** | Does a bigger few-shot LLM close the gap? | done | No: 3B/7B/14B score 0.217/0.217/0.246 against RoBERTa 0.680. Size buys recall, not precision. | [`notebooks/1_1`](notebooks/1_1/README.md) |
| **1.1a** | Does weight precision change the outcome? | done, partial | Quantisation barely moves F1 but changes 56 to 75% of a 3B model's predictions; FP4 costs 2 to 6 points. RoBERTa int8 arm failed. | [`notebooks/1_1a`](notebooks/1_1a/README.md) |
| **5.1b** | Where does RoBERTa overtake the LLM, and do more shots change that? | done, partial (10 and 20 shots did not run) | Qwen2.5-3B typed F1 0.115, 0.186, 0.205, 0.216 at 0, 1, 3, 5 shots (precision flat, recall up). RoBERTa beats the 5-shot LLM from 100 documents on the seed mean (+10.0 points, CI +6.1 to +13.7) but only 1 of 3 seeds is significant. Saturation by 10 shots untested: **verdict undecided**. | [`notebooks/5_1b`](notebooks/5_1b/README.md) |
| **1.3** | Does batched or vLLM serving close the LLM-encoder cost gap? | done, partial (both vLLM arms failed to start) | No, on HF only: HF batching shrinks the cost ratio 1.8x (1,672x to 928x against GPU RoBERTa) at equal F1. vLLM never started (daemonic data-parallel workers), so nothing is known about it. One timing repeat. | [`notebooks/1_3`](notebooks/1_3/README.md) |
| **4.1** | Does the scoring protocol change which system ranks higher? | done (CPU re-scoring of saved runs) | **Yes.** 20 of 165 pair contrasts in an 11-system panel reverse order beyond noise (BH q = 0.05); 19 of the 20 involve `unique`, and 18 are an LLM (16 Format A, 2 Format B) vs small-data RoBERTa. Kendall tau-b exact vs unique 0.64 [0.45, 0.75]; negative controls clean. | [`notebooks/4_1`](notebooks/4_1/README.md) |
| **4.2** | Does a deal-level metric rank systems differently? | done, partial (G1 spot check and human study H4.2c not filled) | D1 slot F1 reverses 9 pairs against typed exact and 2 against typed unique; D1 tracks `unique` closely (tau-b 0.89) and exact much less (0.60). Strict deal tuple (D2): 0.02 to 0.33 per system. | [`notebooks/4_2`](notebooks/4_2/README.md) |
| **2.1** | Does a tuned detector plus an LLM role classifier with NONE beat Format A? | done (run 2026-12-03) | **No gain.** Frozen arm 0.220 vs Format A 0.216 typed F1 (+0.4 points, CI [-3.2, +3.8]: undecided); spurious per gold mention 1.99 vs 2.67, target 1.3 missed. With every gold span among ~25 candidates the model still scores only 0.344 (gold spans alone 0.810): it labels half the distractors instead of answering NONE. Detector threshold grid is flat (span-F1 0.20 to 0.22). | [`notebooks/2_1`](notebooks/2_1/README.md) |
| **3.1** | Does text from outside the chunk (lead, retrieved deal sentences, full document) fix the role? | done, **exploratory** (run 2026-12-15; not pre-registered; NF4 3B) | **No.** Oracle spans: retrieved - isolated -3.3 points [-7.7, +1.1]; realistic pipeline: **-2.2 [-4.1, -0.4]** (context hurts). Retrieved is no better than a length-matched random control (-2.1 [-5.1, +1.1]). Retrieved context raises wrong-role errors by 34. | [`notebooks/3_1`](notebooks/3_1/README.md) |
| **3.3** | Does writing the deal tuple first (pass 1) and tagging with it as a hint (pass 2) help? | done (run 2026-12-16) | **Marginal at mention level** (typed F1 0.222 -> 0.250, +2.8 [+0.0, +5.9]; oracle bound +6.7). **Strong at deal level:** pass-1 tuple F1 0.591 vs Format A 0.512 vs RoBERTa trained on 100 documents 0.370 (full-data RoBERTa not yet scored this way). | [`notebooks/3_3`](notebooks/3_3/README.md) |
| **1.2** | Does a LoRA-tuned LLM match RoBERTa? | **attempted 2026-12-15, no result** | Output Format C round-trips gold labels at 1.000. A 6-step smoke test of Qwen2.5-1.5B passed; full training ran out of memory in all four attempts, on a pinned old code snapshot. To be rerun on current code. | [`notebooks/1_2`](notebooks/1_2/README.md) |

**Open work is tracked in [`instructions/10_todo.md`](instructions/10_todo.md)** (CPU re-scoring and notebook fixes, re-runs such as the 1.2 retry and the 1.1 redo, code fixes, manual steps). Not finished: 1.2 (no result yet; unpin the old code snapshot, fix the notebook's length statistics, rerun), 1.1 redo, 1.3 vLLM arms, 5.1b 10/20 shots. Recommended next steps: the CPU items of section A0 of the to-do list (score full-data RoBERTa at deal level, paired fp16-vs-NF4 check, 2.1 error anatomy), then the 1.2 rerun (see [`instructions/05_roadmap.md`](instructions/05_roadmap.md)). The 3.1/3.3 design card is [`instructions/11_spec_3.1_3.3_reconstructed.md`](instructions/11_spec_3.1_3.3_reconstructed.md). To finish 4.2: fill `notebooks/4_2/workspace/artifacts/4.2_g1_merge_spotcheck.csv` and `4.2c_answers.csv`, then re-run `notebooks/4_2/4.2_deal_metric.ipynb`. To finish 5.1b: find and fix the 10-shot failure, run 10 and 20 shots, make the saturation check return "undecided" on an incomplete grid.

## What we know so far, and how far to trust it

1. **The LLM gap is large and stable.** 43 to 46 points below RoBERTa on the same documents, CI excluding zero, for 3B, 7B and 14B (1.1).
2. **The LLM's problem is precision.** 1.7 to 3.1 spurious predictions per gold mention (RoBERTa 0.3), growing with model size (1.1), consistent with the propagation ceiling of 0.483 (1.4).
3. **The scale of the LLM runs is not what their labels say.** The "5-shot" runs of 1.1 and 1.1a had **2 examples** per prompt (the 3,072-token cap dropped the rest), and 7B/14B were 4-bit. Do not cite them as 5-shot, and do not read the 3B to 14B trend as a pure size effect (1.1a).
4. **F1 hides prediction churn.** Two runs of the same 3B model that differ in dtype, batch size and prompt length agree on 34% of mentions yet score 0.215 and 0.217; 4-bit weights give 25 to 44% agreement. At 100 documents (CI about ±3 points) differences of a few points between runs are not interpretable.
5. **Pre-registered rules need a tolerance matched to the data.** 1.1a's "no gain" tolerance (0.005) is below the 100-document CI, so the rule tested the ordering of point estimates; 1.1's "F1 rises with size" passed on a +0.04-point step.
6. **More shots buy recall, not precision (5.1b).** 0, 1, 3, 5 uncapped shots: typed F1 0.115, 0.186, 0.205, 0.216; precision stays at 0.12 to 0.14 while recall rises from 0.11 to 0.46 and spurious predictions from 425 to 1,447 (542 gold mentions). Only the first step (+7.1 points) is clearly above the noise (step CIs about ±3.2).
7. **A real 5-shot prompt scores like the old 2-example one, with different predictions (5.1b).** 0.216 against 0.217, 33.5% of mentions identical; the same 5-shot prompt served differently (1.4 run) is 82% identical. Shots move predictions much more than serving does, and F1 hides it.
8. **The crossover is at about 100 training documents, and it is fragile (5.1b).** Seed-mean RoBERTa is 10.4 points below the 5-shot LLM at 50 documents and 10.0 above at 100 (CI +6.1 to +13.7); per seed at 100 documents: +1.5 and +3.2 (CIs include 0) and +25.2. Quote "between 50 and 100 documents, seed-dependent". The LLM stays competitive only on legal advisor (F1 67 against 65 for full-data RoBERTa, on 100 documents).
9. **Pre-registered hypothesis 5.1 is undecided.** Its first half holds on the seed mean; its second half (LLM flat by 10 shots) needs the 10- and 20-shot levels, which did not run. The 10-shot failure has no recorded cause, and the printed "saturation = 5" is a fall-back default, not a measurement (see `notebooks/5_1b`, section 2.5).
10. **The protocol decides the LLM-vs-encoder order (4.1).** Under `unique` (sets of normalised strings per document and role) Format A's copy-to-every-occurrence step is free, and Format A LLMs move up: Qwen 14B NF4 scores 0.246 exact but 0.532 unique, against 0.315 and 0.335 for RoBERTa trained on 100 documents. Within one family the protocols agree (RoBERTa sizes x seeds, full fold: tau-b 0.91 to 0.97). The panel holds only RoBERTa at 50, 100 and 250 documents (inclusion rule: typed F1 0.10 to 0.50), so this says nothing about full-data RoBERTa.
11. **A deal-level score mostly repeats `unique` (4.2).** D1 (slot F1 over buyer, target, seller, with alias merging) ranks systems like typed unique (tau-b 0.89) and unlike typed exact (0.60); only 2 pairs reverse against unique. The strict tuple (D2) is low for everyone (best 0.33, Qwen 14B). A perfect Format A LLM scores 0.483 exact but 0.994 D1: the propagation ceiling of 1.4 is an exact-protocol effect.
12. **The LLM does not abstain (2.1).** Detect-then-type scores like Format A (0.220 vs 0.216). Giving the model the gold span among about 25 detector candidates with NONE-aware shots gives 0.344, against 0.810 with the gold spans alone: 46.6 of the 59 points between pipeline and oracle are lost to labelling wrong candidates instead of saying NONE, 12.4 to missed spans. One 3B model, 100 documents, a primary contrast that mixes serving placements; some "distractors" may be true but unannotated mentions.
13. **Extra context did not help the 3B labeller (3.1, exploratory).** Lead, retrieved, random and full-document context all score within about 3 points of no context with gold spans (0.58 to 0.61), and with detector spans retrieved context is 2.2 points *worse* (CI [-4.1, -0.4]). Retrieved context behaves like random text of the same length. One NF4 3B model and an untuned retriever: "no gain in this set-up", not "context never helps".
14. **Serving configuration moves F1 as much as the effects we test.** The same prompts score 0.675 (fp16, data-parallel) and 0.610 (NF4, model-parallel) in 3.3 and 3.1, with parse failures doubling under NF4. Compare numbers only within one serving configuration and label it in every table (extends finding 4).
15. **At deal level the picture changes (3.3).** Scored as buyer/target/seller tuples, a Format A LLM (0.512) is 14 points ahead of RoBERTa trained on 100 documents (0.370), and a one-call "pass 1" reaches 0.591. Whether this survives the 2,270-document RoBERTa is the open question; it was not scored at tuple level. The hint from a predicted tuple adds only +2.8 points [+0.0, +5.9] to mention-level F1.

## Repository layout

```
utils/                     the helper package (imported as buster_lib.utils): config, data, evaluator, stats, prompts, propagation,
                           shots, candidates, llm (HF / data-parallel / vLLM / mock back-ends), serving, cost, encoder, drift, runs,
                           tagged, lora, lora_worker, deal_metric, rank_stability, viz, synthetic; tests: pytest utils
notebooks/<id>/            a finished experiment: executed notebook, README.md (hypothesis document), workspace/
notebooks/<id>/workspace/  prereg/ (committed BEFORE the run) · runs/<run_id>/ (predictions.csv, meta.json, raw_outputs.jsonl)
                           results/ · figures/ · decisions/ · artifacts/
indev/                     git-ignored (not in the 2026-12-17 zip): stale unexecuted sources; the notebooks/ copies are canonical
```

## Conventions

- **Run ids.** `llm_<model>_fmt<A|B>_shots<k>[_<tag>]`, `roberta_n<size>_s<seed>`. A tag marks any difference in set-up (`t14` = the 1.4 run, `p-nf4` = precision arm, `nocap` = no prompt cap). **`shots<k>` is the nominal number: check `shots_kept_hist` in `meta.json` for what the prompts really held.**
- **Standard prediction schema.** `run_id, document_id, start, end, text, label, confidence, source_stage`, plus a `meta.json` with the serving set-up, GPU, token counts and the ids of the scored documents. Any run can be re-scored on any subset of its documents.
- **Pre-registration.** Hypothesis, systems, metrics and decision rule are written to `workspace/prereg/` and applied mechanically by the notebook. Committing the file before the run is what makes the order checkable; revisions made after seeing other experiments are logged in the file.
- **Dry run.** `BUSTER_DRY_RUN=1`: synthetic data, mock LLM, simulated encoders, outputs in `workspace_DRYRUN/`, figures watermarked. Plumbing only.
- **Evaluator** version 1.0.0 is frozen; a self-test (gold against gold gives F1 = 1.0 under every protocol) runs in every notebook.

## Run

```bash
pip install -r requirements.txt
pytest utils                       # 68 tests (2026-12-17 Linux: 67 pass, 1 skip; on Windows 1 known failure in test_lora.py)
BUSTER_DRY_RUN=1 jupyter lab       # rehearse any notebook on CPU
```

Real runs use Kaggle "GPU T4 × 2" with Internet on; each notebook clones this repository as `buster_lib` and restores the committed outputs of the experiments it depends on, so **push the workspaces and any patched `utils/` before cloning**.
