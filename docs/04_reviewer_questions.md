# 4 · Reviewer questions and our answers

*Status of the evidence: repository HEAD `a274ca0`, 2026-12-03, extended 2026-12-17 with D16 to D19 and revised B1, D14 (zip without `.git`; HEAD unverified). Answers are written to be given directly to a reviewer, in a rebuttal or in a live discussion. Each answer gives the short reply first, then the evidence and where to find it, then any limitation we accept. Numbers are typed exact micro-F1 unless stated; "points" means hundredths of F1 (0.035 = 3.5 points).*

*Your private preparation notes (how strong each answer is, phrases to avoid, what to fix first) are in [`05_review_prep_notes.md`](05_review_prep_notes.md). Do not share that file.*

---

## Quick index

| # | Question | Short answer |
|---|---|---|
| **A. Task, data and scope** | | |
| A1 | Why BUSTER? | Public, expert-labelled, deal-focused, and the benchmark of the paper we extend |
| A2 | Why evaluate LLMs on only 100 documents? | GPU budget; the same 100 documents every time; paired tests; key gaps far exceed the noise |
| A3 | Is the 100-document sample representative? | Random (seed 13), fixed in advance; role mix shown; rare roles flagged as noisy |
| A4 | Can you say anything about rare roles? | Only descriptively; 13 to 31 mentions per rare role is too few |
| A5 | Do results generalise beyond SEC press releases? | Not tested; out-of-domain is future work |
| A6 | Why not use BUSTER's silver data? | Out of scope for this study; planned separately |
| A7 | Are the gold labels reliable? | Taken as given; one known convention issue (repeated names) is measured explicitly |
| **B. Fairness of the comparison** | | |
| B1 | Trained encoder vs untrained LLM: is that fair? | It answers a different question; a LoRA attempt ran out of memory and is being redone |
| B2 | Is the size result really about size? | No; we report the confound ourselves and claim only the gap |
| B3 | Does your post-processing handicap the LLM? | Partly; we measured it (0.483 ceiling) and report a protocol without it |
| B4 | Why only Qwen2.5? | Control over precision, prompts and serving on our hardware; claims limited to Qwen2.5 3B to 14B |
| B5 | How much prompt engineering did you do? | One fixed design, chosen before testing; no test-set tuning |
| B6 | How were the prompt examples chosen? | Greedy coverage of all roles from the training set; nested sets |
| B7 | Do 500-word chunks hurt the LLM? | Possibly at chunk edges; overlap of 100 words; not measured separately |
| B8 | Why greedy decoding? | Deterministic and standard for extraction |
| B9 | Is counting unparsable output as "missed" unfair? | It is what a user gets; parse rates are reported (1.6% to 16%) |
| B10 | Does RoBERTa get an unfair advantage from the validation set? | At small sizes, yes; we state it |
| B11 | Are "100 documents" and "5 examples" comparable amounts of supervision? | No; about 90,000 vs 2,400 labelled words; we compare practical settings, not equal supervision |
| B12 | Was RoBERTa tuned? | No; one fixed recipe for all sizes |
| B13 | Why not a stronger encoder (RoBERTa-large, DeBERTa)? | Not tested; base model keeps continuity with the paper |
| B14 | Did you tune anything on the test fold? | No |
| B15 | Why is Format B (mention-level) worse? | Its detector finds only 61.8% of gold spans |
| **C. Metrics and statistics** | | |
| C1 | Why exact matching as the main score? | Strictest and standard; we also report relaxed and unique |
| C2 | Micro or macro F1? | Micro is primary; role macro and document macro are reported |
| C3 | How do you know differences are not luck? | Paired document bootstrap, multiple-testing control, negative controls |
| C4 | Why resample documents rather than mentions? | Mentions in a document are not independent |
| C5 | You test 165 pairs: multiple comparisons? | Benjamini-Hochberg at 5% within each family |
| C6 | Were hypotheses fixed before the results? | Yes, pre-registered with written rules; exceptions disclosed |
| C7 | Some pre-registered tolerances look badly chosen | Agreed; we report the verdicts as written and the lesson |
| C8 | Seed variance at small data sizes? | Large; all seeds reported |
| C9 | Is F1 enough to compare systems? | No; we add mention agreement |
| C10 | Your `unique` protocol uses a home-made name normalisation | Yes; a stricter version gives the same conclusion |
| C11 | Is Kendall tau over 11 systems meaningful? | Only as an effect size; the test is the paired contrast |
| C12 | Did you choose the 4.1 systems to get a result? | Entry rule and panel fixed and committed before scoring |
| C13 | Are your 11 systems independent? | Copies and serving variants excluded; seeds averaged |
| **D. Results** | | |
| D1 | Do more prompt examples help? | Recall yes, precision no; saturation undecided |
| D2 | Where does RoBERTa overtake the LLM? | Between 50 and 100 labelled documents, seed-dependent |
| D3 | Why is LLM precision so low? | Label copying, many non-answer spans, span boundaries; little role confusion |
| D4 | Do you confirm the original paper's numbers? | We cannot verify them here; we report our own like-for-like values |
| D5 | Your cost study uses slow serving | Batching measured (1.8x); vLLM not measured yet |
| D6 | How is cost defined? | GPU-seconds per document; price only scales dollars |
| D7 | What about the cost of labelling data? | Included as a break-even analysis with assumed prices |
| D8 | Does the scoring protocol change conclusions? | Yes, for LLM vs small-data RoBERTa |
| D9 | Do LLMs beat RoBERTa under `unique`? | Only RoBERTa trained on 50 to 250 documents |
| D10 | What does the deal metric add? | Mostly agrees with `unique`; adds a strict table score |
| D11 | Documents with several deals? | Pooled; BUSTER has no buyer-target links |
| D12 | Is the alias merging correct? | Manual audit in progress |
| D13 | Is there a human evaluation? | Prepared (60 blind cases), not yet completed |
| D14 | What do the quantisation results mean? | F1 barely moves but most answers change |
| D15 | Is the 0.483 ceiling real or an annotation artefact? | It reflects how repeats were annotated; that is the point |
| D16 | Does extra document context help the LLM? | Not in our test (-3.3 / -2.2 points); one 4-bit 3B model, exploratory |
| D17 | Does a two-pass (summary first) approach help? | Barely for mentions (+2.8, borderline); the summary itself is accurate as a deal table |
| D18 | Does a detector plus an LLM that can say NONE help? | No (+0.4); the model does not abstain |
| D19 | Where is the fine-tuned LLM, and why did the run fail? | Out of memory on an old code snapshot; no result yet; retry planned |
| **E. Reproducibility** | | |
| E1 | Can the results be reproduced? | Yes from saved predictions on a CPU; GPU runs need two T4s |
| E2 | Are runs deterministic? | Within one set-up yes; batch and precision changes alter outputs |
| E3 | How much compute did this take? | Roughly 25 T4 GPU-hours for all GPU runs (estimate) |
| E4 | Code and data availability? | Code MIT-licensed with all predictions; data from Hugging Face |
| **F. Contribution** | | |
| F1 | What is new? | Five findings, listed |
| F2 | Why should practitioners care? | Small labelled sets beat few-shot LLMs here; report the protocol |
| F3 | What are the main limitations? | Listed honestly |
| F4 | Risks of using such systems in finance? | Errors are frequent; human review needed |

---

## A. Task, data and scope

### A1. Why BUSTER?
**Answer.** BUSTER is a public, expert-annotated benchmark built specifically for business transactions (who bought whom, from whom, with which advisors). It is also the benchmark of the paper we extend, which keeps our results comparable.
**Evidence.** Hugging Face `expertai/BUSTER`; 3,779 documents in five folds; six roles.

### A2. Why are LLMs evaluated on only 100 test documents?
**Answer.** GPU time. A 5-example prompt costs about 21 seconds per document with standard serving on our hardware, so each LLM configuration on the full test fold would take about 4.4 hours. We used the same 100 randomly chosen documents for every LLM run, compared systems in a paired way, and do not interpret differences smaller than the 95% interval (about ±3 points). The central result, a gap of 43 to 46 points to RoBERTa, is far outside that interval. RoBERTa results and the 0.483 ceiling are on all 754 test documents.
**Evidence.** 5.1b timings (4.4 to 20.8 s/doc); `notebooks/1_1/README.md`.
**Limitation.** Smaller effects among LLMs (a few points) are not resolvable at this size. Full-fold LLM scoring is planned once faster serving works.

### A3. Is the 100-document sample representative?
**Answer.** It is a simple random sample of the test fold (seed 13), drawn once before any LLM run and stored as a file, so no experiment could choose its documents. It holds 542 gold mentions: 224 buyer, 203 target, 47 seller, 13 legal advisor, 24 other advisor, 31 revenue. Full-data RoBERTa scores 0.680 on it and 0.709 on the full fold, so it is slightly harder than average.
**Evidence.** `notebooks/*/workspace/artifacts/sample_ids.txt` (identical in every experiment).

### A4. Can you say anything about the rare roles?
**Answer.** Only descriptively. With 13 legal-advisor and 24 other-advisor mentions in the sample, per-role scores are too noisy for claims. For example, the 14B model reaches 88.9 F1 on legal advisors, but that rests on 13 mentions and we do not draw a conclusion from it.

### A5. Do your results generalise beyond SEC press releases?
**Answer.** We have not tested other domains or languages. All conclusions are about English M&A press releases from SEC filings. Out-of-domain evaluation is listed as future work.

### A6. Why not use BUSTER's silver (automatically labelled) data?
**Answer.** This study compares systems trained or prompted with gold data only, so that supervision is clean and comparable. Silver data (about 6,200 documents) and LLM-generated labels are separate planned studies.

### A7. Are the gold labels reliable?
**Answer.** We take BUSTER's labels as given. One labelling convention matters a lot and we measured it: not every repeat of a company name is annotated. Copying a correct label to every repeat therefore produces "false" marks. We quantified this as a ceiling of 0.483 F1 for a perfect system under exact matching (B3, D15).
**Limitation.** We have not audited annotation errors; disagreement-based error detection is planned.

---

## B. Fairness of the comparison

### B1. You compare a fine-tuned encoder with a prompted, untuned LLM. Is that fair?
**Answer.** The comparison answers a practical question that many teams face: use a few-shot LLM with no labelled data, or label some documents and train a small model? Our learning-curve experiment shows how much labelled data makes training worth it (between 50 and 100 documents here). We agree it does not answer whether a fine-tuned LLM would match the encoder. That arm (LoRA fine-tuning of Qwen2.5) was attempted on 2026-12-15 but has not produced results (the full training ran out of memory on an outdated code snapshot; a retry is planned), so in the current version we describe the study as "few-shot LLMs versus a fine-tuned encoder", not "LLMs versus encoders".

### B2. Is the model-size result really about model size?
**Answer.** No, and we say so. In that experiment the 3B model ran in 16-bit while the 7B and 14B ran in 4-bit, and a prompt-length cap reduced most prompts to about 2 examples. We measured the precision effect separately: switching the 3B from 16-bit to 4-bit moved F1 by −0.5 points, comparable to the size steps themselves. We therefore claim only that **no size from 3B to 14B comes close to RoBERTa** (gaps of 43 to 46 points), not that F1 follows size.
**Evidence.** `notebooks/1_1/README.md`, `notebooks/1_1a/README.md`.
**Planned.** A rerun with one precision for all sizes and full 5-example prompts.

### B3. Does your post-processing handicap the LLM?
**Answer.** Partly, and we measured by how much. The LLM returns (name, role) pairs and we copy each label to every occurrence of the name. Feeding the **gold** answers through the same step gives only 0.483 F1, because annotators did not label every repeat: copying adds 8,754 unmatched marks, while role conflicts account for only 18 errors. We report this ceiling next to every LLM result, tested an alternative mention-level format (it did not help, B15), and show results under the `unique` protocol, where the ceiling disappears (0.996) (D8).
**Evidence.** `notebooks/1_4/README.md`; `notebooks/4_2/README.md` (oracle row).

### B4. Why only the Qwen2.5 family?
**Answer.** One open-weight family let us control everything that turned out to matter: number precision, prompt length, decoding and serving, on two 16 GB GPUs, and it continues the original paper's model choice. Our claims are limited to Qwen2.5-Instruct 3B to 14B. We do not generalise to other or larger LLMs.

### B5. How much prompt engineering did you do?
**Answer.** One prompt design, fixed before testing: task instructions with role definitions, worked examples chosen automatically from the training set, JSON output. We did not tune prompts on the test fold. The prompt may not be optimal; guideline-enriched prompts are a separate planned study.

### B6. How were the prompt examples chosen?
**Answer.** Automatically from the training folds, by greedy coverage: each next example is the one that adds the most missing roles. The order is stored, and k-example prompts use the first k, so prompt sets are nested (the 3-example prompt contains the 1-example one). This removes example choice as a source of variation between shot levels.

### B7. Do the 500-word chunks hurt the LLM?
**Answer.** Possibly a little at chunk edges. Chunks overlap by 100 words and labels are combined across chunks by majority. We have not measured the chunking effect in isolation. Most documents are long (about 87% exceed RoBERTa's 512-token window), so both systems process documents in pieces.

### B8. Why greedy decoding?
**Answer.** Extraction needs one answer, not variety. Greedy decoding (temperature 0) is deterministic for a given set-up and is the usual choice for structured extraction.

### B9. Is counting unparsable LLM output as "missed" unfair?
**Answer.** It reflects what a user of the system would get. We report the parse-failure rate for every run: 1.6% for the 16-bit 3B in 1.1, about 5% for real 5-example prompts, and up to 16% for 4-bit models, so readers can see how much of each score it explains.

### B10. Does RoBERTa get an unfair advantage from the validation set?
**Answer.** At small training sizes, yes, and we state it. RoBERTa chooses its best checkpoint on a 755-document validation fold even when it trains on 50 or 100 documents, which is more labelled data than a real small-data project would have. The crossover point should therefore be read as optimistic for RoBERTa.

### B11. Are "100 labelled documents" and "5 prompt examples" comparable amounts of supervision?
**Answer.** No. 100 documents hold roughly 90,000 labelled words; five examples hold about 2,400. We do not claim equal supervision. We compare two realistic options: label about 100 documents and train, or write a prompt with a handful of examples.

### B12. Was RoBERTa tuned?
**Answer.** No. One fixed recipe for all sizes (5 epochs, learning rate 3e-5, batch 16, 512-token windows with 128 overlap, best epoch by validation loss; extended to 10 epochs for 100 documents or fewer if the last epoch was best). Small-data results are therefore a lower bound: 9 of 21 runs used the extension and 7 of those were still improving.

### B13. Why not a stronger encoder such as RoBERTa-large or DeBERTa?
**Answer.** RoBERTa-base keeps continuity with the paper and already outperforms every LLM configuration we tested by a wide margin. A stronger encoder would widen, not close, that gap, so it would not change our conclusions. It remains a useful addition.

### B14. Did you tune anything on the test fold?
**Answer.** No. The test fold (fold 5) is used only for final scores. RoBERTa checkpoints are selected on fold 4. The GLiNER threshold (0.3) was not tuned at all.

### B15. Why is the mention-level format (Format B) worse?
**Answer.** Because candidate detection, not role assignment, is the bottleneck. With gold candidate spans the same 3B reaches 0.810 typed and 0.958 untyped F1. With realistic GLiNER candidates it reaches 0.180, 3.5 points below Format A [−6.6, −0.4], because GLiNER finds only 61.8% of gold spans exactly. We conclude that span detection is the hard part.
**Limitation.** One model and an untuned detector.

---

## C. Metrics and statistics

### C1. Why exact matching as the main score?
**Answer.** It is the strictest and most common score for this task: span and role must both be right. Because our results show the scoring rule matters, we also report relaxed matching (overlap of at least half) and unique-entity matching, and we test explicitly whether they change rankings (D8).

### C2. Micro or macro F1?
**Answer.** Typed exact micro-F1 is primary (pooled over all mentions). We also report role macro-F1 (average of the six role scores), document macro-F1, and an error breakdown (correct, wrong role, boundary, missed, spurious).

### C3. How do you know the differences are not luck?
**Answer.** Every comparison uses a paired document bootstrap: we resample the test documents with replacement (1,000 times; 20,000 for the protocol study), score both systems on the same resample, and read the interval of the difference. One shared set of resamples (seed 13) is used everywhere. In the protocol study we also add negative controls, the same model served in three different ways, which produced zero significant differences.

### C4. Why resample documents and not mentions?
**Answer.** Mentions in one document share context and are often the same company, so they are not independent. Resampling whole documents keeps that dependence and gives honest, wider intervals.

### C5. You compare 165 pairs. What about multiple comparisons?
**Answer.** We apply Benjamini-Hochberg false-discovery-rate control at 5% within each family of tests (typed protocols, untyped protocols, deal metric), and only count a reversal if it survives that correction.

### C6. Were the hypotheses fixed before seeing the results?
**Answer.** Yes. Each experiment has a pre-registration file with the hypothesis, systems, documents, metrics and a written three-valued decision rule (supported / not supported / undecided), applied mechanically by the notebook. For the protocol and deal-metric studies the file was committed to version control before the run, which can be verified in the repository history. Exceptions we disclose: the encoder learning-curve pre-registration was written at run time, and the precision experiment was added after we found the size confound.

### C7. Some of your pre-registered tolerances look badly chosen.
**Answer.** We agree and report the verdicts exactly as the rules gave them. In the precision experiment the "no gain" tolerance (0.005) was smaller than the noise, so the rule failed on a 1.85-point difference that is inside the interval. In the size experiment the "does not fall with size" check had no tolerance and passed on a +0.04-point step. Later pre-registrations use a tolerance at least as wide as the interval half-width (about 3 points).

### C8. How large is seed variance at small data sizes?
**Answer.** Large. With 100 training documents the three RoBERTa seeds score 0.24 to 0.48 on the full test fold (standard deviation 0.14). We report every seed, and conclusions that depend on seeds are stated per seed (D2).

### C9. Is F1 enough to compare systems?
**Answer.** No. Two runs can have the same F1 with very different predictions. Changing only the number precision of the 3B changed 56 to 75% of its predicted mentions while F1 moved by under a point (except 4-bit FP4, −5.8 points). We report mention agreement between runs alongside F1.

### C10. The `unique` protocol uses your own name normalisation.
**Answer.** Yes; the original paper's normalisation rule was not available to us. To check that conclusions do not depend on it, we repeated the analysis with a stricter normalisation (removing legal suffixes such as "Inc." and a leading "the"): 17 of the 19 `unique` reversals remain.

### C11. Is Kendall's tau over 11 systems meaningful?
**Answer.** Only as a summary of how similar two rankings are. Tau below 1 can arise from noise between near-tied systems, so we do not test with it. Our test is the paired, corrected contrast for each pair of systems. Tau (exact vs unique 0.64 [0.45, 0.75]) is reported as an effect size.

### C12. Did you choose the systems in the protocol study to obtain a result?
**Answer.** No. The entry rule (typed exact F1 between 0.10 and 0.50 on the sample, one run per configuration) and the resulting 11-system panel were written into a panel file and committed with the pre-registration before any protocol score was computed. Excluded systems and reasons are listed in the design document.

### C13. Are your 11 systems independent?
**Answer.** They are distinct configurations. Exact copies and serving variants of the same configuration were excluded from the main panel (they form the negative control instead), and RoBERTa seeds of one size are averaged inside each resample rather than counted as separate systems.

---

## D. Results

### D1. Do more prompt examples help?
**Answer.** They raise recall but not precision. For Qwen2.5-3B, F1 is 0.115, 0.186, 0.205 and 0.216 at 0, 1, 3 and 5 examples. Recall rises from 0.11 to 0.46, precision stays at 0.12 to 0.14, and spurious marks grow from 425 to 1,447 (542 gold mentions). Only the first example gives a clear gain (+7.1 points). Whether the curve flattens by 10 examples is undecided: the 10- and 20-example levels have not completed.

### D2. At how many labelled documents does RoBERTa overtake the LLM?
**Answer.** Between 50 and 100 documents, depending on the seed. Averaged over three seeds, RoBERTa is 10.4 points below the 5-example LLM at 50 documents and 10.0 points above at 100 [+6.1, +13.7]. Per seed at 100 documents the margins are +1.5 and +3.2 (not significant) and +25.2 (significant). With the validation-set caveat (B10), this point is if anything optimistic for RoBERTa.

### D3. Why is the LLM's precision so low?
**Answer.** We measured three contributions. (1) Copying labels to every occurrence of a name produces marks on unannotated repeats (the 0.483 ceiling). (2) The model marks many spans that are not answers, and this grows with more examples and larger models (1.7 to 3.1 spurious marks per gold mention from 3B to 14B; RoBERTa 0.3). (3) Exact span boundaries are hard. Role confusion itself is small: given gold spans, the 3B labels roles with 0.958 untyped and 0.810 typed F1.

### D4. Do you confirm the original paper's numbers (for example a 554x cost gap)?
**Answer.** We cannot verify them directly, because the paper's measurement set-up is not available to us. On our hardware the like-for-like ratio with unbatched Hugging Face serving is 1,672x the cost of RoBERTa inference on the same GPU type. We report our own measurements and do not mix them with the paper's.

### D5. Your cost study uses slow serving; modern engines are faster.
**Answer.** We measured batching: it halves the LLM's cost (41.6 to 23.1 GPU-seconds per document) at equal quality (F1 0.218 vs 0.216, 95.8% identical predictions), reducing the gap from 1,672x to 928x. Our vLLM arms (with and without prefix caching) did not start because of a process-launch issue in our code, so we make **no claim about vLLM**; the current cost result is for standard Hugging Face serving only.
**Planned.** Fix the launch and repeat with two timing runs per arm.

### D6. How exactly is cost defined?
**Answer.** GPU-seconds per document: wall-clock time multiplied by the number of GPUs allocated. Dollar figures multiply this by assumed hourly prices (0.20, 0.50 and 1.00 USD per GPU-hour). Because both systems run on the same GPU type, the cost **ratio** does not depend on the price. One timing run per arm; warm-up documents are excluded.

### D7. What about the cost of labelling training data?
**Answer.** We include it in a break-even analysis. With labels free, RoBERTa's training cost (29 minutes on two T4s) is recovered after 84 to 152 documents. At an assumed 1 USD per labelled document (2,270 documents), break-even is about 0.4 to 0.7 million documents at the middle price. These depend on the assumed prices and are shown as scenarios.

### D8. Does the choice of scoring protocol change conclusions?
**Answer.** Yes, for comparisons between LLMs and small-data RoBERTa models. Among 165 paired contrasts, 20 show a significant reversal of order after correction; 19 involve the `unique` protocol, and 18 are an LLM against RoBERTa. For example, Qwen 14B is 7 points below RoBERTa trained on 100 documents under exact matching and 20 points above it under `unique`. Among RoBERTa models alone, rankings barely change (tau 0.91 to 0.97), and the negative controls show no reversals. We therefore recommend reporting the protocol with every LLM-versus-encoder comparison.
**Evidence.** `notebooks/4_1/README.md`.

### D9. So do LLMs beat RoBERTa under `unique`?
**Answer.** Only RoBERTa trained on 50 to 250 documents. Full-data RoBERTa was outside the panel's quality band and is far ahead under every protocol. We make no claim that LLMs beat a fully trained encoder.

### D10. What does the deal-level metric add over existing scores?
**Answer.** Less than a new ranking. Slot-level deal F1 (D1) ranks systems almost like `unique` (tau 0.89), with only 2 significant reversals against it, compared with 9 against exact matching. Its real addition is the strict deal-table score (D2: buyer, target and seller all exactly right), which shows that none of the 11 systems tested produces a correct table for more than a third of documents (best 0.33). We present the deal view as closer to user needs, not as a different ranking.

### D11. How do you handle documents that describe several deals?
**Answer.** BUSTER labels the role of each mention but does not link buyers to their targets, so we pool all of a document's buyers, targets and sellers into one deal table. A document with two deals cannot be checked pair by pair. We state this as a limitation of the metric.

### D12. Is the alias merging (for example "Acme" = "Acme Technologies") correct?
**Answer.** The rule merges names whose words are a prefix of each other. On the validation fold it merges 310 pairs of name keys. A manual audit of 50 sampled merges is in progress; the pre-registered rule is to drop alias merging if more than 2% are wrong, and the results will be reported either way.

### D13. Is there a human evaluation?
**Answer.** It is prepared and not yet completed: 60 blind cases where the deal metric and exact matching prefer different systems, with left/right order randomised and system names hidden, asking which deal table an analyst would rather use. Its decision rule is pre-registered.

### D14. What do the quantisation results mean in practice?
**Answer.** F1 alone would suggest 8-bit and 4-bit models are nearly free (except FP4, −5.8 points for the 3B, −2.0 for RoBERTa), but most individual predictions change and 4-bit models produce longer, less well-formed output (parse failures up to 16%). Anyone comparing systems run at different precisions should report agreement, not only F1. The same holds for serving set-up: in two later experiments the identical prompts scored 0.675 (16-bit, two GPUs in parallel) and 0.610 (4-bit, model split over two GPUs), with unparsable output doubling in the 4-bit case, so we label the set-up next to every number.

### D15. Is the 0.483 ceiling a real limit or an annotation artefact?
**Answer.** Both, and that is the point. It arises because the annotations do not mark every repeat of a name, while Format A labels every repeat. Under exact matching against these annotations, that pipeline cannot exceed 0.483, so LLM numbers under exact matching should be read against it. Under `unique` and deal-level scores the same pipeline reaches 0.99.

### D16. Does giving the LLM more of the document help?
**Answer.** Not in our test. We gave a 3B model the opening of the document, the most deal-like sentences, random sentences of the same length, or the whole document. With the true names supplied, scores stayed within about 3 points of no context (0.58 to 0.61); with the detector's candidates, deal sentences were 2.2 points worse (CI [-4.1, -0.4]). Deal-relevant text did no better than random text, so the effect is not about content. Limitations we accept: one 4-bit 3B model (the same prompts score 6.5 points higher in 16-bit), a simple keyword retriever, 100 documents, and the run was exploratory, not pre-registered.
**Evidence.** `notebooks/3_1/README.md`.

### D17. Does writing a deal summary first and using it as a hint help?
**Answer.** Slightly, and not convincingly, for single mentions: +2.8 points [+0.0, +5.9] (0.222 to 0.250), with the lower end at zero. Detector misses and wrong candidates, which the hint cannot fix, dominate. The summary itself is useful: scored as a deal table it reaches 0.591, against 0.512 for the plain prompt and 0.370 for RoBERTa trained on 100 documents. We have not yet scored the 2,270-document RoBERTa the same way, so we do not claim the LLM beats the encoder at deal level.
**Evidence.** `notebooks/3_3/README.md`.

### D18. Does a detector plus an LLM that can answer "none" help?
**Answer.** No. 0.220 against 0.216 for the plain prompt (+0.4 [-3.2, +3.8]). Even with the right name among the candidates the model labels about half the wrong ones instead of answering `NONE` (score 0.344 against 0.810 with only right names), so the weakness is abstention, not role choice. Some "wrong" candidates may be real companies the annotators did not mark; an error analysis of that is planned.
**Evidence.** `notebooks/2_1/README.md`.

### D19. Where is the fine-tuned LLM, and why did the run fail?
**Answer.** We attempted LoRA fine-tuning of a 1.5B Qwen on 2026-12-15. Our output format (text copied with role tags) passes the gold labels through perfectly (F1 1.000), and a short training test ran, but the full training ran out of GPU memory. The notebook was running an outdated pinned snapshot of the code, and the failed memory request equals the size of the full-vocabulary scores for the longest training chunk, which the current code is written to avoid (this match is our inference, not yet confirmed on a GPU). We therefore make no claim about fine-tuned LLMs yet and will report the retry, with the model size stated.
**Evidence.** `notebooks/1_2/README.md`.

---

## E. Reproducibility

### E1. Can the results be reproduced?
**Answer.** Yes. Every run stores its predictions (one row per predicted mention) and its full settings (model, precision, prompt sizes, GPU, timing, document ids). All scores can be recomputed from these files on a CPU, which is how the protocol and deal-metric studies were done. The scorer is frozen and self-tested in every notebook, and the code has 68 unit tests. New GPU runs need two 16 GB T4 GPUs.

### E2. Are the runs deterministic?
**Answer.** Within one set-up, yes: an identical re-run of the 3B reproduced every output. Changing batch size, precision or prompt length changes greedy outputs; two 3B runs that differed in these settings agreed on only 34% of mentions while scoring 0.215 and 0.217. This is why we report mention agreement.

### E3. How much compute did this take?
**Answer.** Roughly 25 T4 GPU-hours for all reported GPU runs: the 21-run RoBERTa learning curve about 4.8 hours on two GPUs (about 10 GPU-hours), the output-format study about 5.5 GPU-hours, the size sweep about 4 GPU-hours, the shots study about 67 minutes on two GPUs, plus the precision and cost runs (a few GPU-hours together). The protocol and deal-metric studies need only a CPU (about 1 to 2 minutes each).
*(This total is an estimate from the recorded timings, not a single logged figure.)*

### E4. Will code and data be available?
**Answer.** The code is released under the MIT licence together with every prediction file, pre-registration and results table. The data is the public BUSTER dataset on Hugging Face; models are public Hugging Face checkpoints.

---

## F. Contribution

### F1. What is new in this work?
**Answer.**
1. A measured ceiling showing that part of the LLM's "over-generation" on BUSTER comes from the label-copying pipeline, not the model (0.483 under exact matching).
2. Evidence, with paired tests, multiple-testing control and negative controls, that the scoring protocol can reverse LLM-versus-encoder rankings.
3. A data-efficiency crossover between few-shot LLMs and a fine-tuned encoder (50 to 100 labelled documents, seed-dependent).
4. A demonstration that F1 hides large prediction changes under quantisation and serving changes.
5. A deal-level evaluation, and the finding that it largely agrees with unique-entity scoring.

### F2. Why should practitioners care?
**Answer.** On this task, labelling roughly 100 documents and training a small encoder beats few-shot Qwen2.5 3B to 14B and costs hundreds of times less to run. And when reporting LLM results, the scoring protocol must be named, because it can reverse the conclusion.

### F3. What are the main limitations?
**Answer.** One LLM family (Qwen2.5, 3B to 14B); LLM results on 100 documents; no fine-tuned LLM yet; the size comparison is confounded by precision and prompt length; cost measured for standard serving only; one domain and language; the deal metric pools multi-deal documents and its alias rule is still being audited; the human evaluation is not yet complete.

### F4. Are there risks in using such systems for financial analysis?
**Answer.** Yes. The best system we tested scores about 0.7 F1, and none of the systems in the deal-metric study produced a fully correct deal table for more than a third of documents. Outputs should support, not replace, human analysts, especially for rare but important fields such as advisors and revenue figures.
