# 1.4 · When does the output format limit LLM entity extraction? Label propagation on BUSTER

Status: **run** (one Tesla T4, about 5.5 GPU-hours).
Notebook: [`1_4_label_propagation.ipynb`](1_4_label_propagation.ipynb) · Pre-registration: [`workspace/prereg/1.4.md`](workspace/prereg/1.4.md) · Decision file: [`workspace/decisions/1.4_output_format.json`](workspace/decisions/1.4_output_format.json)

This document is self-contained: it defines the task, data, metrics and protocol, so it can be read without any other write-up.

## Abstract

LLM-based entity extraction commonly asks a model for (text, label) pairs and then copies each label to every occurrence of that string in the document. This post-processing, called label propagation here, can cap accuracy no matter how good the model is. This study measures that cap on BUSTER, a benchmark of English M&A press releases with six entity roles, and tests whether a mention-level output format removes it. A perfect-LLM oracle reaches only **0.483** typed exact micro-F1 on the full test fold (754 documents), but the loss comes from labelling occurrences the annotators did not mark, not from strings that carry two roles: role conflicts touch 1.0% of mentions and cost about 0.4 points. In a controlled comparison with Qwen2.5-3B-Instruct on 100 documents, the mention-level format scores 0.810 when given gold spans but only 0.180 with spans from a zero-shot detector, which is 3.5 points below the baseline's 0.215 (95% CI of the difference: -6.6 to -0.4). The practical bottleneck is span detection and occurrence handling, not role assignment.

## Key findings

- **The propagation limit is real.** A perfect LLM scores 0.483 (95% CI 0.470 to 0.498) when labels are expanded to all occurrences.
- **Expansion, not collapse, causes it.** With expansion switched off the ceiling is 0.996. The pipeline creates 8,754 spurious predictions on the test fold but only 18 wrong-role errors.
- **Role conflicts are rare.** 17 of 754 documents (2.3%) and 41 of 4,163 mentions (1.0%) contain the same string with two gold roles.
- **The mention-level format only wins with gold spans.** +59.5 points with gold spans (an upper bound that leaks the answer), -3.5 points with realistic spans, and a higher JSON parse-failure rate (13.6% against 5.7%).

## 1. Introduction and motivation

Extracting who buys, sells and advises in a deal is a core step in due-diligence and compliance screening of corporate announcements, and prompted LLMs are an attractive alternative to training a tagger. A typical pipeline asks the model for a JSON list of `{text, label}` pairs. A string has no position, so the pipeline must give each distinct string in a document a single label and then apply it to every occurrence.

This step is easy to overlook. Reported F1 mixes the quality of the model with the limits of the output contract, so a low score cannot be traced to either. Two questions follow. How much accuracy does the contract itself forbid, even for a perfect model? And does a format that labels each mention separately remove that limit once candidate spans must come from a real detector instead of gold annotations?

**Gap addressed.** Studies of LLM extraction usually report end-to-end scores, and format comparisons often supply gold spans, which hides the cost of finding them. This study isolates the ceiling of the output contract with an oracle experiment and compares formats under both optimistic (gold span) and realistic (detected span) conditions.

## 2. Research questions and hypotheses

Hypotheses, systems, metrics and decision rules were fixed in a pre-registration file and applied mechanically by code, so they could not be adjusted after seeing results.

| ID | Hypothesis | Decision rule | Outcome |
|---|---|---|---|
| H1 | Collapsing to one label per (document, string) and expanding to all occurrences caps typed F1 for a perfect LLM. | Propagation is a real limit if the oracle ceiling is at most 0.98. | **Supported.** Ceiling 0.483. |
| H2 | A mention-level format raises typed F1 over the text-and-label format. | Gain of at least 2 points with the 95% paired-bootstrap CI above zero. | **Not supported.** -3.5 points [-6.6, -0.4] with realistic spans. |
| H3 | Strings with two different gold roles in one document exist but are rare. | Descriptive. | 2.3% of documents, 1.0% of mentions. |

## 3. Study design

### 3.1 Task and data

BUSTER is an entity-recognition benchmark built from English business-transaction documents (EDGAR press releases). Six roles are annotated: buying company, selling company, acquired company, legal advisor, other advisor, and annual revenue. Gold data is divided into five folds.

| Split | Folds | Documents | Mentions | Use |
|---|---|---|---|---|
| Train | 1 to 3 | 2,270 | 12,486 | few-shot example selection |
| Validation | 4 | 755 | 4,096 | not used for tuning in this study |
| Test | 5 | 754 | 4,163 | oracle and exposure analysis |
| LLM sample | 100 documents from fold 5, seed 13 | 100 | 542 | LLM runs |

The sample contains 224 buying, 47 selling, 203 acquired, 13 legal-advisor, 24 other-advisor and 31 revenue mentions. It is verified to be a subset of the test fold. LLM runs use a sample because of GPU time.

### 3.2 Output formats and propagation

| | Format A (text and label) | Format B (mention-level) |
|---|---|---|
| Model sees | the text chunk | the chunk with numbered tags such as `[3]` before each candidate mention, plus the candidate list |
| Model returns | JSON list of `{"text", "label"}` | JSON list of `{"index", "label"}`, with `NONE` allowed |
| Positions come from | string search and propagation | the candidate list |
| Can mislabel a repeated string | yes, by construction | no |

Format A propagation: take the majority label per string (ties go to the first mention), then apply it to every occurrence, longest strings first, with word-boundary matching.

### 3.3 Three experiments

1. **Oracle ceiling.** Gold annotations stand in for a perfect LLM and pass through the Format A post-processing. Two variants separate the causes: *expand to all occurrences* (the real pipeline) and *collapse on gold spans only* (relabels only the gold spans, so it measures role conflicts alone). Collapsing cannot change an untyped score, so any untyped loss is purely the expansion effect.
2. **Exposure.** Count (document, string) pairs whose gold mentions carry two or more different roles.
3. **Controlled format comparison.** Same model, documents, chunking and examples; only the output contract changes. Format B is run with two candidate sources: *gold spans*, which cannot make span errors and so give an upper bound, and *stage-1 spans* from a zero-shot GLiNER detector at threshold 0.3, which is the realistic setting and the basis for the decision.

### 3.4 Model and prompting

Qwen2.5-3B-Instruct (3.086 B parameters, bf16) served with Hugging Face Transformers, greedy decoding, up to 768 new tokens. Prompts use 5 few-shot examples chosen from folds 1 to 3 by greedy label coverage, so the first examples cover as many roles as possible. Documents are split into chunks of 500 words with 100 words of overlap. A chunk whose output is not a parseable JSON list yields no predictions and is counted as misses.

### 3.5 Metrics and statistics

- **Typed exact micro-F1:** a prediction counts only if span and role both match.
- **Untyped F1:** role ignored, which separates where an entity is from what role it has.
- **Role macro-F1:** mean of the six per-role F1 values.
- **Error taxonomy:** correct, wrong role, boundary, missed, spurious.
- **Paired document bootstrap:** 1,000 resamples of whole documents with a shared index matrix (seed 13), so document difficulty cancels in differences. An evaluator self-test confirms that gold scored against gold gives F1 = 1.0 under every protocol.

## 4. Results

### 4.1 The oracle ceiling is 0.483, and expansion causes it

A perfect LLM scores 0.483 typed exact micro-F1 on the full test fold when labels are expanded to every occurrence. Recall stays at 0.991, but precision falls to 0.319.

![Bar chart of the oracle ceiling: about 0.48 when labels are expanded to all occurrences and about 1.0 when only gold spans are relabelled](outputs/fig1_oracle_ceiling.png)

**Figure 1.** Exact micro-F1 of a perfect LLM under the two propagation variants, full test fold (754 documents). Error bars are 95% bootstrap intervals; the dashed line marks the 0.98 rule.

| Variant | Scoring | Precision | Recall | F1 | 95% CI |
|---|---|---|---|---|---|
| Expand to all occurrences | typed | 0.319 | 0.991 | 0.483 | 0.470 to 0.498 |
| Expand to all occurrences | untyped | 0.321 | 0.995 | 0.485 | 0.472 to 0.500 |
| Collapse on gold spans only | typed | 0.996 | 0.996 | 0.996 | 0.993 to 0.998 |
| Collapse on gold spans only | untyped | 1.000 | 1.000 | 1.000 | n/a |

| Variant | Correct | Wrong role | Boundary | Missed | Spurious |
|---|---|---|---|---|---|
| Expand to all occurrences | 4,124 | 18 | 21 | 0 | **8,754** |
| Collapse on gold spans only | 4,145 | 18 | 0 | 0 | 0 |

The error counts locate the cause. Copying a label to every occurrence of a string creates 8,754 predictions that the annotators did not mark, while role collapse produces only 18 wrong-role mentions out of 4,163 (0.4%). The 100-document sample gives the same picture: 0.499 with expansion and 0.993 without.

### 4.2 Role conflicts exist but are rare

| Scope | Documents affected | Conflicting strings | Mentions in conflicts |
|---|---|---|---|
| Test fold (754 documents) | 17 (2.3%) | 18 | 41 of 4,163 (1.0%) |
| 100-document sample | 3 (3.0%) | 4 | 9 of 542 (1.7%) |

The conflicts are genuine. Symetra Financial Corporation is the acquired company in a headline and the buyer later in the text, and Rex Tokyo is sold and later bought back. They are too infrequent to explain the 0.483 ceiling.

### 4.3 The mention-level format wins only when spans are given

With gold spans, Format B reaches 0.810 typed F1 against 0.215 for Format A. With spans from a realistic detector it falls to 0.180.

![Left: typed F1 of Format A, Format B with gold spans and Format B with detected spans. Right: paired difference to Format A with confidence intervals](outputs/fig2_format_comparison.png)

**Figure 2.** Left: typed exact micro-F1 on 100 documents with 95% bootstrap intervals. Right: paired difference to Format A with 95% interval; the dashed line is the pre-registered +2 point threshold. *Gold spans leak the answer and give an upper bound only.

| System | Typed F1 | 95% CI | Precision | Recall | Role macro-F1 | Untyped F1 | Parse failures |
|---|---|---|---|---|---|---|---|
| Format A (text and label) | 0.215 | 0.186 to 0.246 | 0.141 | 0.458 | 0.256 | 0.250 | 5.7% |
| Format B, gold spans | 0.810 | 0.763 to 0.855 | 0.845 | 0.777 | 0.803 | 0.958 | 6.0% |
| Format B, stage-1 spans | 0.180 | 0.153 to 0.206 | 0.119 | 0.373 | 0.139 | 0.227 | 13.6% |

| System | Wrong role | Spurious | Missed | Wrong-role rate |
|---|---|---|---|---|
| Format A (text and label) | 40 | 1,434 | 212 | 0.139 |
| Format B, gold spans | 77 | 0 | 44 | 0.155 |
| Format B, stage-1 spans | 52 | 1,422 | 264 | 0.205 |

The paired bootstrap gives +59.5 points [+54.6, +64.5] for gold spans and -3.5 points [-6.6, -0.4] for stage-1 spans, with a probability of 0.01 that Format B beats Format A. The detector finds only 61.8% of gold spans exactly and proposes 23.2 candidates per document.

### 4.4 Cost and reliability

| Run | Chunks called | Parse failures | Tokens in per document | Tokens out per document |
|---|---|---|---|---|
| Format A | 245 | 14 (5.7%) | 12,265 | 236 |
| Format B, gold spans | 133 | 8 (6.0%) | 7,803 | 87 |
| Format B, stage-1 spans | 242 | 33 (13.6%) | 14,210 | 390 |

Format B with gold spans is cheaper because chunks without candidates are skipped. With stage-1 spans it needs more tokens than Format A and fails to produce parseable JSON more than twice as often.

## 5. Discussion

1. **The limit is real but misattributed.** The motivating story, one company with two roles, is true but rare. The dominant loss is expansion: labels are copied to occurrences the annotation does not mark, so precision collapses even for a perfect model.
2. **The baseline's low precision shares that cause.** Format A makes 1,434 spurious predictions on 100 documents, the same pattern the oracle shows. Fixing occurrence handling is likely to matter more than changing the output format.
3. **Role assignment is largely solved given the right span.** Format B with gold spans reaches an untyped F1 of 0.958 even with a 3B model. The hard part is finding the spans.
4. **A format change is not free.** A mention-level contract needs a detector. Its recall ceiling of 61.8% caps the whole system, and the extra false candidates are often labelled with a role instead of `NONE`.

**Recommendation under the tested conditions:** keep the text-and-label format, and look to occurrence handling and candidate quality before redesigning the output contract.

## 6. Limitations

- **One model, one run.** Only Qwen2.5-3B-Instruct, greedy decoding, no repeated seeds. Larger models may handle `NONE` decisions differently.
- **Small LLM sample.** 100 documents and 542 mentions give wide intervals, and role-level numbers (13 legal-advisor and 31 revenue mentions) are noisy. The oracle analysis uses all 754 test documents.
- **The ceiling depends on the propagation convention.** If the intended pipeline matches differently, or the annotation guidelines mark only some occurrences, the 0.483 changes. The convention should be checked against the dataset's annotation rules.
- **Untuned detector.** The threshold of 0.3 was a placeholder and was not selected on the validation fold. A better detector could change H2.
- **Parse failures count as misses,** so Format B's score also reflects prompt and decoding choices, not only the format.
- **Format B changes the task.** It classifies given spans, so its gain is better mention-level role assignment, not better extraction.
- **Chunk edges.** Mentions cut by a chunk boundary are hidden in that chunk; the 100-word overlap mitigates this.

## 7. Conclusion and future work

Label propagation caps text-and-label extraction at 0.483 on BUSTER, but nearly all of that loss comes from expanding labels to unannotated occurrences, and a mention-level format does not repair it once spans must be detected. Natural next steps are to test a variant without all-occurrence expansion, to tune or train the span detector, to reduce parse failures with a stricter schema, and to repeat the study on the full fold and with larger models.

## 8. Reproducibility

| Item | Value |
|---|---|
| Code | `buster_lib` helper package (BUSTER-bench repository) and one Jupyter notebook that runs every step |
| Evaluator | version 1.0.0, frozen |
| Seeds | sample 13, bootstrap 13 (1,000 resamples) |
| Model | Qwen/Qwen2.5-3B-Instruct, bf16, Hugging Face Transformers, greedy |
| Stage-1 detector | GLiNER, threshold 0.3 |
| Hardware | one Tesla T4 (16 GB), one prompt at a time; about 5.5 hours for the three LLM runs |
| Stored outputs | per-run predictions, raw model text and metadata; figures; a decision file with all headline numbers |
| Pre-registration | hypotheses, systems, metrics and decision rule stored before analysis |

Figures in this report were redrawn from the numbers saved by the experiment; no result was recomputed.

## 9. Files

| Path | Content |
|---|---|
| `workspace/decisions/1.4_output_format.json` | headline numbers and the format decision (`chosen_format: "A"`); read by notebook 1.1 |
| `workspace/runs/llm_qwen2.5-3b_fmtA_shots5_t14/` | Format A run on the 100-document sample (`predictions.csv`, `raw_outputs.jsonl`, `meta.json`; the meta lists the exact sample document ids) |
| `workspace/runs/llm_qwen2.5-3b_fmtB_shots5_t14oracle/`, `..._t14stage1/` | Format B runs with gold spans and with detector spans |
| `workspace/artifacts/shots_greedy_label_coverage.json` | the greedy-coverage few-shot order, reused by every LLM run in the repository |
| `workspace/figures/`, `outputs/` | figures (PNG and SVG) used above |
