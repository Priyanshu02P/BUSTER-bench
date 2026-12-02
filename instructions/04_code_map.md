# 04 · Code map: `utils/` (imported as `buster_lib.utils`)

13 tests, all pass (`pytest utils`): `test_drift.py` (3), `test_evaluator.py` (4), `test_llm.py` (6). GPU, GLiNER, vLLM and bitsandbytes paths are **untestable without a GPU** and have no unit tests.

## Important: the dataset is NOT in the zip

Gold documents come from Hugging Face `expertai/BUSTER` (`data.load_buster_hf`). In this chat sandbox `huggingface.co` is not on the network allow-list, so **F1 cannot be recomputed here**; only things that need no gold work (reading `predictions.csv`, mention-level agreement between runs, error-free summaries from `meta.json`/`results/*.csv`). If the user needs live re-scoring, ask them to upload the dataset (as JSONL for `load_buster_jsonl`) or to enable the domain. Headline numbers are already stored in `workspace/results/*.csv|json`, so most questions do not need re-scoring.

## Modules

| Module | Purpose | Key objects |
|---|---|---|
| `config.py` | all constants and provenance tags `(paper)` / `(suggested)`; seeds; folds; roles; `EncoderConfig`, `LLMConfig`, `ModelSpec`, `MODEL_SWEEP`, `shots_curve_spec()`, `Workspace`, `make_workspace` | `SAMPLE_SEED=13`, `BOOTSTRAP_SEED=13`, `N_BOOTSTRAP=1000`, `TRAIN_SEEDS=(13,21,42)`, `SWEEP_MAX_INPUT_TOKENS=3072`, `SWEEP_MAX_NEW_TOKENS=256` |
| `data.py` | `Mention(start,end,text,label,confidence,source_stage)` (char offsets, end exclusive), `Doc(doc_id,tokens,token_spans,text,mentions)`, `Chunk`; loaders; `get_splits` -> (train, val, test) sorted by id; `sample_docs` (seed 13 or an id file); `nested_subset`; `chunk_doc(size=500, overlap=100)` | token tags are BIO; text = tokens joined by single spaces |
| `evaluator.py` | **frozen v1.0.0.** `score(preds, gold_docs, protocol, typed)`, `per_doc_counts` (docs x labels x (tp,fp,fn); all the bootstrap needs), `score_all`, `error_breakdown`, `role_confusion`, `selftest` | protocols `exact|relaxed|unique` |
| `stats.py` | `bootstrap_indices`, `ci`, `paired_diff(a, b, idx, stat)` -> `PairedDiff(point, lo, hi, p_a_better)`, `seed_summary` | stats `micro_f1`, `role_macro`; counts arrays from `per_doc_counts` |
| `prompts.py` | Format A/B instructions, `build_prefix`, `build_prompt_a/b`, `to_messages`, JSON parsers `parse_format_a/b` (return `(items|None, n_invalid)`), label aliases | `None` = parse failure = chunk counts as misses |
| `propagation.py` | `collapse_labels` (majority per string, ties -> first), `propagate` (longest string first, word-boundary), `oracle_propagation`, `conflict_table`, `ambiguity_summary` | defines the 0.483 ceiling |
| `shots.py` | `greedy_label_coverage`, `ShotBank` (cached order; `shots(k)` = first k, so shot sets are nested) | order file: `shots_greedy_label_coverage.json` |
| `candidates.py` | `oracle_candidates` (gold; diagnostics only), `gliner_candidates(threshold=0.3, size=200, overlap=40, model=urchade/gliner_large-v2.1, labels=("company","annual revenue amount"))`, `simulated_stage1`, `candidate_recall`, `cached_candidates` | stage 1 for Format B / hypothesis 2.1 |
| `llm.py` | backends: `HFBackend` (single/model-parallel), `HFDataParallelBackend` (one replica per GPU, spawn processes), `VLLMBackend`, `MockBackend`; `make_backend(spec, dry_run, engine="hf"|"vllm")`; `fit_messages` (prompt cap that drops whole examples from the END); `bnb_config`, `is_oom` | see "vLLM status" below |
| `runs.py` | `run_llm_extraction` (resumable via `raw_outputs.jsonl`, keys doc::chunk), `save_run`, `load_run`, `evaluate_run`, `run_covers`, `llm_run_id`, `roberta_run_id`, `write_prereg`, `raw_output_stats` | standard schema below |
| `encoder.py` | `train_predict_transformer` (RoBERTa, data-parallel capable), `predict_with_precision`, `tags_to_mentions`, `BIO_LABELS`; light fallbacks `train_predict_fast` | small-data rule: extend to 10 epochs if best epoch is last and n <= 100 |
| `drift.py` | mention agreement / drift between runs, ratio bootstrap, token-level KL, chunk agreement | added for 1.1a |
| `viz.py` | figure helpers, colours, dry-run watermark | |
| `synthetic.py` | synthetic corpus for dry runs | |

## Run folder schema

`notebooks/<id>/workspace/runs/<run_id>/`
- `predictions.csv`: `run_id, document_id, start, end, text, label, confidence, source_stage`
- `meta.json` (LLM): `format, n_shots, n_chunks_called, parse_failures, parse_failure_rate, invalid_items, tokens_in, tokens_out, wall_clock_s, shots_kept_hist, serving{backend, placement, ...}, hypothesis, model_key, params_b, quantised_4bit, precision, parallel_strategy, nominal_shots, max_new_tokens, max_input_tokens, n_gpus, gpu, doc_ids_covered, n_predictions, config, evaluator_version`
- `raw_outputs.jsonl` (LLM only): `{key, text, n_in, n_out, shots_kept}` per chunk
- RoBERTa `meta.json` also holds config, loss history, extension flag.
Empty predictions (e.g. `roberta_n25_*`, 64-byte file) are real results (nothing learned), not corruption.

## Re-scoring recipe (needs the dataset)

```python
from buster_lib.utils import config as C, data as D, runs as R, stats as S, evaluator as ev
from pathlib import Path
ws = C.Workspace(Path("notebooks/5_1b/workspace"))
folds = D.load_data("hf")                       # or D.load_buster_jsonl(dir)
train, val, test = D.get_splits(folds)
sample = D.sample_docs(test, id_file=ws.artifacts / "sample_ids.txt")
sc = R.evaluate_run(ws, "llm_qwen2.5-3b_fmtA_shots5_nocap", sample)      # typed exact by default
print(sc.summary())
idx = S.bootstrap_indices(len(sample))                                      # shared index matrix
a = ev.per_doc_counts(R.load_run(ws, "llm_qwen2.5-3b_fmtA_shots5_nocap")[0], sample)
b = ev.per_doc_counts(R.load_run(ws, "roberta_n2270_s13")[0], sample)
print(S.paired_diff(a, b, idx).fmt())
```
(Verify argument names against the source before relying on this; it was written from the signatures, not executed against real data.)

## vLLM status and gaps (matters for roadmap Phase 0 / 1.3)

`VLLMBackend` exists: `enable_prefix_caching=True`, `max_model_len=32768`, `dtype="half"`, greedy, `quantization="bitsandbytes"` when `spec.quant4`, tensor parallel = GPU count for `parallel="model"`. It has **never produced a reported result**. Gaps: no AWQ/GPTQ path in `ModelSpec` (roadmap wants official AWQ-int4); no batching/timing instrumentation for 1.3 cost numbers; `max_model_len=32768` is too large for 2 x T4 KV cache with a 32B model; no LoRA adapter support; LLM-side only `Format A/B` prompts, no inline-tagging or token-classification head for the LoRA arms.

## Kaggle workflow gotchas

- Notebook clones the repo as `buster_lib` and restores dependency outputs from the committed `notebooks/<id>/workspace`. **Push patched `utils/` and workspaces before cloning**; the clone cell does not refresh an existing `buster_lib/`.
- 5.1b's restore cell copies only the prereg file; to avoid re-running 67 minutes, copy `runs/llm_qwen2.5-3b_fmtA_shots{0,1,3,5}_nocap` into the new session's `workspace/runs/`, then set `SHOTS=(10,20)`.
- `HF_TOKEN` must be set for model/dataset downloads. `FREE_WEIGHTS_AFTER` purges cached weights.
- One model per session is safest; raw outputs are cached every few documents (`BLOCK_DOCS`), finished levels skipped.
- Dry-run default: `BUSTER_DRY_RUN` unset means ON. Set `BUSTER_DRY_RUN=0` for real runs.

## Where new code should go

Do not edit `evaluator.py`. New metrics (4.2 deal-level tuple metric) -> new module, e.g. `utils/deal_metric.py` with tests; new backends/spec fields -> `llm.py`/`config.py` (backward compatible, as 1.1a did: a `ModelSpec` without `precision` keeps the 1.1 path); new experiments -> `notebooks/<id>/` with prereg committed first.
