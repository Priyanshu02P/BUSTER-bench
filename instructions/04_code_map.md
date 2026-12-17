# 04 · Code map: `utils/` (imported as `buster_lib.utils`)

68 tests (`pytest utils`, 2026-12-03 on Windows CPU: 66 passed, 1 skipped, 1 known failure `test_lora.py::test_host_oom_kill_counts_as_oom`). The original 13 were `test_drift.py` (3), `test_evaluator.py` (4), `test_llm.py` (6); 4.1/4.2 added 17. GPU, GLiNER, vLLM and bitsandbytes paths are **untestable without a GPU** and have no unit tests.

> **Snapshot gap (found 2026-12-02, 1.2 design session).** This file was written at HEAD `3fb4957`. The repo at HEAD `a5e7890` ("Revert 'fix: OOM peft patches'") also has `lora.py`, `lora_worker.py`, `tagged.py`, `serving.py`, `cost.py` and the tests `test_lora.py`, `test_tagged.py`, `test_serving.py`, `test_cost.py`, plus `notebooks/1_3/`. They are documented in the "Added since the first snapshot" section below. **Those tests were not run in this session** (no GPU, packages not installed), so the "13 passed" count is stale. `notebooks/1_2/` does not exist in the repo: the OOM logs come from a Kaggle notebook that is not committed.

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

## Added since the first snapshot (read from code, 2026-12-02; not executed)

| Module | Purpose | Key facts |
|---|---|---|
| `tagged.py` | **Format C** (hypothesis 1.2): the model copies the chunk and wraps each mention in role tags `<BUY> </BUY>`, `<SELL>`, `<ACQ>`, `<LEGAL>`, `<ADV>`, `<REV>`; no string propagation, so the 0.483 Format A ceiling does not apply | `build_prompt_c`, `render_tagged`, `parse_tagged` (aligns with difflib if the model changed words; chunk output under 80% word coverage counts as a parse failure), `chunk_gold_spans`, `spans_to_mentions`, `aggregate_chunks` (overlap resolution: keep the chunk where the mention is most central), `build_sft_examples(docs, neg_keep=1.0)` (one example per 500/100 chunk), `run_tagged_extraction` (resumable, same schema as `runs.run_llm_extraction`, writes tokens, coverage, unaligned spans), `MockTaggedBackend` |
| `lora.py` | Launcher for LoRA training: `LoraTrainConfig`, `train_lora`, `merge_adapter`, `merged_spec`, `estimate_training` | Defaults: Qwen2.5-3B-Instruct, `quant="none"` (fp16), r16, alpha 32, dropout 0.05, 2 epochs, lr 1e-4, effective batch 16, micro-batch 2, `max_len` 2560, 150 FOLD_4 validation chunks, checkpoint every 50 steps, `reserve_gib` 5. **Fallback chain**: DDP micro-batch 2, DDP 1, model-parallel 2, model-parallel 1; the next step is tried only after an OOM signal (exit 17, `oom.json`, exit -9/137, or an out-of-memory string in the last 6,000 characters of the log); any other failure raises `TrainingError` with the log tail. Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. `merged_spec` default `max_new_tokens=2048` |
| `lora_worker.py` | Training worker (standalone, run through torchrun or directly) | Custom loop: fp16 autocast + GradScaler, fp32 LoRA weights over a frozen fp16 or NF4 base, gradient checkpointing (`use_reentrant=False`), accumulation to a constant effective batch. **LoRA targets are hard-coded to all seven projections** (q,k,v,o,gate,up,down; 29.9 M parameters at r16 on Qwen2.5-3B). **Ranks load the model one after the other with a barrier (serial loading)**. Resume is strategy-independent (epoch permutation `Random(seed*1000+e)`; step s consumes examples `[s*B,(s+1)*B)`). A forward/backward **probe** on the longest `mb` examples runs before step 1. Exit codes: 0 ok, **17 CUDA OOM** (writes `oom.json`, error truncated to 500 characters), 3 persistent NaN. Other failures write `error_rank<k>.txt`. Outputs in the run folder: `config.json`, `train.jsonl`, `val.jsonl`, `train_log.jsonl`, `ckpt/state.pt`, `best/`, `last/`, `done.json`, `logs/<stamp>_<strategy>_mb<k>.log` |
| `serving.py` | Resilient inference chain for Kaggle: data-parallel replicas (serial load), then model-parallel; OOM at load or generate moves one step down and **retries the same requests**; every attempt recorded in `meta.json -> serving.attempts` | `prefetch_weights`, `full_error_text`, `classify_failure`, `VLLMDataParallelBackend`, `ResilientBackend` |
| `cost.py` | Cost model for 1.3 and 1.2: dollars per 1,000 documents, ratio, break-even volume | `Measurement`, `usd_per_1000`, `cost_table`, `encoder_fixed_cost(train_seconds, train_gpus, ...)`, `break_even_docs`, `break_even_table`, `verdict_13`, `measurement_from_meta`, `time_roberta_inference`. Prices are "suggested" assumptions; the ratio does not depend on them when both run on the same GPU type |

### Serial loading, where it is and is not

- **Training:** `lora_worker.py`, loop over ranks with `dist.barrier()` (confirmed by a real log: rank 0 44 s including the download, rank 1 10 s).
- **Inference:** `HFDataParallelBackend(serial_load=True)` by default (replica g+1 starts only after replica g reported ready). `serial_load=False` restores start-all-then-wait. Model-parallel is one process.
- **Merge:** single process on `cuda:0`; run with both GPUs free.
- `serving.prefetch_weights` (download once in the parent) exists but `lora_worker.py` does not call it.

### LoRA training memory model (derived, 3B, T4 about 14.5 GiB usable)

fp16 weights about 5.8 GiB; NF4 about 2.5 GiB (embeddings and norms are cast to fp32 by `prepare_model_for_kbit_training`); full-sequence logits for 1,835 tokens are 0.52 GiB fp16 and 1.04 GiB fp32, and the loss path peaks at about 3-4 GiB per sequence (6-8 GiB at micro-batch 2). Expected peaks: fp16 mb1 about 10.5-11.5 GiB, fp16 mb2 14-16 GiB (over), NF4 mb1 about 7-8 GiB. Full derivation: `08_spec_1.2_lora.md` section 2.2.

### First real GPU attempt of the LoRA path (2026-12-15) and what it did not test

`notebooks/1_2` ran the **old** worker (the notebook pins `buster_lib` to `cecf5f1`; the logs print `probe ok: 1 x 1835 tokens` and no `oom_*_rank*.json` exists). So the changes of the next section are **still CPU-tested only**. Measured on that old worker: Qwen2.5-1.5B fp16, all seven projections, r16 = 18.5 M trainable parameters; one process model-parallel (`world=1`), micro-batch 1: about 825 tokens/s, probe peak 11.2 / 6.1 GiB per GPU at 1,835 tokens; DDP (any micro-batch) and model-parallel micro-batch 2 OOM at 1,835 tokens; the longest training sequence (2,549 tokens) OOMs even at micro-batch 1 (1.44 GiB = fp32 logits of that sequence). See `notebooks/1_2/README.md`.

### LoRA changes made 2026-12-02 (CPU-tested only)

`LoraTrainConfig` gained `targets` (`"all"`/`"attn"`), `chunked_loss` (default True: LM head only on labelled positions, in 512-position checkpointed slices, equal to the HF loss in value and gradients, `test_lora_loss.py`) and `require_free_gib` (the launcher kills stale workers and refuses to start while a GPU has more than that in use). The worker probes train and eval on the longest examples of the FULL sets, in train mode, logs free GPU memory at stages, keeps the full OOM text (`oom_<strategy>_mb<k>_rank<r>.json`), and the launcher keeps earlier attempts' evidence under `logs/*_prev_*`. `done.json` records targets, commit and package versions.

### Known blind spots of the LoRA smoke test (code facts; the first three were fixed, see above)

- With `max_steps` set, the data are cut to `effective_batch * max_steps` examples **before** the probe, so the probe covers the longest of 96 examples, not of the training set.
- `evaluate()` uses batches of 2 whatever the micro-batch, and the probe does not run it.
- The launcher deletes `oom.json` at the start of each attempt and the worker's log line carries no PyTorch message, so the allocation size and the "other processes" figures are lost.
- A `done.json` in the output folder makes `train_lora` return without training; use one output folder per configuration.
- `LLM.max_new_tokens = 768` (project-wide) would truncate Format C output (about 0.55-1.0 k tokens per chunk); use `merged_spec`'s value and check `raw_output_stats(...)['share_at_cap']`.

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

`VLLMBackend` exists: `enable_prefix_caching=True`, `max_model_len=32768`, `dtype="half"`, greedy, `quantization="bitsandbytes"` when `spec.quant4`, tensor parallel = GPU count for `parallel="model"`. It has **never produced a reported result**. Gaps: no AWQ/GPTQ path in `ModelSpec` (roadmap wants official AWQ-int4); no batching/timing instrumentation for 1.3 cost numbers; `max_model_len=32768` is too large for 2 x T4 KV cache with a 32B model; no LoRA adapter loading in `VLLMBackend` (serve a merged model by path instead, `lora.merge_adapter` + `merged_spec`). Inline tagging now exists (`tagged.py`, Format C); a token-classification head for a LoRA arm does **not** exist. **vLLM still has no reported result: both vLLM arms failed in 1.3** (`notebooks/1_3/workspace/results/1.3_summary.json`: "data-parallel worker 0 failed", message empty in the summary; **the cause is in the serving log**: `AssertionError: daemonic processes are not allowed to have children`, see "Facts dug for 4.1 / 4.2" below).

## Kaggle workflow gotchas

- Notebook clones the repo as `buster_lib` and restores dependency outputs from the committed `notebooks/<id>/workspace`. **Push patched `utils/` and workspaces before cloning**; the clone cell does not refresh an existing `buster_lib/`.
- 5.1b's restore cell copies only the prereg file; to avoid re-running 67 minutes, copy `runs/llm_qwen2.5-3b_fmtA_shots{0,1,3,5}_nocap` into the new session's `workspace/runs/`, then set `SHOTS=(10,20)`.
- LoRA: out directory under `/kaggle/working` and save a notebook version per epoch; the session cap (12 h) deletes the folder, and resume needs `ckpt/state.pt`.
- Before any LoRA run: restart the kernel, check `nvidia-smi` shows under 1 GiB used on both GPUs, and print the commit of `/kaggle/working/buster_lib` (a stale clone is possible, see above).
- `HF_TOKEN` must be set for model/dataset downloads. `FREE_WEIGHTS_AFTER` purges cached weights.
- One model per session is safest; raw outputs are cached every few documents (`BLOCK_DOCS`), finished levels skipped.
- Dry-run default: `BUSTER_DRY_RUN` unset means ON. Set `BUSTER_DRY_RUN=0` for real runs.

## Facts dug for 4.1 / 4.2 (2026-12-03)

Read from `utils/evaluator.py` and `utils/stats.py` (full files; nothing else in `utils/`) and from data files. Spec: `09_spec_4.1_4.2_rank_stability_deal_metric.md`. These were missing from the tables above.

### Evaluator, as it behaves

| Fact | Detail |
|---|---|
| `default_normalise(text)` | `casefold`; every character that is not a word character, whitespace, `$`, `%`, `.` or `,` becomes a space; `.` and `,` not followed by a digit become spaces; whitespace collapsed and stripped. **No legal-suffix stripping, no alias merging.** "AT&T" becomes "at t" on both sides, so it is consistent but lossy |
| `per_doc_counts(preds, gold_docs, protocol="exact", typed=True, normalise=default_normalise)` | `preds` is a **mapping `doc_id -> sequence of Mention`**; a missing document is treated as no predictions. Returns int64 `(n_docs, n_labels, 3)` = (tp, fp, fn), document order = `gold_docs`. Typed: labels = `config.ROLES` (6 cells per document); untyped: one cell `ENTITY`. **`normalise` is a parameter**, so the paper's rule can be injected without editing the frozen file |
| Protocol semantics (`_cell_counts`) | `exact`: spans as a multiset per cell. `relaxed`: greedy one-to-one at IoU >= 0.5 per cell. `unique`: **sets** of normalised strings per cell, offsets and duplicates ignored; a string with two gold roles appears in both typed cells; untyped `unique` is one set per document |
| `Score` | dataclass (`protocol, typed, counts, labels`) with `micro`, `micro_f1`, `per_label`, `role_macro` (typed only, roles with support), `doc_macro`, `summary()` |
| `score_all(preds, gold_docs)` | one DataFrame of all six protocol x typed combinations |
| Consequence `[D]` | Under `unique`, Format A's string propagation is free (copies of a string collapse to one element). The 0.483 Format A ceiling is an `exact`-protocol artefact; its `unique` analogue is unmeasured (spec 09 G1) |

### Stats, as it behaves

| Fact | Detail |
|---|---|
| `bootstrap_indices(n_docs, B=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)` | `(B, n_docs)` ints from `default_rng(seed).integers`; `B` is a parameter. The first 1,000 rows of a larger matrix should equal the 1,000-row matrix `[D]`, assert it |
| `replicate_metric(counts_per_seed, idx, stat="micro_f1", block=100)` | `stat` is a name in `STATS` (`micro_f1`, `role_macro`) **or any callable** mapping `sums (B, labels, 3)` to `(B,)`. A list of arrays is averaged over seeds inside each replicate. Works on any `(docs, labels, 3)` array, so a deal-level counts array reuses it unchanged |
| `ci`, `paired_diff(a, b, idx, stat, alpha)` | `paired_diff` returns `PairedDiff(point, mean, lo, hi, p_a_better)` with `.excludes_zero` and `.fmt()`. **No check that `a` and `b` cover the same documents** |
| `noninferiority(diff, margin)` | exists (returns `"non-inferior"`, `"inferior"` or `"undecided"`); not listed in the module table above. Margin in metric units (0.03 = 3 points) |
| `label_f1_stat(label_idx)` | per-role F1 statistic factory |

### Run folders, as they are

| Fact | Detail |
|---|---|
| Distinct runs | 15 LLM run names (the docs' 14 predates 1.3's `..._nocap_hf_batched`) and 26 distinct RoBERTa runs plus precision arms; run ids repeat across workspaces with identical contents (copies). The `1_3` copies carry CRLF line endings only |
| Coverage | RoBERTa runs: `doc_ids_covered` = 754 and contains the 100 sample ids. LLM runs: 100 ids in `doc_ids_covered`, but `predictions.csv` lists only 96-98 documents (no rows for documents with no predictions) |
| Empty prediction files | `roberta_n25_s{13,21,42}` **and `roberta_n50_s21`** (64 bytes; header only). Real results (nothing learned) |
| Label vocabulary | `label` holds the six `ROLES` strings in every run checked (`source_stage`: `encoder`, `llm_A`, `llm_B`) |
| Sample ids | identical set in `1_1`, `1_1a`, `1_3`, `5_1b`; the `1_3` file has CRLF, so parse with `.split()` or `.strip()` |

### Serving evidence

| Fact | Detail |
|---|---|
| Serial loading, inference | The traceback in the committed 1.3 serving log shows `llm.py` line 342, `self.replica_info.append(self._recv(g)[1])  # replica g is fully loaded before g+1 starts`: the data-parallel constructor on Kaggle waited for each replica in turn |
| Placement seen in `meta.json -> serving` | 3B fp16: `data_parallel:2x`, peak 5.75 GiB per GPU, batch 1. 7B NF4: `model_parallel:balanced`, peaks 5.07 / 5.56 GiB. 14B NF4: `model_parallel:balanced`, peaks 8.31 / 9.21 GiB. `oom_backoffs` = 0 in every run inspected, so the OOM-triggered fallback has no evidence of ever firing |
| vLLM | `VLLMDataParallelBackend` -> `llm._dp_worker` -> `vllm_replica` -> `LLM(...)` -> engine start -> `multiprocessing.Process.start()` raises `AssertionError: daemonic processes are not allowed to have children`. Both arms, identical log. Applies to any vLLM launch from inside a data-parallel worker |

### Still unverified (read only if needed)

Signatures of `runs.load_run`, `runs.evaluate_run`, `data.sample_docs`, `runs.run_covers`; whether `sample_docs` strips CR; how `serving.ResilientBackend` classifies a worker failure whose message is empty. The re-scoring recipe below uses `ev.per_doc_counts` and `S.paired_diff` whose argument names are now **verified**; `R.load_run(...)[0]` is not.

## Where new code should go

Do not edit `evaluator.py`. New metrics (4.2 deal-level tuple metric) -> new module, e.g. `utils/deal_metric.py` with tests; new backends/spec fields -> `llm.py`/`config.py` (backward compatible, as 1.1a did: a `ModelSpec` without `precision` keeps the 1.1 path); new experiments -> `notebooks/<id>/` with prereg committed first.
4.1 / 4.2 (written 2026-12-03, run on real data the same day at commit `eeed479`): see "Added for 4.1 / 4.2" below. `utils/stats.py` and `utils/evaluator.py` were not changed.

## Added for 4.1 / 4.2 (2026-12-03)

| Module | Purpose | Key facts |
|---|---|---|
| `deal_metric.py` (v1.0.0) | Deal object per document and the D1/D2/D3 metrics | `SLOTS` = BUYING, ACQUIRED, SELLING; `deal_key` (default_normalise + leading "the" + trailing `LEGAL_SUFFIXES`; never empties a key); `STOPLIST` of generic references; `cluster_keys(alias=True)` token-prefix union-find; `match_clusters` one-to-one (shared key, then prefix); `deal_counts_slots` -> `(docs, 3, 3)` (use `stats.micro_f1_stat`); `deal_counts_strict(slots)` -> `(docs, 1, 3)` = (match, mismatch, 0) with `strict_acc_stat`; `docs_with_all_slots`; `alias_report` (gate G1); `deal_table` (rating sheet); `selftest` |
| `rank_stability.py` (v1.0.0) | Panels, scoring, contrasts, BH-FDR, tiers, tau, verdicts | `load_panels` (JSON; `"S:*"` imports another panel's systems); `preflight` raises one error listing every missing file; `copy_runs` (predictions + meta only, never overwrites); `score_system` -> `ScoredSystem` with the document-id tuple; `load_run_checked` (coverage vs `doc_ids_covered`); `make_metrics(alias)` registry of 10 metrics (`exact/relaxed/unique` x typed/untyped, `unique_typed_strictnorm`, `D1`, `D2`, `D3`); `ReplicateCache`; `contrast_table` asserts aligned documents; `bootstrap_p` (floored at 1/B); `bh_fdr`; `add_tiers`; `reversal_verdict`; vectorised `kendall_tau_b` (equals scipy's tau-b); `disagreement_cases` (G5); `context_table`; `regression_check` / `reference_value` (G0); `index_prefix_ok` |
| `test_deal_metric.py`, `test_rank_stability.py` | 17 tests (G2), synthetic data and a fake repo in `tmp_path` | null check (system vs itself gives contrast 0, p = 1), misalignment refused, BH and tau checked by hand / against scipy |

Notebooks (executed, CPU, Accelerator = None; 99 s and 67 s):
- `notebooks/4_1/4-1-rank-stability-across-scoring-protocol.ipynb` -> `notebooks/4_1/workspace/results/4.1_*` (`4.1_summary.json`, `4.1_panelS_systems.csv`, contrast tables per panel and family, `4.1_kendall.csv`, `4.1b_pair_types.csv`, negative controls), `figures/4.1_rank_bump.svg`, `4.1_top_contrasts.svg`.
- `notebooks/4_2/4.2_deal_metric.ipynb` -> `notebooks/4_2/workspace/results/4.2_*` (`4.2_summary.json`, `4.2_panelS_systems.csv`, `4.2_panelS_familyD_contrasts.csv`, `4.2_kendall.csv`, `4.2_g5_disagreements.csv`), `figures/4.2_d1_vs_exact.svg`, manual files `artifacts/4.2_g1_merge_spotcheck.csv` and `4.2c_rating_sheet.html` / `4.2c_key.csv` / `4.2c_answers.csv`.
- Inputs: run folders in `notebooks/{1_1,1_3,1_4,1_1a,5_1a,5_1b}/workspace/runs` (copied into each notebook's `workspace/runs`), panels and prereg in each folder's `workspace/prereg/` (two identical copies).
- Paths: 4.1 reads `notebooks/4_1/workspace/prereg/`, 4.2 reads `notebooks/4_2/workspace/prereg/` and restores filled manual files from `notebooks/4_2/workspace/artifacts/` (fixed 2026-12-03; the committed cell outputs predate the fix and still print `notebooks/4_1_4_2/`).

## Facts dug for 2.1 / 3.1 / 3.3 (2026-12-15; read from the executed 2.1 notebook, its workspace and the unexecuted 3.1 / 3.3 notebooks, not from `utils/` source)

- **Environment of the 2.1 run (Kaggle):** 2 x Tesla T4, 14.6 GiB each, sm_75, 16-bit dtype float16 (no bf16); torch 2.11.0+cu130, transformers 5.20.2, accelerate 1.16.0, Python 3.13 (from log paths). `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set before torch touches CUDA, so restart the kernel before running from the top.
- **Placement.** `PLACEMENT` is `"auto"` (data-parallel, then model-parallel on OOM) or `"model"`. 2.1 changed it to `"model"` after the data-parallel attempt crashed (`worker 0 failed`) at about 6k-token prompts and the G0 probe recommended `model`; its dev and test LLM runs all carry the tag `mp`. The fallback ladder (data -> model -> single requests -> CPU offload -> marked failed; first downgrade sticky) lives in `utils/serving.py` (`ResilientBackend`, `full_error_text`); the notebook self-tests it with fake OOM errors. Replicas are loaded one after the other (serial loading, see the section above). Full tracebacks go to `workspace/artifacts/serving_logs/`; only the detector logs of 2.1 were committed.
- **Detector process.** GLiNER (`urchade/gliner_large-v2.1`, labels `company`, `annual revenue amount`, minimum threshold 0.2) runs in its own process on GPU 0 (`artifacts/detector_worker.py`, config `detector_cfg.json`), never co-resident with an LLM replica. It writes raw windows with scores (`detector_raw_w<window>_o<overlap>_t<min thr>.json`), so the whole threshold grid costs one pass per window size; the frozen detector output is `detector_out.json`. Speed on a T4: about 600 to 850 windows per minute.
- **Helpers defined inside the notebooks, not in `utils/`:** `NoneAwareBank` (shots whose candidate list comes from the detector, labelled from gold by exact span, else `NONE`), `probe_long_prompts` (one request padded to 6k/10k/15k/20k tokens, writes `artifacts/g0_probe.json`), `require_free_gpus` (aborts if more than 1 GiB is in use), a 120-second heartbeat thread printing `nvidia-smi` and the newest run file. 2.1, 3.1 and 3.3 each hold a copy.
- **Run ids of 2.1:** `llm_qwen2.5-3b_fmtB_shots5_<arm>-t<thr>w<window>[-noneshots]-mp`, dev runs prefixed `dev-`; `dev-s4-gold-mp` is the gold-span run on dev. Existing runs reused: `llm_qwen2.5-3b_fmtA_shots5_nocap` (S0) and `llm_qwen2.5-3b_fmtB_shots5_t14oracle` (S4).
- **`results/2.1_summary.json` keys:** `verdicts` (H2.1a/b/c as `[label, text]`), `frozen` (detector, arm, dev F1 per arm, `eps_dev`), `failed`, `runs` (arm -> run id), `placement`, `evaluator`, `dry_run`. `decisions/2.1_frozen.json` is the freeze; a real run stops after writing it until it is committed.
- **Resume behaviour:** LLM runs resume by chunk key and are skipped when finished; `BLOCK_DOCS = 1` writes results to disk after every document.
- **Prompt lengths and cost (measured in 2.1, model-parallel):** about 6k tokens per 5-shot Format B prompt; 19 s per document (S3) to 73 s (S5). 3.1 at 3 shots: `full` condition about 9 to 10k tokens (derived from the notebook's own comment), so the G0 probe matters there.
- **Dependencies of the next notebooks:** 3.1 restores `notebooks/2_1/workspace` (frozen detector, dev ids, detector caches); 3.3 restores 3.1's `3.1_summary.json` and the `isolated` oracle run, and requires the same placement.

### Recommended code changes (listed, not made)

1. **C1 (vLLM daemonic workers)** and **C2 (AWQ, `max_model_len`)** from `10_todo.md` remain the blockers for the 1.3 vLLM arms and the 1.1 redo.
2. Move `NoneAwareBank`, `probe_long_prompts`, `require_free_gpus` and the heartbeat into `utils/` (one copy; a test with the mock backend).
3. Keep the whole worker traceback in the data-parallel failure path (`str(e).splitlines()[0]` is why neither 5.1b's 10-shot failure nor 2.1's crash has a recorded cause).
4. Default `PLACEMENT` to `"model"` when the estimated prompt exceeds about 5k tokens, instead of crashing a data-parallel attempt first.
5. Use one chunking for detector and LLM (config value shared by `candidates.py` and `data.chunk_doc`).

## Facts dug for 1.2 / 3.1 / 3.3 (2026-12-17; read from the executed notebooks, their workspaces and logs, not from `utils/` source except where named)

- **Which code ran where.** 1.2 `git checkout --detach cecf5f1`; 3.1 cloned `1135015`; 3.3 cloned `f3c86de` (printed in each notebook's setup cell). The zip has no `.git`, so none of the three can be placed relative to `a274ca0`. Every notebook prints `commit of buster_lib` and warns that a stale clone is possible: **read that line before trusting a run**.
- **Environment (all three, Kaggle):** 2 x Tesla T4 (14.6 GiB), torch 2.11.0+cu130, transformers 5.20.2, accelerate 1.16.0, Python 3.13, `torchao 0.10.0` older than PEFT wants (PEFT's torchao support is disabled; harmless for fp16 LoRA). **transformers 5.x gotcha:** `tokenizer.apply_chat_template(messages, tokenize=True)` returns a `BatchEncoding`, not a list of ids; `len()` is 2 (this broke 1.2's length statistics).
- **Run-id conventions added:** 3.1 `llm_qwen2.5-3b_fmtB_shots3_ctx-<isolated|lead|retrieved|random|full>-oracle-nf4-mp` and `..._ctx-<isolated|retrieved>-real-t30w200-nf4-mp`; 3.3 `..._ctx-isolated-oracle` (fp16, data-parallel), `..._tuple-gold-oracle`, `..._t0-t30w200`, `..._tuple-pred-t30w200`. Suffix `nf4` = bitsandbytes NF4 weights with fp16 compute; `mp` = model-parallel. `meta.json -> serving` carries `precision`, `quantization`, `placement` (`data_parallel:2x` or `model_parallel:balanced`), `peak_alloc_gib_per_visible_gpu`, `ladder_events`, `n_requests_failed`; `meta.json` also has `condition`, `ctx_words` (3.1), `hint` and `detector` (3.3).
- **Serving ladder behaviour observed.** 3.1: fixed `model` strategy, 0 ladder events, 0 failed requests in all arms; the G0 probe failed at 10,000-token prompts (OOM on every strategy, peak 14.28 GiB) and logged tracebacks under `artifacts/serving_logs/`. 3.3: `auto`, data-parallel loaded in 32 s, 0 ladder events (average prompt about 4.5k tokens, derived from tokens per document and chunk counts; the maximum was not recorded; 2.1's crash was at about 6k). Both notebooks self-test the ladder with fake OOM errors (the printed "(fake)" lines are not failures).
- **`3.1_summary.json` keys:** `verdicts` (`H3.1a`, `H3.1b`, `H3.1c`, `H3.1a (realistic arm)` as `[label, text]`), `ctx_winner` (misleading), `runs`, `runs_realistic`, `placement`, `failed`, `evaluator`, `dry_run`. `3.1_g1_facts.json`: token percentiles per condition, `share_chunks_later` 0.612, `share_gold_after_first_chunk` 0.124, `lead_coverage_buying_acquired` 0.813. **`3.3_summary.json` keys:** `verdicts`, `kill`, `bound`, `runs`, `frozen_2_1`, `placement`, `failed`, `pass1_parse_failures`, `evaluator`. Both store CIs only as rounded text.
- **Chunk counts.** The 100-document report set has 133 chunks for oracle arms and 242 chunks for realistic arms (the realistic prompts hold about 23 candidates per document).
- **Helpers still inside notebooks:** context builders and the deal-trigger regex score (3.1), the tuple metric (`tuple_array`, `tuples_from_preds`, `tuple_f1`, own normaliser), the pass-1 prompt and `pass1_*.jsonl` resume logic (3.3), plus the 2.1 helpers listed above. 3.3's tuple metric is **not** `utils/deal_metric.py`.
- **Pass-1 artifact:** `notebooks/3_3/workspace/artifacts/pass1_qwen2.5-3b-k3-lead150-r3.jsonl` (one JSON line per document; the tuples used as hints).
- **1.2 workspace:** `artifacts/lora_smoke_<recipe>/` (`done.json`, `config.json`, `train_log.jsonl`, `val.jsonl`, `best/` adapter, `logs/<timestamp>_<strategy>_mb<k>.log`) and `artifacts/lora_<recipe>_s13/` (`config.json`, `oom.json` truncated at about 500 characters, `val.jsonl`, `logs/`). Recipe tag: `qwen2.5-1.5b_lora_fp16_alllinear_r16_mb2_len2560_qwen15b`. `done.json` of the smoke run records no commit and no package versions (the old worker did not write them).

### Recommended code changes (listed, not made; added 2026-12-17)

1. **1.2 notebook:** unpin, print the commit, extend the version gate, fix the token statistics (`BatchEncoding`) and the time estimate. (`10_todo.md` A0.)
2. Move the 3.3 tuple metric, the 3.1 context builders and retrieval score into `utils/` with mock-backend tests; reconcile the tuple metric with `deal_metric.py`.
3. Summary files: store `point`, `lo`, `hi` as floats next to the display strings (`3.1_summary.json`, `3.3_summary.json`).
4. Print a three-way label (ahead / within tolerance / behind) in 3.3's retro check; rename or drop `ctx_winner`.
5. Make the serving configuration (precision, placement) a required column of every results CSV (`3.1_*_conditions.csv` and `3.3_arms.csv` do not carry it, which made the 6.5-point gap easy to miss).
