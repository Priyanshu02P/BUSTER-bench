# 08 · Spec: hypothesis 1.2, LoRA-tuned LLM vs RoBERTa

**Status update 2026-12-17:** the first GPU attempt ran on 2026-12-15 (`notebooks/1_2`), with **Qwen2.5-1.5B** instead of this spec's 3B, **on a pinned old snapshot** (`cecf5f1`); gate G1 (Format C round trip) passed at 1.000, gate G0 passed only on the 96-chunk smoke set (longest 1,835 tokens) and the full run OOMed in all four attempts at 2,549 tokens (1.44 GiB = fp32 logits of that sequence). No H1.2 result. Section 2.2's memory arithmetic was for 3B and is not a prediction for the 1.5B run; the observed probe peak at 1,835 tokens was 11.2 GiB on GPU 0 (old loss path). Details and next steps: `notebooks/1_2/README.md`, `10_todo.md` B1.

**Original status:** DRAFT design, not yet pre-registered. Becomes `notebooks/1_2/workspace/prereg/1.2.md` once gate G0 passes and the open decisions in section 11 are closed. Written against repo HEAD `a5e7890` ("Revert 'fix: OOM peft patches'"); the other `instructions/` files describe the older snapshot `3fb4957`.
**Tags:** `[M]` measured (a file or log says so) · `[D]` derived (my arithmetic, not run) · `[P]` proposed.

## 0. Answer first

1. **I could not run the OOM check.** There is no GPU here and I cannot reach your Kaggle session. What I can say from your logs: seven attempts failed, and **the arithmetic says three of the seven should not have** (NF4 at micro-batch 1 needs about 7-8 GiB `[D]` on a 14.5 GiB T4). So the likeliest causes are an occupied GPU or code that differs from this repo, not "3B is too big". Gate G0 (section 2) is the cheapest experiment that tells the causes apart. Run it before anything else.
2. **The logs did not come from this repo's code `[D]`.** 7.4 M trainable parameters is exactly Qwen2.5-3B with r=16 on the four attention projections only (derivation in 2.2). HEAD hard-codes all seven projections (29.9 M). `max_len 2048` is also not the default (2560).
3. **Design:** two arms trained on the same 2,270 documents, compared on the same 100 FOLD_5 documents as every other system: **L-C** (generative, inline tags, "Format C", code exists) and **L-T** (decoder with a token-classification head, code does not exist). L-C is the primary arm. Verdicts are three-valued with a 3-point tolerance (section 7).

## 1. Hypothesis (from the hypotheses doc, operationalised)

> *1.2: A LoRA-tuned LLM trained on the same 2,270 documents matches or beats RoBERTa on ACQUIRED and SELLING, since decoders can reason over deal structure, but at a much higher cost.* Test: LoRA vs RoBERTa vs few-shot; quality-cost Pareto frontier.

| Id | Claim | Evidence it needs |
|---|---|---|
| **H1.2a** (primary) | Overall typed exact micro-F1 of a LoRA arm is non-inferior to RoBERTa-base (n=2,270): paired difference not worse than 3 points | 100-doc FOLD_5 sample, paired bootstrap, **each of RoBERTa's 3 seeds** |
| **H1.2b** | On ACQUIRED and SELLING specifically, the LoRA arm matches or beats RoBERTa | Per-role F1. **Undecidable on 100 docs** (SELLING has 47 mentions, ACQUIRED 203 `[M]`, `01_project_overview.md`). Decided only by a full-fold (754 docs) re-score of the finalists |
| **H1.2c** | The LoRA arm costs at least 10x RoBERTa per 1,000 documents at inference (the paper's own 10x rule, as in H2/1.3) | `cost.py` on measured `meta.json`; training cost reported separately as a fixed cost with break-even volume |

**Why Format C and not the repo's Format A.** 1.4 showed that Format A (`[{"text","label"}]` plus string propagation) caps even a perfect LLM at **0.483** typed F1 on the full fold `[M]`. A LoRA model trained to emit Format A would inherit that cap and the comparison would be rigged. Format C (copy the chunk, wrap mentions in tags) has no propagation step. Caveat: 1.4 found a mention-level format did **not** help a few-shot LLM (-3.5 pts, `[M]`); here the format is learned, which is a different question. Do not extrapolate either result to the other.

## 2. Gate G0: the OOM check (first)

### 2.1 What the logs show `[M]`

| Attempt (from your paste) | Config | Outcome | Time to failure |
|---|---|---|---|
| `lora_smoke_qwen2.5-3b`, 11:06-11:07 | fp16 base: DDP mb2, DDP mb1, model-parallel mb2, model-parallel mb1 | all four OOM | 64 s, 26 s, 18 s, 19 s |
| `..._qlora_nf4_attn_r16_mb1_len2048`, 11:20-11:21 | NF4, attention-only, DDP mb1, then model-parallel mb1 | both OOM | 76 s, 21 s |
| 11:39 (not named) | unknown | **exit code 1 on both ranks, no OOM text pasted** | unknown |
| last paste | model-parallel mb1, 1 process | OOM right after "trainable parameters" | about 10 s after load |

Facts read off the NF4 log: rank 0 loaded in 44 s (it downloaded the weights), rank 1 in 10 s, so **serial loading works as designed**. Training set 96 of 96 examples (smoke), mean length 1,261 and max 1,835 tokens, nothing dropped. The OOM line comes after "trainable parameters: 7.4 M" and before any "probe ok" line, so it happens in the first forward/backward (or in DDP set-up). The log does not say which.

The 11:39 failure is **not shown to be an OOM**. The launcher only calls something OOM if exit code 17, `oom.json`, a SIGKILL, or an out-of-memory string is present; otherwise it raises `TrainingError("training failed ... not an out-of-memory signal. Log tail: ...")`. That log tail, or `error_rank0.txt` in the output folder, is what is needed.

### 2.2 What the arithmetic says `[D]`

Qwen2.5-3B: hidden 2048, 36 layers, MLP 11008, 2 KV heads (K/V width 256), vocabulary 151,936, tied embedding. T4 usable about 14.5 GiB.

| Item | Size |
|---|---|
| fp16 weights | about 5.8 GiB (`lora.py` docstring: 6.2 GB) |
| NF4 weights, with `prepare_model_for_kbit_training` casting embeddings and norms to fp32 | about 2.5 GiB |
| LoRA r=16, attention-only | 36 x (65,536 + 36,864 + 36,864 + 65,536) = **7.37 M** parameters. Matches the logged 7.4 M, so the logged runs were attention-only |
| LoRA r=16, all seven projections (HEAD) | 36 x 831,488 = 29.9 M parameters |
| Logits for one sequence of 1,835 tokens | 278.8 M values: 0.52 GiB in fp16, **1.04 GiB in fp32** |
| Loss path peak (fp16 logits, fp32 copy, softmax, gradients) | about 3-4 GiB at micro-batch 1, **6-8 GiB at micro-batch 2** |
| Activations with gradient checkpointing, adapters, Adam state, CUDA context | about 1.5-2 GiB |
| **Peak, fp16 base, mb1** | about 10.5-11.5 GiB: should fit, about 3 GiB spare |
| **Peak, fp16 base, mb2** | about 14-16 GiB: at or over the limit. **This explains the first attempt only** |
| **Peak, NF4, mb1** | about 7-8 GiB: should fit with about 6 GiB spare |

So an NF4 mb1 OOM, and an fp16 mb1 OOM, on a clean card are **unexplained by model size**.

### 2.3 Ranked causes and what tells them apart

| # | Cause | How to tell |
|---|---|---|
| R1 | **The GPU was not empty** (notebook kernel still holds a model or CUDA allocations from an earlier cell; children of a killed attempt still alive; attempts are launched 18-20 s apart with no check) | `nvidia-smi` before launch. PyTorch's OOM message lists "process N has X GiB in use" and "of the allocated memory Y is allocated by PyTorch". A large gap between X and Y means another holder |
| R2 | **Kaggle ran different code from this repo** (the clone cell never refreshes an existing `buster_lib/`, `04_code_map.md`; the logs match an attention-only, len-2048 variant; HEAD is a revert) | `git -C /kaggle/working/buster_lib rev-parse --short HEAD`, and `grep -n target_modules /kaggle/working/buster_lib/utils/lora_worker.py` |
| R3 | **The real peak is larger than my estimate** (new transformers 5.x / peft stack; upcasting and copies in the loss; attention implementation) | The OOM message's "Tried to allocate" size. About 1.0 GiB or 2.1 GiB means logits/loss; a few hundred MiB means attention or MLP temporaries |
| R5 | **The probe ran in eval mode** (found later, from code and a CPU test). `from_pretrained` returns an eval-mode model and Hugging Face skips gradient checkpointing outside train mode (verified on transformers 5.25: 0 checkpoint calls in eval, 2 in train for a 2-layer model). The old probe ran before `model.train()`, so it stored every layer's activations (about 7 GiB extra at 1.8k tokens `[D]`) that real training never stores. This alone can explain NF4 mb1 and fp16 mb1 OOMs at the very first forward/backward | Fixed in the code (`model.train()` before the probe). The next smoke test shows whether it was the cause |
| R4 | Genuinely too big | Only mb2 on fp16 is plausible `[D]` |

The worker saves the OOM text only in `oom.json` (truncated to 500 characters) and the launcher deletes `oom.json` at the start of every attempt, so **the message that would settle R1 vs R3 is gone from your logs**. See C1.

### 2.4 Procedure (each rung is a 6-step smoke test; stop at the first failure and send the output)

0. **Hygiene.** Restart the kernel (do not just re-run cells). Run `nvidia-smi --query-gpu=memory.used --format=csv`: both must be under 1 GiB. Print and note `git rev-parse --short HEAD` of the code that will run, and `pip list` for torch, transformers, peft, bitsandbytes, accelerate.
1. **L1: one GPU, NF4, micro-batch 1, no DDP** (`CUDA_VISIBLE_DEVICES=0`, strategy `model`, which with one visible GPU puts the whole model on it). Smallest memory, no NCCL. If this fails on a clean card the cause is R2 or R3.
2. **L2: DDP over both GPUs, NF4, micro-batch 1.** Adds NCCL and the second replica.
3. **L3: same, all seven projections** (HEAD default) instead of attention only.
4. **L4: fp16 base, micro-batch 1**, only if you want to avoid the QLoRA merge mismatch (section 5). Predicted to fit `[D]`; if it fails while L1 passes, the OOM is in the loss path (R3).
5. **L5: raise the micro-batch to 2** on the first rung that passed. Speed gain only; skip if L1-L3 are slow enough to matter.

**Pass criteria for a rung:** `done.json` written; `probe ok ... peak [..] GiB` printed with **peak at most 11 GiB per GPU** (leaves headroom for evaluation and fragmentation); finite loss; the epoch-end validation ran. **Known blind spots of the current smoke test** (C3): the probe uses the longest of only the 96 smoke examples, not the longest of the real training set, and the validation pass uses batches of 2 on the first 16 chunks, not the longest. So a pass on the smoke test does not prove a full run survives. Until C3 is made, treat G0 as necessary but not sufficient, and read the first 5 minutes of the real run (its own probe runs on the real longest examples).

**Send back:** the nvidia-smi line, the commit, the package versions, the full OOM message (from the log, or `oom.json` if it exists), and `error_rank0.txt` from the 11:39 failure.

### 2.5 Serial loading `[M]` (read from code and your log)

| Where | Behaviour |
|---|---|
| Training (`lora_worker.py`) | Ranks load the base model **one after the other** with a barrier between them. Confirmed by your log (44 s, then 10 s). The first rank also downloads the weights. Not covered: `serving.prefetch_weights` exists but the worker does not call it, so rank 0 downloads while rank 1 waits (harmless, only slower) |
| Merge (`lora.merge_adapter`) | One process, fp16, `low_cpu_mem_usage=True`, on `cuda:0`. Run it with both GPUs free |
| Inference (`HFDataParallelBackend`) | `serial_load=True` by default: replica g+1 starts only after replica g is ready. Model-parallel fallback is one process |
| Not serial | Tokenisation and data preparation (cheap, deterministic) |

Set `HF_TOKEN` (the log warns about unauthenticated requests).

## 3. Systems

| Arm | What | Status |
|---|---|---|
| **L-C** (primary) | Qwen2.5-3B-Instruct + LoRA r=16, Format C (chunk copied with role tags), chat-template prompt, loss on the tagged output only | Code exists: `tagged.py`, `lora.py`, `lora_worker.py`. **Never run on a GPU** (module docstrings say UNTESTED) |
| **L-T** (second) | Qwen2.5-3B + LoRA + linear token-classification head over the same BIO labels, 512/128 windows as RoBERTa | **No code.** Needs C9. Caveat: a decoder is causal, so each token sees only its left context; this is a known handicap, flag it and do not call a loss "decoders cannot do this" |
| Comparators (already run, same 100 docs) | RoBERTa-base n=2,270 seeds 13/21/42 (`notebooks/1_1/workspace/runs/roberta_n2270_s*`); 3B Format A real 5-shot (`llm_qwen2.5-3b_fmtA_shots5_nocap`, `notebooks/1_3` and `5_1b`) | Measured |
| Stretch | 7B QLoRA | Only if L-C passes G0, G1 and the time budget allows |

Run ids follow the repo convention and name what was run: `lora_<model>_<fmt>_<quant>_<targets>_r<r>_ep<n>[_<tag>]`.

## 4. Data `[M]` unless noted

- Train: FOLD_1-3, 2,270 docs (same as RoBERTa). Validation: FOLD_4, **only for choosing the checkpoint** (validation loss, as in the paper); L-C uses at most 150 FOLD_4 chunks (`max_val_chunks`), RoBERTa used all 755 documents. State this difference.
- Report: the 100-doc FOLD_5 sample (seed 13, ids in `sample_ids.txt`). Never tuned on.
- Training examples: one per 500-word / 100-overlap chunk (the chunking inference uses). About 2.45 chunks per document `[M]` (245 chunks for 100 docs), so about **5,560 training chunks** `[D]`; count them exactly in G1.
- Tuning of anything beyond the checkpoint (max_new_tokens, merge check) must use a FOLD_4 dev sample of 100 documents, which Phase 0 of the roadmap says to create and which does not exist yet.

## 5. Training protocol `[P]`

| Setting | Value | Why |
|---|---|---|
| Base | Qwen2.5-3B-Instruct | the only size with a tested serving path |
| Quantisation | **NF4 (QLoRA)** unless L4 passes | NF4 is what is known to leave headroom `[D]` |
| LoRA | r=16, alpha 32, dropout 0.05, targets as decided at G0 (attention-only or all seven) | untuned defaults, say so |
| Epochs, lr | 2, 1e-4 (2e-4 is common for QLoRA; choose before the run, do not tune on FOLD_5) | repo defaults |
| Effective batch | 16, constant across strategies, so a run can resume under another strategy | repo design |
| Max length | 2048 tokens (longest smoke example 1,835) | check the real longest in G1; **a dropped example is a silently missing training chunk** |
| Checkpoint | best FOLD_4 validation loss, evaluated every epoch end | the paper's rule for RoBERTa |
| Seeds | 1 for the first run | **report this as a limit.** RoBERTa has 3 seeds; one LoRA seed cannot show seed variance. Add 2 more seeds for the finalist if the gate says the verdict could flip |
| Persistence | write the run folder under `/kaggle/working` and save a notebook version or dataset after each epoch | a Kaggle session is capped at 12 h and the folder is lost when it ends |

**QLoRA merge mismatch.** An adapter trained on a 4-bit base and merged into the fp16 base is not exactly the model that was trained (`lora.py` docstring). Pre-registered handling: serve the merged fp16 model, and **before the real evaluation** compare its validation loss with the adapter-on-NF4 validation loss on the same 150 FOLD_4 chunks. If they differ by more than 0.02 nats `[P, untuned]`, report the evaluated model as "merged fp16" and add a caveat, or evaluate the adapter on the NF4 base instead (needs C8).

## 6. Inference `[P]`

- HF generate through `merged_spec(...)` (data-parallel replicas, serial load, falling back to model-parallel through the resilient chain). **vLLM is not an option yet:** both vLLM arms failed in 1.3 (`1.3_summary.json`, "data-parallel worker 0 failed") `[M]`.
- `max_new_tokens` at least the tagged length of a chunk, about 0.9-1.2 k tokens (`lora.py` docstring). `merged_spec` defaults to 2048, but the project-wide `LLM.max_new_tokens = 768` ("fixed for all runs", `config.py`) **would truncate Format C**. Check `raw_output_stats(...)['share_at_cap']` is about 0.
- Greedy decoding, batch size 1 (the setting that avoided OOM before), 100-doc sample, standard prediction schema through `tagged.run_tagged_extraction` (resumable, writes `meta.json` with tokens in/out, wall clock, parse failures, mean coverage).
- Report next to F1: parse-failure rate (chunk reproducing under 80% of the input words counts as failed), mean coverage, unaligned spans, `share_at_cap`, mention agreement with RoBERTa and with the 5-shot run, seconds and tokens per document.

## 7. Metrics and decision rule (to be applied mechanically by the notebook)

- Evaluator `1.0.0`, typed exact micro-F1 primary; role macro-F1, precision, recall, five-way error counts, spurious per gold mention reported with it.
- Paired document bootstrap, one shared index matrix, seed 13, 1,000 resamples. **Tolerance epsilon = max(0.03, observed paired CI half-width)**, written into the prereg before the run (lesson 2, `03_findings_and_trust.md`).
- Per RoBERTa seed s in {13, 21, 42}, delta_s = F1(L-C) minus F1(RoBERTa, seed s), CI [lo_s, hi_s]:

| Class | Condition |
|---|---|
| BEATS | lo_s > 0 |
| MATCHES | lo_s > -epsilon (and not BEATS) |
| WORSE | hi_s < 0 and lo_s <= -epsilon |
| UNDECIDED | otherwise |

- **H1.2a verdict:** SUPPORTED if all three seeds are BEATS or MATCHES; NOT SUPPORTED if all three are WORSE; UNDECIDED otherwise. Apply the same rule to L-T if it is built.
- **H1.2b:** on 100 documents report ACQUIRED and SELLING F1 with CIs, and the verdict is UNDECIDED by construction. If H1.2a is SUPPORTED or UNDECIDED, re-score the L-C finalist and RoBERTa on the full 754-document FOLD_5 (inference cost in section 9), with epsilon_role = max(0.03, observed half-width).
- **H1.2c:** ratio = cost per 1,000 docs of L-C inference over RoBERTa inference, from `cost.measurement_from_meta`, using the 1.3 hardware and price scenario unchanged (no new price assumptions). SUPPORTED if the ratio is at least 10 in the 1.3 reference scenario. Also report against RoBERTa on CPU. 1.3's own ratio caveat applies: its verdict had a single timing repeat.
- **What an interpretation must show beyond F1:** the error breakdown (does L-C fix spurious predictions, the dominant error, or only wrong-role swaps?), because the hypothesis's mechanism is "deal structure", which predicts a drop in ACQUIRED-to-SELLING swaps specifically.

## 8. Pareto and break-even

Quality axis: typed F1 on the 100-doc sample (paired CIs as bars). Cost axis: dollars per 1,000 documents at inference (log scale), plus the fixed training cost in GPU-seconds x GPUs (RoBERTa: 1,752.6 s at 2 T4 `[M]`, `1_1/.../roberta_n2270_s13/meta.json`) and the break-even volume `cost.break_even_table`. Points: RoBERTa (3 seeds), 3B 5-shot Format A, L-C, L-T, and 14B 4-bit as a reference marked "confounded" (`03_findings_and_trust.md` trap 2).

## 9. Compute budget (all `[D]` until measured in G1; replace with measured values)

- Training tokens per epoch: about 5,560 chunks x about 1,260 tokens = **7.0 M**; two epochs 14 M. At an assumed 1,000 / 2,000 / 4,000 tokens per second across both GPUs that is 3.8 / 1.9 / 0.95 h. The worker logs `tok_per_s` every 10 steps; read the real value off the smoke test, then use `lora.estimate_training`.
- Inference output: 245 chunks x roughly 0.55-1.0 k tagged tokens (the `lora.py` docstring says 0.9-1.2 k for a full 500-word chunk; the mean chunk is shorter), so about **135-245 k generated tokens per 100 docs, 6-10 times the 23 k of the Format A run** (`meta.json`, measured 23,115). Decode, not prefill, now dominates. The 5-shot run took 20.8 s per document wall clock on 2 GPUs; the Format C figure is unmeasured. A 100-doc run is plausibly hours, a 754-doc run a full session or more. **Measure on 10 documents first** and extrapolate before committing the full-fold re-score.

## 10. Gates, in order

| Gate | Check | Pass | If it fails |
|---|---|---|---|
| **G0** | OOM ladder (section 2.4) | a rung passes with peak at most 11 GiB | send the section 2.4 data; do not train |
| **G1** (CPU, needs the dataset) | Round trip on the full 754-doc FOLD_5: gold -> `render_tagged` -> `parse_tagged` -> `aggregate_chunks` -> score. This is the Format C analogue of the 0.483 ceiling check | typed F1 close to 1.0 | a ceiling below 1.0 is a property of the format (overlap resolution, word-boundary mapping): report it next to every L-C number |
| **G1b** | Count training chunks and tokens, longest example vs `max_len`, dropped count | under 2% dropped | raise `max_len` and redo G0 at the new length |
| **G2** | 30-minute training slice: tok/s, projected total hours | projected total at most 8 h across at most 2 sessions | subsample empty chunks (`neg_keep`, it changes the training distribution, say so) or cut epochs |
| **G3** | Merge check (5), plus a 10-doc inference trial on the FOLD_4 dev sample: parse failures, coverage, `share_at_cap`, seconds per document | parse failures under 5%, `share_at_cap` about 0 | fix `max_new_tokens` or the output format before the 100-doc run |
| **G4** | Prereg file committed with epsilon fixed | committed | do not run |
| **G5** | The 100-doc run, the decision rule, the Pareto plot | verdict applied mechanically | |

## 11. Open decisions for you

1. **Attention-only or all seven projections?** The OOM logs used attention-only. HEAD uses all seven (more capacity, 4x the adapter parameters, memory impact small). Pick before the prereg; it is a confound with nothing else if you fix it.
2. **L-T: build it?** It needs new code (C9) and has the causal-mask handicap. Without it H1.2 tests only "a generative LoRA", not "a LoRA decoder" in general. The roadmap asks for both arms.
3. **Seeds:** 1 seed first, 3 only if the verdict is within noise of the rule?
4. **Full-fold re-score:** commit to it up front (section 7, H1.2b) or decide after the 100-doc result?

## 12. Claims not to make

- "LoRA matches/beats RoBERTa" from one seed and 100 documents, or from a per-role cell with 47 SELLING mentions.
- Any statement about "decoders" from a single 3B model with attention-only adapters.
- Comparing L-C with the Format A few-shot rows without the ceiling caveat.
- Citing the paper's 554x or any paper number as verified here.

## 13. Code changes (STATUS: C0-C6 MADE on 2026-12-02, see `lora_fixes.patch`; C7-C12 not made)

Tested on CPU only (55 tests pass, incl. selective-loss equality and launcher logic). **Nothing here has run on a GPU, and DDP/NF4 paths cannot be tested without one.**

| Id | File | Change | Why |
|---|---|---|---|
| C0 | `lora_worker.py` | `model.train()` before the probe (R5) | MADE |
| C1 | `lora_worker.py`, `lora.py` | Log the full `torch.cuda.OutOfMemoryError` text to the log (not only `oom.json`, truncated to 500 characters). Do not delete `oom.json` at the start of each attempt; write `oom_<strategy>_mb<k>.json`. Print `torch.cuda.mem_get_info()` for every visible GPU at worker start and stage markers ("loaded", "peft", "probe start") | The message that decides R1 vs R3 is currently lost · **MADE** |
| C2 | `lora_worker.py` | Compute the loss only at positions with labels, in slices of about 512 positions through `lm_head` with checkpointing, instead of full-sequence logits (roughly half of the positions carry labels in Format C: the target is the copied chunk, and the mean example is 1,261 tokens `[M]`, so about 500-600 tokens are target `[D]`). Same loss value. Must run inside the module that DDP wraps | Removes the 1-4 GiB loss peak; this is the largest single memory item and the most likely thing that makes mb2 and the fp16 base fit · **MADE** |
| C3 | `lora_worker.py` | Probe on the longest examples of the **full** training set even in smoke mode; add an `evaluate()` call on the longest validation examples to the probe; set the evaluation micro-batch to the training micro-batch (it is hard-coded to 2) | A smoke pass currently does not cover the worst case, and an OOM at the first epoch end would waste hours · **MADE** |
| C4 | `lora_worker.py`, `lora.py` | Make `target_modules` a config field (`"attn"` / `"all"`) and record it, the commit hash and package versions in `done.json` | The logged runs were attention-only; HEAD cannot produce them · **MADE** |
| C5 | `lora.py` | Between attempts: kill leftover children, wait until each GPU shows under 1 GiB used, log free memory per attempt; refuse to start if another process holds more than 1 GiB | R1: attempts are launched back to back · **MADE** |
| C6 | `lora.py` | On a non-OOM failure include the tail of `error_rank*.txt` in the exception | The 11:39 exit-1 failure has no cause in what was pasted · **MADE** |
| C7 | `lora_worker.py` | Under model-parallel with the tied embedding, `device_map="balanced"` keeps the output head with the embedding on GPU 0 (`[D]`, from accelerate's handling of tied weights; verify with `model.hf_device_map`), so the largest activation lands on GPU 0. Check the map; cap GPU 0's `max_memory` lower | Model-parallel may help less than expected; C2 makes this mostly moot |
| C8 | new function (not the frozen evaluator) | `val_loss(model_or_dir, val_jsonl)` to compare adapter-on-NF4 with the merged fp16 model on the same chunks | The merge check in section 5 |
| C9 | new `utils/lora_tokcls.py` (+ worker flag) | Token-classification arm L-T: LoRA on Qwen plus a linear head, BIO labels and 512/128 windows reused from `encoder.py`, predictions through `tags_to_mentions` | The roadmap's arm (b) does not exist |
| C10 | new module | Per-role paired F1 difference from `per_doc_counts` and `stats.paired_diff` (verify the array layout against `stats.py` before relying on it) | H1.2b |
| C11 | `serving.py` / docs | vLLM failures in 1.3 are unexplained (`"data-parallel worker 0 failed:"` with an empty message). Not needed for L-C if HF inference is used, but needed for any cost claim under vLLM | Keep the cost ratio honest |
| C12 | `00_START_HERE.md`, `07_session_log.md` | Bump the snapshot line to the current HEAD; add the session entry | The docs are one snapshot behind the code |
