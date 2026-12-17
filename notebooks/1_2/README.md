# 1.2 · Does a LoRA-tuned LLM match RoBERTa, and at what cost?

**Status:** **attempted, no result.** The 6-step smoke test passed on 2026-12-15 (Kaggle 2 x T4), the full training run then ran out of memory in all four fallback attempts before the first optimizer step, and the notebook stopped there. Nothing was merged, evaluated or scored. README written 2026-12-17 from the committed logs and artifacts. **Verdict: none (H1.2 NOT RUN).** The run executed a **stale code snapshot** (`cecf5f1`, see below), so it says little about the current repository code.

## Abstract

Hypothesis H1.2: a LoRA-tuned LLM trained on the same 2,270 documents as RoBERTa matches or beats it on ACQUIRED and SELLING typed F1, at a much higher cost. Design (pre-registered text `workspace/prereg/1.2.md`, spec `instructions/08_spec_1.2_lora.md`): **Qwen2.5-1.5B-Instruct** (the spec's primary was 3B; the 1.5B base is what this notebook uses), fp16 LoRA, r=16, alpha=32, all seven linear projections (18.5 M trainable parameters), 2 epochs, lr 1e-4, effective batch 16, micro-batch 2, `max_len` 2560, gradient checkpointing, **Format C** (the model copies the 500-word chunk and wraps mentions in role tags; no propagation, so the 0.483 Format A ceiling does not apply), best adapter by validation loss on 150 FOLD 4 chunks, one seed (13). Non-inferiority margin 3 points per role; cost rule: LoRA inference at least 10x RoBERTa's per 1,000 documents.

## What happened

| Step | Result |
|---|---|
| Format C round-trip ceiling on real documents (gold labels through the pipeline) | **1.000** typed F1 (Format A: 0.499 on the sample). The parser and chunk merge lose nothing; gate G1 of the spec is passed for the pipeline |
| Training data | 5,678 chunks from FOLD 1-3 (2,897 with mentions, 13,060 gold mentions); 150 validation chunks from FOLD 4 (149 after the length filter); mean length 1,278 tokens, **max 2,549**; 4 chunks (0.07%) above `max_len` are dropped; target tokens mean 524, p99 757, max 1,423; planned `max_new_tokens` for inference 1,664 |
| Smoke test (96 chunks, 6 steps; longest example 1,835 tokens) | DDP mb2 OOM, DDP mb1 OOM, model-parallel mb2 OOM, **model-parallel mb1 passed**: loss 0.070 -> 0.036, validation loss 0.0507, about 825 tokens per second, 158 s; probe peak 11.2 GiB on GPU 0 and 6.1 GiB on GPU 1 for one 1,835-token sequence |
| Full training (5,674 chunks, longest 2,549 tokens) | **OOM in all four attempts** (DDP mb2, DDP mb1, model mb2, model mb1), each within about 50 s of start; no `train_log.jsonl`, no checkpoint. `oom.json` (model, mb1): "Tried to allocate 1.44 GiB ... GPU 0 ... 14.02 GiB is allocated by PyTorch" |
| Merge, inference, scoring, cost, verdict (notebook sections 6 to 9) | not run |

## Why it failed: the evidence points at the code snapshot, not at the model size

1. **The notebook pins an old commit.** Setup cell: `git checkout --detach cecf5f1` (the log prints `HEAD is now at cecf5f1 test: H 1.3 LLM vs Encoder serving cost`). That is a 1.3-era commit. Its position relative to the 2026-12-02 LoRA fixes cannot be checked here (the zip has no `.git`), but the logs carry the signature of a worker **without** those fixes (recorded in `instructions/04_code_map.md`: loss on labelled positions only, probe in training mode on the longest examples of the full sets, full OOM text in `oom_<strategy>_mb<k>_rank<r>.json`): the probe line reads `probe ok: 1 x 1835 tokens` (the current worker prints `probe train ok` / `probe eval ok` on the longest examples of the FULL sets), and no `oom_*_rank*.json` files exist.
2. **The failed allocation is exactly the full-sequence logits tensor.** 2,549 tokens x 151,936 vocabulary entries x 4 bytes (fp32) = 1.443 GiB; the error says 1.44 GiB. With the HF loss, the logits of the longest sequence are materialised, and the card has only 122 MiB free. The chunked loss of the current worker (`selective_ce`, 512-position checkpointed slices) exists to avoid exactly this allocation. This is a **derived** match, not a proof; the current worker has never run on a GPU.
3. **The smoke test could not see it.** Its 96 chunks (cut to `effective_batch x max_steps` before the probe in the old worker) have a longest example of 1,835 tokens, 714 tokens short of the real maximum. It printed "GPU MEMORY GATE PASSED" and the full run failed on the first long batch.
4. **Three of four attempts of the smoke test also OOMed.** DDP never fits (each rank holds a full fp16 copy plus activations), and model-parallel micro-batch 2 does not fit at 1,835 tokens. Only model-parallel micro-batch 1 ran, with one process (`world=1`, layers split over the two GPUs, so one GPU works at a time).

## Defects found in the executed notebook

- **Vacuous length gate and a broken time estimate.** The token-statistics cell prints `mean 2, p99 2, max 2; share above max_len 2560: 0.000%`. With transformers 5.x `tokenizer.apply_chat_template(..., tokenize=True)` returns a `BatchEncoding` of length 2 (keys `input_ids`, `attention_mask`), so the "<= 2% dropped" assert (G1) was evaluated on the number 2. The worker's own count (4 of 5,678 = 0.07%) is the valid figure. The same bug makes `estimate_training` print `5678 examples x 2 tokens x 2 epochs at 825 tok/s = 0.0 h`. Correct estimate (derived): 5,674 x 1,278 x 2 epochs / 825 tokens per second = **about 4.9 h** of training at the model-parallel speed, before merge and inference.
- **The version gate checks the wrong things.** It requires the strings `gradient_checkpointing_enable`, `prepare_model_for_kbit_training` and `accum = eff // (world * mb)` in the worker, all present in the old worker, and none of the later fixes.
- **`1.2_lora_g0_smoke.ipynb` is gone.** The smoke test is now section 5.1 of `1.2_lora_vs_roberta.ipynb`.
- **Gate wording vs outcome.** The notebook's gate text says the smoke test is "a gate, not a guarantee"; here it was a guarantee of nothing, because it did not probe the longest sequence.

## What this does and does not show

- It shows that Format C is a lossless output format on real documents (ceiling 1.000) and that LoRA training of a 1.5B model runs on 2 x T4 at about 825 tokens per second in the one-process model-parallel mode at sequences up to 1,835 tokens.
- It does **not** show that 1.5B or 3B LoRA cannot be trained on 2 x T4, and it says nothing about LoRA vs RoBERTa quality or cost. Do not cite any number from this folder as a 1.2 result.
- The model is 1.5B, not 3B; if H1.2 is ever reported, say so.

## Files

- Notebook: `1.2_lora_vs_roberta.ipynb` (executed up to section 5.2; cells from section 6 have no output).
- `workspace/prereg/1.2.md` (written at run time).
- `workspace/artifacts/lora_smoke_qwen2.5-1.5b_..._qwen15b/`: `done.json`, `config.json`, `train_log.jsonl` (6 steps), `val.jsonl`, `best/` (adapter, 74 MB, trained for 6 steps: a smoke artefact, not a model), `logs/` (the four attempts).
- `workspace/artifacts/lora_qwen2.5-1.5b_..._qwen15b_s13/`: `config.json`, `oom.json`, `val.jsonl`, `logs/` (the four failed attempts).
- `workspace/results/`: `1.3_summary.json`, `5.1a_encoder_runs.csv` (restored references for the cost and RoBERTa comparison).
- `workspace/runs/`: restored references only (RoBERTa n=2270 seeds 13/21/42, 5-shot 3B runs).

## Reproduce / next steps

1. In the notebook, **replace the `cecf5f1` pin by the current commit** (or remove the checkout) and print the commit. Extend the version gate to require `selective_ce`, `oom_{a.strategy}` and `probe train ok` in the worker source.
2. Fix the token statistics: `len(tk.apply_chat_template(..., tokenize=True, return_dict=False))` or `["input_ids"]`; recompute the time estimate.
3. Run the smoke test again and **read the probe line**: it must say 2,549 tokens (the longest of the full sets), not 1,835. If model-parallel micro-batch 1 passes at 2,549 tokens, start the full run (about 4.9 h at the observed speed; resumable).
4. If it still OOMs, the new `oom_<strategy>_mb<k>_rank<r>.json` files hold the whole PyTorch message; only then consider NF4 (new tag, report the merge mismatch) or `max_len` 2048.
5. Set `max_new_tokens` to 1,664 for inference (the project default 768 truncates Format C) and check `share_at_cap`.
