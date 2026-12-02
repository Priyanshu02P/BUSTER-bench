#!/usr/bin/env python
"""
LoRA / QLoRA training worker (hypothesis 1.2). Run it through ``lora.train_lora`` (which handles the strategy fallback), or by hand:

    python -m torch.distributed.run --standalone --nproc_per_node=2 lora_worker.py --config cfg.json --strategy ddp --micro-batch 2
    python lora_worker.py --config cfg.json --strategy model --micro-batch 1          # one process, layers split over both GPUs

Standalone on purpose (no import of the rest of the package) so it runs from any working directory.
STATUS: UNTESTED on Kaggle T4 x2 (no GPU in the authoring environment). Run ``smoke`` (cfg["max_steps"] = 6) first.

Design
------
* Custom loop (like encoder.py): fp16 autocast + GradScaler, fp32 LoRA weights over a frozen 16-bit (or NF4) base, gradient
  checkpointing, gradient accumulation to a fixed EFFECTIVE batch whatever the number of GPUs / micro-batch.
* RESUMABLE and strategy-independent: epoch e uses permutation Random(seed*1000+e); optimizer step s consumes examples
  [s*B, (s+1)*B) of it, so a run that started under DDP can continue under model-parallel (or with a smaller micro-batch).
* SERIAL LOADING: under DDP the ranks load the base model one after the other (barrier between), which halves the peak host-RAM
  use and avoids two processes reading the same shards at once.
* A fwd/bwd PROBE on the longest examples runs before step 1, so an OOM shows up in the first minute, not after two hours.
* Best adapter = lowest validation loss (the paper's rule: FOLD 4), evaluated at every epoch end.
* SELECTIVE LOSS (cfg["chunked_loss"], default on): the LM head is applied only to positions that carry a label, in slices of
  ``LOSS_SLICE`` positions under activation checkpointing, so the full-sequence logits (1 to 4 GiB for a 1.8k-token sequence on a
  152k vocabulary) are never materialised. Same value as the Hugging Face mean loss (see ``selective_ce`` and test_lora_loss.py).
* The probe also runs the validation pass on the longest validation examples, and the validation micro-batch equals the training one.
* Every OOM leaves the FULL PyTorch message in the log and in ``oom_<strategy>_mb<k>_rank<r>.json`` (plus ``oom.json`` for the launcher).
* Exit codes: 0 ok | 17 CUDA OOM (the launcher then retries with a smaller micro-batch / other strategy) | 3 persistent NaN loss.
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

OOM_EXIT, NAN_EXIT = 17, 3


def log(msg):
    print(f"[lora] {msg}", flush=True)


def mem(tag, torch):
    """One line per visible GPU: free / total GiB as the driver sees it (includes other processes) and this process's allocation."""
    try:
        parts = []
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            parts.append(f"cuda:{i} free {free / 2**30:.1f}/{total / 2**30:.1f} GiB, torch-allocated {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB")
        log(f"mem[{tag}] " + " | ".join(parts))
    except Exception as e:                                           # never let diagnostics break training
        log(f"mem[{tag}] unavailable: {e!r}")


LOSS_SLICE = 512


def selective_ce(hidden, lm_head, labels, torch, slice_len=LOSS_SLICE):
    """Mean next-token cross-entropy over positions whose NEXT label is not -100, without building full-sequence logits.
    hidden: (B, T, H) final hidden states; labels: (B, T) with -100 on the prompt. Identical to HF's shift-and-mean loss."""
    from torch.utils.checkpoint import checkpoint
    h, y = hidden[:, :-1], labels[:, 1:]
    keep = y != -100
    n = int(keep.sum())
    if n == 0:
        return hidden.sum() * 0.0
    h, y = h[keep], y[keep].to(h.device)                             # (n, H), (n,)
    dev = lm_head.weight.device
    h, y = h.to(dev), y.to(dev)

    def piece(hs, ys):
        return torch.nn.functional.cross_entropy(lm_head(hs).float(), ys, reduction="sum")

    total = 0.0
    for i in range(0, n, slice_len):
        total = total + checkpoint(piece, h[i:i + slice_len], y[i:i + slice_len], use_reentrant=False)
    return total / n


def make_loss_module(peft_model, torch, chunked):
    """Module whose forward returns the loss; DDP wraps THIS, so the gradient hooks cover everything. ``chunked=False`` = HF loss."""
    class LossModule(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, labels):
            if not chunked:
                return self.m(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
            causal = self.m.base_model.model                          # Qwen2ForCausalLM inside the PEFT wrapper
            hidden = causal.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return selective_ce(hidden, causal.lm_head, labels, torch)
    return LossModule(peft_model)


def versions():
    out = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            import importlib.metadata as md
            out[name] = md.version(name)
        except Exception:
            out[name] = None
    return out


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def tokenise(tok, ex, max_len):
    """Prompt tokens are masked (-100); the loss covers the tagged text and the end-of-turn token only."""
    prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(ex["messages"] + [{"role": "assistant", "content": ex["target"]}], tokenize=False)
    assert full.startswith(prompt), "chat template is not prefix-stable; adapt tokenise()"
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    f_ids = tok(full.rstrip("\n"), add_special_tokens=False).input_ids       # drop the template's trailing newline after <|im_end|>
    if len(f_ids) > max_len or f_ids[:len(p_ids)] != p_ids:
        return None
    return f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]


def collate(batch, pad_id, torch):
    n = max(len(b[0]) for b in batch)
    ids = torch.full((len(batch), n), pad_id); lab = torch.full((len(batch), n), -100); att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids, att, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--strategy", choices=["ddp", "model"], required=True)
    ap.add_argument("--micro-batch", type=int, required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()); out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    rank, world, local = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    import torch
    import torch.distributed as dist
    ddp = a.strategy == "ddp" and world > 1
    if ddp:
        torch.cuda.set_device(local); dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))   # ranks wait for each other while one loads / evaluates
    else:
        world, rank, local = 1, 0, 0
    is0 = rank == 0
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    try:
        run(a, cfg, out, rank, world, local, ddp, is0, torch, dist, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            LoraConfig, get_peft_model, prepare_model_for_kbit_training)
    except torch.cuda.OutOfMemoryError as e:
        msg = str(e)
        rec = json.dumps({"rank": rank, "strategy": a.strategy, "micro_batch": a.micro_batch, "error": msg})      # FULL message: it names the allocation size and who holds the rest
        (out / "oom.json").write_text(rec)
        (out / f"oom_{a.strategy}_mb{a.micro_batch}_rank{rank}.json").write_text(rec)
        log(f"CUDA OUT OF MEMORY (rank {rank}, strategy {a.strategy}, micro-batch {a.micro_batch}) -> exit {OOM_EXIT}")
        log("torch message: " + msg.replace("\n", " ")[:1500])
        try:
            mem("at OOM", torch)
        except Exception:
            pass
        sys.exit(OOM_EXIT)
    except BaseException:
        (out / f"error_rank{rank}.txt").write_text(traceback.format_exc())
        raise


def run(a, cfg, out, rank, world, local, ddp, is0, torch, dist, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        LoraConfig, get_peft_model, prepare_model_for_kbit_training):
    mb, eff = a.micro_batch, cfg["effective_batch"]
    if eff % (world * mb):
        raise SystemExit(f"effective_batch {eff} must be divisible by world*micro_batch = {world * mb}")
    accum = eff // (world * mb)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["base"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # ---- data (every rank tokenises the same thing: cheap, and deterministic) -------------------------
    tr_raw, va_raw = load_jsonl(out / "train.jsonl"), load_jsonl(out / "val.jsonl")[: cfg["max_val_chunks"]]
    tr_all = [t for t in (tokenise(tok, e, cfg["max_len"]) for e in tr_raw) if t]
    va_all = [t for t in (tokenise(tok, e, cfg["max_len"]) for e in va_raw) if t]
    probe_tr, probe_va = tr_all, va_all                              # the probe always sees the WORST case of the full sets, even in a smoke test
    tr, va = tr_all, va_all
    if cfg.get("max_steps"):                                         # smoke test: few examples, but the probe above still uses the full sets
        tr_raw = tr_raw[: eff * cfg["max_steps"]]; va_raw = va_raw[:16]
        tr = [t for t in (tokenise(tok, e, cfg["max_len"]) for e in tr_raw) if t]; va = [t for t in (tokenise(tok, e, cfg["max_len"]) for e in va_raw) if t]
    if is0:
        log(f"targets={cfg.get('targets', 'all')} quant={cfg['quant']} chunked_loss={cfg.get('chunked_loss', True)} max_len={cfg['max_len']} | "
            f"full set: train {len(tr_all)} val {len(va_all)}, longest train {max(len(x) for x, _ in tr_all)} longest val {max(len(x) for x, _ in va_all)}")
        log(f"strategy={a.strategy} world={world} micro_batch={mb} accum={accum} effective_batch={eff} | train {len(tr)}/{len(tr_raw)} "
            f"(dropped {len(tr_raw) - len(tr)} longer than {cfg['max_len']} tokens) | val {len(va)} | mean len {sum(len(x) for x, _ in tr) / len(tr):.0f} "
            f"max {max(len(x) for x, _ in tr)}")
    if is0 and len(tr) < 0.98 * len(tr_raw):
        log(f"WARNING: {len(tr_raw) - len(tr)} of {len(tr_raw)} examples dropped (too long, or the chat template is not prefix-stable): check max_len")
    spe = len(tr) // eff                                             # optimizer steps per epoch (last partial batch dropped)
    total = spe * cfg["epochs"] if not cfg.get("max_steps") else min(cfg["max_steps"], spe * cfg["epochs"])
    if spe < 1:
        raise SystemExit("fewer training examples than one effective batch")

    # ---- model: ranks load ONE AFTER THE OTHER --------------------------------------------------------
    if is0:
        mem("worker start", torch)
    model = None
    for r in range(world):
        if rank == r:
            kw = {"torch_dtype": torch.float16}
            if cfg["quant"] == "nf4":
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            if ddp or torch.cuda.device_count() == 1:
                kw["device_map"] = {"": local}
            else:                                                    # naive model parallel: layers split over all GPUs, room kept for activations
                kw["device_map"] = "balanced"
                kw["max_memory"] = {i: f"{max(1.0, torch.cuda.get_device_properties(i).total_memory / 2**30 - cfg['reserve_gib']):.1f}GiB"
                                    for i in range(torch.cuda.device_count())}
            t0 = time.time(); model = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw)
            log(f"rank {rank}: base model loaded in {time.time() - t0:.0f}s")
            mem(f"rank {rank} after load", torch)
        if ddp:
            dist.barrier()
    model.config.use_cache = False
    gc_kw = {"use_reentrant": False}
    if cfg["quant"] == "nf4":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=gc_kw)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kw); model.enable_input_require_grads()
    targets = cfg.get("targets", "all")
    if targets not in ("attn", "all"):
        raise SystemExit(f"cfg targets must be 'attn' or 'all', got {targets!r}")
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"] + ([] if targets == "attn" else ["gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], task_type="CAUSAL_LM",
                                             target_modules=target_modules))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()                                  # fp32 adapters: required by GradScaler, and more stable
    params = [p for p in model.parameters() if p.requires_grad]
    if is0:
        log(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.1f} M")
    dev = torch.device(f"cuda:{local}") if (ddp or torch.cuda.device_count() == 1) else next(model.parameters()).device
    lossmod = make_loss_module(model, torch, chunked=cfg.get("chunked_loss", True))
    wrapped = torch.nn.parallel.DistributedDataParallel(lossmod, device_ids=[local], find_unused_parameters=False) if ddp else lossmod

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm = max(1, int(cfg["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    step, best, hist = 0, float("inf"), []

    ck = out / "ckpt" / "state.pt"
    if ck.exists():                                                  # resume (possibly under another strategy / micro-batch)
        st = torch.load(ck, map_location="cpu")
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in st["lora"]:
                    p.copy_(st["lora"][n].to(p.device))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        step, best, hist = st["step"], st["best"], st["hist"]
        del st
        if is0:
            log(f"RESUMED at optimizer step {step}/{total} (best val loss so far {best:.4f})")

    def fwd_bwd(batch, scale, sync):
        ids, att, lab = (t.to(dev) for t in collate(batch, pad_id, torch))
        with (wrapped.no_sync() if (ddp and not sync) else contextlib.nullcontext()), torch.autocast("cuda", dtype=torch.float16):
            loss = wrapped(ids, att, lab)
        scaler.scale(loss * scale).backward()
        return float(loss.detach()), int(att.sum())

    # ---- probe: the longest examples, forward + backward, nothing is updated -----------------------------
    def evaluate(examples=None):
        """Validation loss (mean per target token). Micro-batch = the training micro-batch, so it cannot need more memory than training."""
        examples = va if examples is None else examples
        model.eval(); s = n = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(examples), mb):
                ids, att, lab = (t.to(dev) for t in collate(examples[i:i + mb], pad_id, torch))
                loss = lossmod(ids, att, lab)
                k = int((lab[:, 1:] != -100).sum()); s += float(loss) * k; n += k
        model.train()
        return s / max(1, n)

    mem("before probe", torch)
    model.train()
    longest = sorted(probe_tr, key=lambda t: -len(t[0]))[:mb]
    fwd_bwd(longest, 1.0, sync=False); opt.zero_grad(set_to_none=True)
    if is0:
        log(f"probe train ok: {mb} x {len(longest[0][0])} tokens, peak {[round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]} GiB per visible GPU")
    longest_va = sorted(probe_va, key=lambda t: -len(t[0]))[:mb]
    evaluate(longest_va)
    if is0:
        log(f"probe eval ok: {mb} x {len(longest_va[0][0])} tokens, peak {[round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]} GiB per visible GPU")
        log(f"probe ok (train + eval on the longest examples of the FULL sets)")
        mem("after probe", torch)

    def save_state():
        if not is0:
            return
        ck.parent.mkdir(parents=True, exist_ok=True)
        tmp = ck.with_suffix(".tmp")
        torch.save({"lora": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "best": best, "hist": hist}, tmp)
        os.replace(tmp, ck)

    model.train(); t_start, tok_seen, nan_run, step0 = time.time(), 0, 0, step
    while step < total:
        epoch, within = divmod(step, spe)
        perm = random.Random(cfg["seed"] * 1000 + epoch).sample(range(len(tr)), len(tr))
        idx = perm[within * eff:(within + 1) * eff][rank::world]       # this rank's share of the effective batch
        run_loss = 0.0
        for k in range(accum):
            micro = [tr[i] for i in idx[k * mb:(k + 1) * mb]]
            l, n_tok = fwd_bwd(micro, 1.0 / accum, sync=(k == accum - 1)); run_loss += l / accum; tok_seen += n_tok * world
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        nan_run = nan_run + 1 if not math.isfinite(run_loss) else 0
        if nan_run >= 5:
            (out / "nan.json").write_text(json.dumps({"step": step})); log("persistent NaN loss: stop (fp16 overflow? try quant=nf4 or a lower lr)"); sys.exit(NAN_EXIT)
        if is0 and (step % cfg["log_every"] == 0 or step == total):
            el = time.time() - t_start
            rec = {"step": step, "of": total, "epoch": step / spe, "loss": run_loss, "lr": sched.get_last_lr()[0], "tok_per_s": tok_seen / el,
                   "elapsed_s": el, "eta_s": el / max(1, step - step0) * (total - step),
                   "scale": scaler.get_scale()}
            (out / "train_log.jsonl").open("a").write(json.dumps(rec) + "\n"); log(json.dumps(rec))
        if step % cfg["save_every"] == 0:
            save_state()
        if step % spe == 0 or step == total:                         # epoch end: validation loss, keep the best adapter
            if is0:
                vl = evaluate(); hist.append({"step": step, "val_loss": vl}); log(f"epoch end step {step}: val loss {vl:.4f} (best {min(best, vl):.4f})")
                if vl < best:
                    best = vl; model.save_pretrained(out / "best")
            if ddp:
                dist.barrier()
            save_state()
    if is0:
        model.save_pretrained(out / "last")
        (out / "done.json").write_text(json.dumps({"steps": step, "best_val_loss": best, "history": hist, "strategy": a.strategy, "world": world,
                                                  "micro_batch": mb, "train_seconds_this_session": time.time() - t_start,
                                                  "base": cfg["base"], "quant": cfg["quant"], "n_train": len(tr),
                                                  "targets": targets, "chunked_loss": cfg.get("chunked_loss", True), "r": cfg["r"], "max_len": cfg["max_len"],
                                                  "code_commit": cfg.get("code_commit"), "versions": versions()}, indent=1))
        log("done")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
