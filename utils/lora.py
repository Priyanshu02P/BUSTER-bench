"""
LoRA training launcher for hypothesis 1.2 (the worker is ``lora_worker.py``).

    cfg = LoraTrainConfig()                                   # Qwen2.5-3B-Instruct, fp16 base, r=16, 2 epochs, effective batch 16
    info = train_lora(cfg, train_examples, val_examples, out_dir)         # strategy chain: DDP, then model-parallel
    merged = merge_adapter(cfg.base_hf_id, out_dir / "best", merged_dir)  # fp16 weights with the adapter folded in
    spec = merged_spec(merged, key="lora-qwen2.5-3b")                     # serve it with the same backends as every other model

FALLBACK (what you asked for: data parallel first, model parallel if CUDA OOM)
    1. DDP over both GPUs (ranks load serially), micro-batch 2
    2. DDP, micro-batch 1
    3. MODEL PARALLEL (one process, layers split over both GPUs), micro-batch 2, then 1
  Each step is tried only if the previous one ended with an out-of-memory signal (exit code 17, ``oom.json``, a killed process, or
  an out-of-memory message in the log). Any other failure stops with the log tail. Progress is checkpointed by the worker, and the
  EFFECTIVE batch is constant across steps, so a resumed run continues where the failed one stopped.
  Model-parallel is not faster (one GPU computes at a time): it is the capacity fallback.

QLoRA (``quant="nf4"``) trains on a 4-bit base; merging its adapter into the 16-bit base is NOT the model that was trained (small
mismatch). For the 3B the default ``quant="none"`` (fp16 base, 6.2 GB per GPU) avoids that and is faster.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ModelSpec
from .llm import is_oom

WORKER = Path(__file__).with_name("lora_worker.py")
OOM_EXIT = 17


@dataclass(frozen=True)
class LoraTrainConfig:
    base_hf_id: str = "Qwen/Qwen2.5-3B-Instruct"
    quant: str = "none"                  # "none" = fp16 base | "nf4" = QLoRA
    r: int = 16                          # (suggested) untuned
    alpha: int = 32
    dropout: float = 0.05
    epochs: int = 2                      # (suggested) the best-validation-loss adapter is kept, so a third epoch cannot hurt the choice
    lr: float = 1e-4                     # (suggested) conservative for fp16 on T4; 2e-4 is common for QLoRA
    effective_batch: int = 16            # (paper's encoder value, reused)
    micro_batch: int = 2
    targets: str = "all"                 # "attn" = q,k,v,o only (7.4 M parameters at r16 on the 3B) | "all" = also gate,up,down (29.9 M)
    chunked_loss: bool = True            # LM head only on labelled positions, in slices (same loss value, much less memory)
    require_free_gib: float = 1.0        # launcher refuses to start an attempt while a GPU has more than this many GiB in use
    max_len: int = 2560                  # tokens of prompt + target; a 500-word chunk is ~1.6 to 1.9k
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    seed: int = 13
    max_val_chunks: int = 150            # FOLD 4 chunks for the best-checkpoint rule (validation LOSS, as in the paper)
    save_every: int = 50                 # optimizer steps between resumable checkpoints
    log_every: int = 10
    max_steps: int | None = None         # smoke test only
    reserve_gib: float = 5.0             # model-parallel: VRAM per GPU kept free for activations


class TrainingError(RuntimeError):
    pass


def _cmd(strategy: str, mb: int, cfg_path: Path, n_gpus: int) -> list[str]:
    base = [str(WORKER), "--config", str(cfg_path), "--strategy", strategy, "--micro-batch", str(mb)]
    if strategy == "ddp":
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}"] + base
    return [sys.executable] + base


def _gpu_used_gib() -> list[float] | None:
    """Per-GPU memory in use (GiB) from nvidia-smi, or None when it is not available (CPU box, unit tests)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return [float(x) / 1024 for x in r.stdout.split() if x.strip()] if r.returncode == 0 else None
    except Exception:
        return None


def _kill_stale_workers() -> None:
    """Leftover workers of an earlier attempt would keep their GPU memory. Only processes running OUR worker script are matched."""
    try:
        subprocess.run(["pkill", "-9", "-f", str(WORKER)], capture_output=True, timeout=20)
    except Exception:
        pass


def wait_gpus_free(max_used_gib: float, timeout_s: float = 90.0, poll_s: float = 3.0) -> list[float] | None:
    """Wait until every GPU shows at most ``max_used_gib`` in use. Raises TrainingError (with nvidia-smi's process list) on timeout:
    an attempt on an occupied card fails with an out-of-memory error that says nothing about the model."""
    t0 = time.time(); used = _gpu_used_gib()
    while used is not None and max(used, default=0.0) > max_used_gib and time.time() - t0 < timeout_s:
        time.sleep(poll_s); used = _gpu_used_gib()
    if used is not None and max(used, default=0.0) > max_used_gib:
        try:
            who = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout[-2500:]
        except Exception:
            who = "(nvidia-smi failed)"
        raise TrainingError(f"GPU memory in use before the attempt: {[round(u, 1) for u in used]} GiB (limit {max_used_gib}). Another process "
                            f"(often this notebook's own kernel: restart it) holds the card. nvidia-smi:\n{who}")
    return used


def _commit() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def _error_tails(out_dir: Path, n: int = 2500) -> str:
    return "\n".join(f"--- {f.name} ---\n{f.read_text()[-n:]}" for f in sorted(out_dir.glob("error_rank*.txt")))


def _is_oom_exit(rc: int, out_dir: Path, log_text: str) -> bool:
    return rc in (OOM_EXIT, -9, 137) or (out_dir / "oom.json").exists() or is_oom(log_text[-6000:])


def train_lora(cfg: LoraTrainConfig, train_examples: list[dict], val_examples: list[dict], out_dir: str | Path,
               strategies: tuple[str, ...] = ("ddp", "model"), micro_batches: tuple[int, ...] | None = None,
               n_gpus: int | None = None, extra_env: dict | None = None, stream: bool = True) -> dict:
    """Train (or resume) and return ``done.json`` plus the list of attempts. See the module docstring for the fallback chain.
    ``extra_env``: e.g. {"NCCL_P2P_DISABLE": "1"} if DDP hangs at the first step on your Kaggle machine."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    if n_gpus is None:
        import torch
        n_gpus = torch.cuda.device_count()
    if n_gpus < 1:
        raise TrainingError("no CUDA device visible")
    from .tagged import write_jsonl
    for name, rows in (("train.jsonl", train_examples), ("val.jsonl", val_examples)):
        if not (out / name).exists():
            write_jsonl(out / name, rows)
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps({**asdict(cfg), "base": cfg.base_hf_id, "out_dir": str(out), "code_commit": _commit()}, indent=1))
    if (out / "done.json").exists():
        print("[lora] done.json exists - nothing to train (delete the output folder to retrain)")
        return {**json.loads((out / "done.json").read_text()), "attempts": []}
    mbs = micro_batches or tuple(sorted({cfg.micro_batch, max(1, cfg.micro_batch // 2), 1}, reverse=True))
    plan = [(s, mb) for s in strategies for mb in mbs if (s == "model" or n_gpus >= 2) and cfg.effective_batch % ((n_gpus if s == "ddp" else 1) * mb) == 0]
    if not plan:
        raise TrainingError(f"no valid (strategy, micro-batch) for {n_gpus} GPU(s), effective batch {cfg.effective_batch}")
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false", **(extra_env or {})}
    attempts = []
    for n_attempt, (strategy, mb) in enumerate(plan):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for old in list(out.glob("oom*.json")) + list(out.glob("error_rank*.txt")):          # keep the evidence of earlier attempts
            old.replace(out / "logs" / f"{stamp}_a{n_attempt}_prev_{old.name}")
        _kill_stale_workers()
        used = wait_gpus_free(cfg.require_free_gib)
        logf = out / "logs" / f"{stamp}_{strategy}_mb{mb}.log"
        if used is not None:
            print(f"[lora] GPU memory in use before the attempt: {[round(u, 2) for u in used]} GiB")
        print(f"[lora] attempt: strategy={strategy} micro_batch={mb} -> {logf.name}")
        cmd = _cmd(strategy, mb, cfg_path, n_gpus)
        t0 = time.time(); lines = []
        with logf.open("w") as fh:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            for line in p.stdout:
                fh.write(line); lines.append(line)
                if stream and (line.startswith("[lora]") or "Error" in line):
                    print(line.rstrip()[:300])
            rc = p.wait()
        text = "".join(lines)
        att = {"strategy": strategy, "micro_batch": mb, "exit_code": rc, "seconds": round(time.time() - t0, 1), "log": str(logf)}
        if rc == 0 and (out / "done.json").exists():
            att["outcome"] = "ok"; attempts.append(att)
            return {**json.loads((out / "done.json").read_text()), "attempts": attempts}
        att["outcome"] = "oom" if _is_oom_exit(rc, out, text) else "error"
        attempts.append(att)
        if att["outcome"] == "error":
            raise TrainingError(f"training failed (exit {rc}, {strategy}, micro-batch {mb}); not an out-of-memory signal. Log tail:\n" + text[-3000:]
                                + "\n" + _error_tails(out))
        print(f"[lora] out of memory ({strategy}, micro-batch {mb}) -> next attempt (progress is checkpointed and resumes)")
    raise TrainingError("out of memory in every attempt:\n" + json.dumps(attempts, indent=1))


def merge_adapter(base_hf_id: str, adapter_dir: str | Path, out_dir: str | Path, device: str | None = None) -> Path:
    """Fold the LoRA weights into an fp16 copy of the base model and save it with its tokenizer, so every back-end (HF, data-parallel,
    vLLM) can load it by path like any other model. Run it after training, when both GPUs are free."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(out_dir)
    if (out / "config.json").exists():
        return out
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    m = AutoModelForCausalLM.from_pretrained(base_hf_id, torch_dtype=torch.float16, device_map={"": device}, low_cpu_mem_usage=True)
    m = PeftModel.from_pretrained(m, str(adapter_dir)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(base_hf_id).save_pretrained(out)
    del m; torch.cuda.empty_cache()
    return out


def merged_spec(merged_dir: str | Path, key: str, params_b: float = 3.1, max_new_tokens: int = 2048, batch_size: int = 1,
                parallel: str = "data") -> ModelSpec:
    """ModelSpec for a merged model. ``max_new_tokens`` must exceed the chunk's tagged length (about 0.9 to 1.2k tokens for a 500-word
    chunk): ``runs.raw_output_stats(...)['share_at_cap']`` tells you if it was too small."""
    return ModelSpec(key, str(merged_dir), params_b, False, parallel=parallel, batch_size=batch_size, max_new_tokens=max_new_tokens)


def estimate_training(n_examples: int, mean_tokens: float, tok_per_s: float, epochs: int, n_gpus_label: str = "") -> str:
    """Wall-clock estimate from a MEASURED throughput (the worker logs ``tok_per_s`` every 10 steps; read it off the smoke test)."""
    sec = n_examples * mean_tokens * epochs / max(1.0, tok_per_s)
    return f"{n_examples} examples x {mean_tokens:.0f} tokens x {epochs} epochs at {tok_per_s:,.0f} tok/s {n_gpus_label}= {sec / 3600:.1f} h"
