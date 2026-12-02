"""
LoRA training launcher for hypothesis 1.2 (the worker is ``lora_worker.py``).

    cfg = LoraTrainConfig()                                   # Qwen2.5-1.5B-Instruct, fp16 base, r=16, 2 epochs, effective batch 16
    info = train_lora(cfg, train_examples, val_examples, out_dir)         # strategy chain: DDP, then model-parallel
    merged = merge_adapter(cfg.base_hf_id, out_dir / "best", merged_dir)  # fp16 weights with the adapter folded in
    spec = merged_spec(merged, key="lora-qwen2.5-1.5b")                     # serve it with the same backends as every other model

FALLBACK (what you asked for: data parallel first, model parallel if CUDA OOM)
    1. DDP over both GPUs (ranks load serially), micro-batch 2
    2. DDP, micro-batch 1
    3. MODEL PARALLEL (one process, layers split over both GPUs), micro-batch 2, then 1
  Each step is tried only if the previous one ended with an out-of-memory signal (exit code 17, ``oom.json``, a killed process, or
  an out-of-memory message in the log). Any other failure stops with the log tail. Progress is checkpointed by the worker, and the
  EFFECTIVE batch is constant across steps, so a resumed run continues where the failed one stopped.
  Model-parallel is not faster (one GPU computes at a time): it is the capacity fallback.

QLoRA (``quant="nf4"``) trains on a 4-bit base; merging its adapter into the 16-bit base is NOT the model that was trained (small
mismatch). For the 1.5B the default ``quant="none"`` (fp16 base, about 3.1 GB per GPU) avoids that and is faster.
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
    base_hf_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    quant: str = "none"                  # "none" = fp16 base | "nf4" = QLoRA
    r: int = 16                          # (suggested) untuned
    alpha: int = 32
    dropout: float = 0.05
    epochs: int = 2                      # (suggested) the best-validation-loss adapter is kept, so a third epoch cannot hurt the choice
    lr: float = 1e-4                     # (suggested) conservative for fp16 on T4; 2e-4 is common for QLoRA
    effective_batch: int = 16            # (paper's encoder value, reused)
    micro_batch: int = 2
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
    cfg_path.write_text(json.dumps({**asdict(cfg), "base": cfg.base_hf_id, "out_dir": str(out)}, indent=1))
    if (out / "done.json").exists():
        print("[lora] done.json exists - nothing to train (delete the output folder to retrain)")
        return {**json.loads((out / "done.json").read_text()), "attempts": []}
    mbs = micro_batches or tuple(sorted({cfg.micro_batch, max(1, cfg.micro_batch // 2), 1}, reverse=True))
    plan = [(s, mb) for s in strategies for mb in mbs if (s == "model" or n_gpus >= 2) and cfg.effective_batch % ((n_gpus if s == "ddp" else 1) * mb) == 0]
    if not plan:
        raise TrainingError(f"no valid (strategy, micro-batch) for {n_gpus} GPU(s), effective batch {cfg.effective_batch}")
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false", **(extra_env or {})}
    attempts = []
    for strategy, mb in plan:
        (out / "oom.json").unlink(missing_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S"); logf = out / "logs" / f"{stamp}_{strategy}_mb{mb}.log"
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
        oom_file = out / "oom.json"
        if oom_file.exists():
            try:
                att["oom"] = json.loads(oom_file.read_text())
            except Exception as exc:
                att["oom"] = {"read_error": str(exc)}
        att["log_tail"] = text[-6000:]
        if rc == 0 and (out / "done.json").exists():
            att["outcome"] = "ok"; attempts.append(att)
            return {**json.loads((out / "done.json").read_text()), "attempts": attempts}
        att["outcome"] = "oom" if _is_oom_exit(rc, out, text) else "error"
        attempts.append(att)
        if att["outcome"] == "error":
            raise TrainingError(f"training failed (exit {rc}, {strategy}, micro-batch {mb}); not an out-of-memory signal. "
                                f"Attempt diagnostics: {json.dumps(att, indent=1)}")
        print(f"[lora] out of memory ({strategy}, micro-batch {mb}) -> next attempt (progress is checkpointed and resumes)")
    raise TrainingError("out of memory in every attempt; full causes and log tails:\n" + json.dumps(attempts, indent=1))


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
