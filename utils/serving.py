"""
Resilient serving for Kaggle "GPU T4 x 2" (2 x ~15 GiB, ~29 GiB host RAM).

The strategy chain, tried in this order and recorded in ``meta.json -> serving.attempts``:

    1. DATA PARALLEL   one full replica per GPU, replicas loaded ONE AFTER THE OTHER (serial load). ~2x the throughput.
    2. MODEL PARALLEL  weights split over both GPUs (HF ``device_map="balanced"`` / vLLM ``tensor_parallel_size=2``).
                       Half the weights per GPU = more room for activations, so a prompt that OOMs in (1) usually fits here.
                       It gives CAPACITY, not speed (naive pipeline in HF).

A failure at LOAD time or at GENERATE time that looks like an out-of-memory (CUDA OOM, "CUDA OOM on a SINGLE prompt", a worker
killed by the host-RAM OOM killer) moves the chain one step down and RETRIES THE SAME REQUESTS; any other error is raised
unchanged. Nothing is silently skipped: every attempt (strategy, phase, kind, full error text) is stored.

Why serial loading: two replicas that load at the same moment hold two sets of shards in host RAM, read the same cache files
concurrently, and (on a cold cache) both try to download the same weights. ``prefetch_weights`` downloads once in the parent,
``serial_load=True`` starts replica g+1 only after replica g is ready.

Nothing in this module needs a GPU to import; the GPU paths are UNTESTED on Kaggle (the fallback LOGIC is unit-tested with fake
back-ends, see test_serving.py).
"""
from __future__ import annotations

import gc
import json
import os
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .config import ModelSpec
from .llm import (Backend, GenRequest, GenResult, HFBackend, HFDataParallelBackend, VLLMBackend, is_oom, make_backend)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def prefetch_weights(hf_id: str) -> str | None:
    """Download (or find in the cache) the model files ONCE, in the parent process, before any replica starts.
    Local directories and offline sessions are returned untouched. Returns the local path, or None if it could not be resolved
    (the loaders then download as usual)."""
    if os.path.isdir(hf_id):
        return hf_id
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(hf_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.py"])
    except Exception as e:                                           # offline, gated, or hub hiccup: not fatal
        print(f"[serving] prefetch of {hf_id} skipped: {type(e).__name__}: {str(e)[:120]}")
        return None


def full_error_text(e: BaseException) -> str:
    """The WHOLE error, including a data-parallel worker's traceback. (The 5.1b notebook kept only the first line, which is
    why the cause of its 10-shot failure was lost.)"""
    return "".join(traceback.format_exception(type(e), e, e.__traceback__)) if e.__traceback__ else f"{type(e).__name__}: {e}"


def classify_failure(e: BaseException) -> str:
    """'oom' for any out-of-memory style failure (see llm.is_oom), else 'other'."""
    return "oom" if is_oom(f"{type(e).__name__} {e}") or is_oom(e) else "other"


# --------------------------------------------------------------------------- #
# vLLM data parallel = one engine per GPU, each in its own process
# --------------------------------------------------------------------------- #
def vllm_replica(spec: ModelSpec, gpu: int, kw: dict) -> Backend:
    """Process-side factory used by ``HFDataParallelBackend``'s worker hook (CUDA_VISIBLE_DEVICES is already set to ``gpu``)."""
    return VLLMBackend(spec, **kw)


class VLLMDataParallelBackend(HFDataParallelBackend):
    """N independent vLLM engines, one per GPU, loaded serially; requests are split by token load (``split_balanced``).
    Same queue protocol as the HF data-parallel backend, so ``describe()``/``close()``/error handling are shared."""
    name = "vllm-data-parallel"

    def __init__(self, spec: ModelSpec, n_gpus: int | None = None, serial_load: bool = True, **kw):
        super().__init__(spec, n_gpus=n_gpus, _factory=f"{__name__}:vllm_replica", serial_load=serial_load, **kw)

    def describe(self):
        d = super().describe()
        d["backend"] = self.name
        d["prefix_caching"] = self.replica_info[0].get("prefix_caching")
        return d


# --------------------------------------------------------------------------- #
# the resilient wrapper
# --------------------------------------------------------------------------- #
class ResilientBackend(Backend):
    """Drop-in ``Backend`` that owns the strategy chain.

        be = ResilientBackend(spec, dry_run=DRY_RUN, engine="hf", log_dir=ws.artifacts / "serving_logs")
        runs.run_llm_extraction(ws, rid, be, docs, ...)          # unchanged

    ``strategies``  default ("data", "model") for a spec whose ``parallel`` is "data", else ("model",). A single-GPU machine
                    runs one plain replica.
    ``backend_kw``  forwarded to the underlying backend (HF: batch_size, max_new_tokens, dtype, ...; vLLM: prefix_caching,
                    max_model_len, max_num_seqs, enforce_eager, ...).
    ``factory``     test hook ``(spec, strategy) -> Backend``; replaces the real construction.
    """
    name = "resilient"

    def __init__(self, spec: ModelSpec, dry_run: bool = False, engine: str = "hf", strategies: tuple[str, ...] | None = None,
                 serial_load: bool = True, backend_kw: dict | None = None, log_dir: str | Path | None = None,
                 factory: Callable[[ModelSpec, str], Backend] | None = None, prefetch: bool = True):
        self.spec, self.dry_run, self.engine = spec, dry_run, engine
        self.strategies = tuple(strategies or (("data", "model") if spec.parallel == "data" else ("model",)))
        if not self.strategies or any(s not in ("data", "model") for s in self.strategies):
            raise ValueError(f"strategies must be a non-empty subset of ('data','model'), got {self.strategies}")
        self.serial_load, self.backend_kw = serial_load, dict(backend_kw or {})
        self.log_dir = Path(log_dir) if log_dir else None
        self.factory, self.attempts, self._i, self._be, self.weights_path = factory, [], 0, None, None
        if prefetch and not dry_run and factory is None:
            self.weights_path = prefetch_weights(spec.hf_id)
        self._ensure()

    # ---- construction ------------------------------------------------------------------------------
    @property
    def strategy(self) -> str:
        return self.strategies[self._i]

    def _build(self, strategy: str) -> Backend:
        spec = replace(self.spec, parallel=strategy)
        if self.factory is not None:
            return self.factory(spec, strategy)
        if self.dry_run:
            return make_backend(spec, True)
        g, kw = n_gpus(), dict(self.backend_kw)
        if g < 1:
            raise RuntimeError("no CUDA device visible (Kaggle: Settings -> Accelerator -> GPU T4 x2)")
        if self.engine == "vllm":
            if strategy == "data" and g > 1:
                return VLLMDataParallelBackend(spec, n_gpus=g, serial_load=self.serial_load, **kw)
            return VLLMBackend(spec, tensor_parallel=(g if strategy == "model" else 1), **kw)
        if strategy == "data":
            if g > 1:
                return HFDataParallelBackend(spec, n_gpus=g, serial_load=self.serial_load, **kw)
            return HFBackend(spec, device="cuda:0", **kw)
        return HFBackend(spec, **kw)                                  # model parallel: device_map="balanced" over all GPUs

    def _ensure(self) -> None:
        """Make sure a back-end exists for the current strategy; on a load failure that looks like OOM, step down the chain."""
        while self._be is None:
            t0 = time.time()
            try:
                self._be = self._build(self.strategy)
                self.attempts.append({"strategy": self.strategy, "phase": "load", "ok": True, "seconds": round(time.time() - t0, 1)})
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                self._record_failure("load", e, time.time() - t0)

    def _record_failure(self, phase: str, e: BaseException, secs: float) -> None:
        kind, text = classify_failure(e), full_error_text(e)
        rec = {"strategy": self.strategy, "phase": phase, "ok": False, "kind": kind, "seconds": round(secs, 1),
               "head": (str(e).strip().splitlines() or [type(e).__name__])[0][:200]}
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            f = self.log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.strategy}_{phase}_{kind}.log"
            f.write_text(text); rec["log"] = str(f)
        self.attempts.append(rec)
        self._release()
        if kind != "oom":
            raise e
        if self._i + 1 >= len(self.strategies):
            raise RuntimeError(f"out of memory with every strategy {self.strategies}; attempts: {json.dumps(self.attempts, indent=1)}") from e
        print(f"[serving] {self.strategy} failed at {phase} with {kind} ({rec['head']}) -> falling back to '{self.strategies[self._i + 1]}'")
        self._i += 1

    def _release(self) -> None:
        be, self._be = self._be, None
        if be is not None:
            try: be.close()
            except Exception: pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---- Backend interface -------------------------------------------------------------------------
    def generate(self, reqs: list[GenRequest]) -> list[GenResult]:
        while True:
            self._ensure()
            t0 = time.time()
            try:
                return self._be.generate(reqs)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                self._record_failure("generate", e, time.time() - t0)          # re-raises unless OOM with a strategy left

    def describe(self) -> dict:
        d = dict(self._be.describe()) if self._be is not None else {}
        d.update({"strategy_used": self.strategy, "strategies_allowed": list(self.strategies), "attempts": self.attempts,
                  "serial_load": self.serial_load, "engine": self.engine})
        return d

    def close(self) -> None:
        self._release()
