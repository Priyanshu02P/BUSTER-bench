"""
LLM back-ends. All share one interface so notebooks are identical for real and dry runs.

    backend.generate(list[GenRequest]) -> list[GenResult]

* HFBackend    transformers, greedy decoding, optional 4-bit (bitsandbytes). Simple, slow.
* VLLMBackend  vLLM with prefix caching (the few-shot prefix is computed once). Use it for the full test fold.
* MockBackend  NO MODEL. Simulates an extractor of a given 'skill' from the gold labels it is handed in
               ``GenRequest.meta``. For DRY RUNS ONLY – it validates the plumbing, it says nothing about LLMs.

Greedy decoding has no sampling noise, but batched GPU inference can still change outputs slightly;
the serving set-up is therefore recorded with every run (``Backend.describe``).
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field

from .config import ModelSpec, ROLES, LLM


@dataclass
class GenRequest:
    messages: list[dict]
    meta: dict = field(default_factory=dict)      # used only by MockBackend (gold hints)


@dataclass
class GenResult:
    text: str
    n_in: int
    n_out: int


class Backend:
    name = "base"
    def generate(self, reqs: list[GenRequest]) -> list[GenResult]: raise NotImplementedError
    def describe(self) -> dict: return {"backend": self.name}
    def close(self) -> None: pass


# --------------------------------------------------------------------------- #
# Hugging Face transformers
# --------------------------------------------------------------------------- #
def resolve_dtype(dtype: str = "auto") -> str:
    """'auto' -> bfloat16 on Ampere+ (compute capability >= 8), float16 otherwise.

    T4s (Turing, sm_75) have no native bf16: it is emulated, slow, and some kernels refuse it. fp16 is the right
    16-bit format there. The chosen dtype is stored in every meta.json, so a run is never ambiguous about it.
    """
    if dtype != "auto":
        return dtype
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return "bfloat16"
    return "float16"


def balanced_max_memory(reserve_gib: float = 2.0) -> dict[int, str]:
    """Per-GPU weight budget = total VRAM minus ``reserve_gib`` kept free for KV cache and activations."""
    import torch
    out = {}
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory / 2**30
        out[i] = f"{max(1.0, total - reserve_gib):.1f}GiB"
    return out


class HFBackend(Backend):
    """transformers, greedy decoding, optional bitsandbytes NF4.

    Placement (pick one):
      * ``device="cuda:1"``  -> the whole model on ONE GPU (used by the data-parallel replicas).
      * ``device=None``      -> MODEL PARALLEL: layers are split over all visible GPUs (``device_map="balanced"``).
                                This is naive pipeline parallelism: it gives CAPACITY (a model that does not fit on one GPU),
                                not speed - only one GPU computes at any moment.
    """
    name = "hf-transformers"

    def __init__(self, spec: ModelSpec, batch_size: int | None = None, max_new_tokens: int = LLM.max_new_tokens,
                 dtype: str = "auto", device: str | None = None, device_map: str = "balanced",
                 max_memory: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.dtype = resolve_dtype(dtype)
        self.spec, self.max_new_tokens = spec, max_new_tokens
        self.batch_size = batch_size or getattr(spec, "batch_size", 4)
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if device is not None:
            kw = {"device_map": {"": device}}
            self.placement = f"single:{device}"
        else:
            kw = {"device_map": device_map, "max_memory": max_memory or balanced_max_memory()}
            self.placement = f"model_parallel:{device_map}"
        if spec.quant4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, self.dtype))
        else:
            kw["torch_dtype"] = getattr(torch, self.dtype)
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kw).eval()
        self._torch = torch

    oom_retries = 0

    def describe(self):
        rev = getattr(self.model.config, "_commit_hash", None)
        dm = getattr(self.model, "hf_device_map", None) or {}
        peak = [round(self._torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(self._torch.cuda.device_count())]
        return {"backend": self.name, "model": self.spec.hf_id, "revision": rev, "quantised_4bit": self.spec.quant4,
                "dtype": self.dtype, "placement": self.placement, "devices_used": sorted({str(v) for v in dm.values()}),
                "batch_size": self.batch_size, "oom_backoffs": self.oom_retries, "peak_alloc_gib_per_visible_gpu": peak,
                "max_new_tokens": self.max_new_tokens, "decoding": "greedy"}

    def _run_batch(self, texts, ids):
        torch = self._torch
        enc = self.tok([texts[i] for i in ids], return_tensors="pt", padding=True).to(self.model.device)
        try:
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            res = []
            for row in range(len(ids)):
                toks = new[row]
                res.append(GenResult(self.tok.decode(toks, skip_special_tokens=True), int(enc["attention_mask"][row].sum()),
                                     int((toks != self.tok.pad_token_id).sum())))
            return res
        finally:
            del enc
            gc.collect(); torch.cuda.empty_cache()

    def _run_batch_safe(self, texts, ids):
        """Same outputs as _run_batch, but on CUDA OOM the batch is halved (down to one prompt) instead of crashing.
        Greedy decoding => the split changes only padding, not the algorithm. The retry happens OUTSIDE the except block,
        because a live exception keeps the failed tensors (and their VRAM) alive through its traceback."""
        torch = self._torch
        try:
            return self._run_batch(texts, ids)
        except torch.cuda.OutOfMemoryError:
            oom = True
        gc.collect(); torch.cuda.empty_cache()
        self.oom_retries += 1
        if len(ids) == 1:
            n_tok = len(self.tok(texts[ids[0]]).input_ids)
            raise RuntimeError(f"CUDA OOM on a SINGLE prompt of {n_tok} tokens with {self.spec.key} "
                               f"({'4-bit' if self.spec.quant4 else self.dtype}, {self.placement}). Options: lower max_new_tokens, "
                               f"lower reserve in max_memory, use a smaller model / 4-bit, or CPU-offload.")
        h = len(ids) // 2
        return self._run_batch_safe(texts, ids[:h]) + self._run_batch_safe(texts, ids[h:])

    def generate(self, reqs):
        texts = [self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True) for r in reqs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))           # length-sort: less padding
        out: list[GenResult | None] = [None] * len(texts)
        for s in range(0, len(order), self.batch_size):
            ids = order[s:s + self.batch_size]
            for i, r in zip(ids, self._run_batch_safe(texts, ids)):
                out[i] = r
        return out

    def close(self):
        """Release the weights. Safe to call twice. Call it in a finally-block and drop your own reference afterwards."""
        torch = self._torch
        self.model = None; self.tok = None
        for _ in range(2):
            gc.collect()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.ipc_collect()


# --------------------------------------------------------------------------- #
# Data parallel: one full replica per GPU, each in its OWN PROCESS (no GIL contention)
# --------------------------------------------------------------------------- #
def split_balanced(reqs: list[GenRequest], n: int) -> list[list[int]]:
    """Greedy longest-first assignment of request indices to ``n`` shards so every GPU gets a similar token load."""
    size = lambda i: sum(len(m["content"]) for m in reqs[i].messages)
    load, shards = [0] * n, [[] for _ in range(n)]
    for i in sorted(range(len(reqs)), key=size, reverse=True):
        k = load.index(min(load))
        shards[k].append(i); load[k] += size(i)
    return shards


def _dp_worker(spec, gpu: int, kw: dict, in_q, out_q, factory: str | None = None):
    """Process body: pin to one physical GPU, load a replica, then serve ('gen', reqs) messages until None."""
    import os, traceback
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)            # must happen before the first CUDA call
    try:
        if factory:                                          # test hook: "module:function"
            import importlib
            mod, fn = factory.split(":"); be = getattr(importlib.import_module(mod), fn)(spec, gpu, kw)
        else:
            be = HFBackend(spec, device="cuda:0", **kw)
        out_q.put(("ready", be.describe()))
        while True:
            msg = in_q.get()
            if msg is None:
                break
            out_q.put(("ok", be.generate(msg)))
        be.close()
    except BaseException:
        out_q.put(("err", traceback.format_exc()))


class HFDataParallelBackend(Backend):
    """Data parallelism for models that fit on ONE GPU (the 3B): N independent replicas, each handles a slice of
    the requests, results are merged back in the original order. Throughput is ~N x a single GPU.

    Each replica is a separate process (spawn), so two Python-side generate() loops do not fight over the GIL.
    Greedy outputs can differ very slightly from a single-GPU run because batch composition (padding) differs;
    the strategy is recorded in meta.json.
    """
    name = "hf-transformers-data-parallel"

    def __init__(self, spec: ModelSpec, n_gpus: int | None = None, _factory: str | None = None, **kw):
        import multiprocessing as mp
        if n_gpus is None:
            import torch
            n_gpus = torch.cuda.device_count()
        n = n_gpus
        if n < 1:
            raise RuntimeError("data parallel needs at least one CUDA device")
        self.spec, self.n, self._ctx = spec, n, mp.get_context("spawn")
        self.in_qs = [self._ctx.Queue() for _ in range(n)]
        self.out_qs = [self._ctx.Queue() for _ in range(n)]
        self.procs = [self._ctx.Process(target=_dp_worker, args=(spec, g, kw, self.in_qs[g], self.out_qs[g], _factory), daemon=True)
                      for g in range(n)]
        for p in self.procs:
            p.start()
        self.replica_info = [self._recv(g)[1] for g in range(n)]           # blocks until every replica has loaded

    def _recv(self, g: int):
        import queue
        while True:
            try:
                kind, payload = self.out_qs[g].get(timeout=5)
            except queue.Empty:
                if not self.procs[g].is_alive():
                    raise RuntimeError(f"data-parallel worker {g} died without a message (OOM-killed? check RAM/VRAM)")
                continue
            if kind == "err":
                raise RuntimeError(f"data-parallel worker {g} failed:\n{payload}")
            return kind, payload

    def describe(self):
        d = dict(self.replica_info[0])
        d.update({"backend": self.name, "placement": f"data_parallel:{self.n}x", "n_replicas": self.n})
        return d

    def generate(self, reqs):
        shards = split_balanced(reqs, self.n)
        for g, idx in enumerate(shards):
            self.in_qs[g].put([reqs[i] for i in idx])
        out: list[GenResult | None] = [None] * len(reqs)
        for g, idx in enumerate(shards):
            _, res = self._recv(g)
            for i, r in zip(idx, res):
                out[i] = r
        return out

    def close(self):
        for q in self.in_qs:
            q.put(None)
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


# --------------------------------------------------------------------------- #
# vLLM (recommended for full-fold runs and for 1.3 cost measurements)
# --------------------------------------------------------------------------- #
class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, spec: ModelSpec, max_new_tokens: int = LLM.max_new_tokens, gpu_mem_util: float = 0.90,
                 tensor_parallel: int = 1, max_model_len: int = 32768, dtype: str = "half"):
        from vllm import LLM as _LLM, SamplingParams
        from transformers import AutoTokenizer
        self.spec, self.max_new_tokens = spec, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id)
        kw = dict(model=spec.hf_id, enable_prefix_caching=True, gpu_memory_utilization=gpu_mem_util,
                  tensor_parallel_size=tensor_parallel, max_model_len=max_model_len, dtype=dtype)
        if spec.quant4:
            kw["quantization"] = "bitsandbytes"
        self.llm = _LLM(**kw)
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def describe(self):
        return {"backend": self.name, "model": self.spec.hf_id, "quantised_4bit": self.spec.quant4,
                "prefix_caching": True, "max_new_tokens": self.max_new_tokens, "decoding": "greedy"}

    def generate(self, reqs):
        prompts = [self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True) for r in reqs]
        outs = self.llm.generate(prompts, self.sp)
        return [GenResult(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids)) for o in outs]

    def close(self):
        import torch
        del self.llm; gc.collect(); torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Mock back-end for DRY RUNS
# --------------------------------------------------------------------------- #
class MockBackend(Backend):
    """Simulates an LLM of quality ``skill`` in [0, 1] from the gold hints in ``GenRequest.meta``.

    Failure modes copied on purpose: dropped entities (recall), wrong roles, invented entities (precision),
    malformed JSON (parse failures). Everything is seeded by the prompt hash => deterministic.
    """
    name = "mock"

    def __init__(self, skill: float = 0.6, seed: int = 0, label: str = "mock"):
        self.skill, self.seed, self.label = skill, seed, label

    def describe(self):
        return {"backend": self.name, "model": f"MOCK(skill={self.skill})", "decoding": "n/a (synthetic)"}

    def _rng(self, req):
        h = hashlib.sha256((req.messages[-1]["content"] + str(self.seed) + str(self.skill)).encode()).hexdigest()
        return random.Random(int(h[:12], 16))

    def generate(self, reqs):
        res = []
        for r in reqs:
            rng, m = self._rng(r), r.meta
            k = m.get('n_shots', 5)
            s = self.skill * (0.55 + 0.45 * (1 - math.exp(-k / 3.0)))      # mock: more shots help, saturating
            p_drop, p_wrong = 0.55 * (1 - s) + 0.04, 0.30 * (1 - s) + 0.02
            p_fail, n_spur = 0.10 * (1 - s), 2.5 * (1 - s) + 0.2
            if rng.random() < p_fail:
                text = '[{"text": "Acme' + " " * rng.randrange(0, 3)       # truncated JSON
            elif m["format"] == "A":
                out, seen = [], set()
                for t, lab in m["gold_pairs"]:
                    if rng.random() < p_drop or (t, lab) in seen:
                        continue
                    seen.add((t, lab))
                    if rng.random() < p_wrong:
                        lab = rng.choice([x for x in ROLES if x != lab])
                    out.append({"text": t, "label": lab})
                for _ in range(int(rng.expovariate(1 / max(n_spur, 1e-6)))):
                    out.append({"text": rng.choice(["Reuters", "Nasdaq", "The Board", "Shares", "Analysts"]),
                                "label": rng.choice(ROLES)})
                text = json.dumps(out)
            else:
                out = []
                for i, lab in enumerate(m["cand_labels"], 1):
                    if rng.random() < p_wrong * 0.6:           # classification-only errors are rarer
                        lab = rng.choice([x for x in ROLES if x != lab])
                    out.append({"id": i, "label": lab})
                text = json.dumps(out)
            n_in = len(r.messages[-1]["content"]) // 4
            res.append(GenResult(text, n_in, len(text) // 3))
        return res


def make_backend(spec: ModelSpec, dry_run: bool, engine: str = "hf", mock_skill: float | None = None, **kw) -> Backend:
    """Factory. ``spec.parallel`` decides the multi-GPU strategy (HF engine):
        'data'  -> HFDataParallelBackend  (one replica per GPU; the model must fit on one GPU)
        'model' -> HFBackend, layers split over all GPUs (device_map='balanced')
    In dry-run mode the model size controls the mock skill so size trends are visible."""
    if dry_run:
        skill = mock_skill if mock_skill is not None else min(0.95, 0.25 + 0.55 * math.log2(spec.params_b / 2) / 4)
        return MockBackend(skill=skill, label=spec.key)
    if engine == "vllm":
        import torch
        if spec.parallel == "model":
            kw.setdefault("tensor_parallel", torch.cuda.device_count())
        return VLLMBackend(spec, **kw)
    if spec.parallel == "data":
        return HFDataParallelBackend(spec, **kw)
    return HFBackend(spec, **kw)


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu (torch not installed)"
