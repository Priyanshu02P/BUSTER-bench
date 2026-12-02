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
    shots_kept: int | None = None      # few-shot examples actually present in the prompt (None = no input cap applied)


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


def bnb_config(precision: str, compute_dtype, cpu_offload: bool = False):
    """bitsandbytes config for the 1.1a precision ladder. ``precision`` in {"int8", "nf4", "fp4"}.
    int8 = LLM.int8() (outlier columns > threshold 6.0 stay fp16); nf4/fp4 = 4-bit, no double quantisation, fp16 compute on T4."""
    from transformers import BitsAndBytesConfig
    if precision == "int8":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_enable_fp32_cpu_offload=bool(cpu_offload))
    if precision in ("nf4", "fp4"):
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=precision, bnb_4bit_compute_dtype=compute_dtype,
                                  bnb_4bit_use_double_quant=False, llm_int8_enable_fp32_cpu_offload=bool(cpu_offload))
    raise ValueError(f"not a bitsandbytes precision: {precision!r}")


def count_quantised_linear(model) -> dict:
    """How many nn.Linear-like layers bitsandbytes actually replaced (the rest, e.g. the output head, stays 16-bit)."""
    q = tot = 0
    for m in model.modules():
        n = type(m).__name__
        if n in ("Linear4bit", "Linear8bitLt"): q += 1; tot += 1
        elif n == "Linear": tot += 1
    return {"linear_quantised": q, "linear_total": tot}


_OOM_MARKERS = ("out of memory", "cuda oom", "outofmemory", "cublas_status_alloc_failed", "cuda error: out of memory",
                "died without a message", "oom-killed", "cannot allocate memory")


def is_oom(e: BaseException | str) -> bool:
    """True for CUDA/host out-of-memory style failures (also when wrapped in another exception's text).

    Matches the message ``HFBackend._run_batch_safe`` raises for a single prompt that does not fit ("CUDA OOM on a SINGLE prompt"),
    which the earlier "out of memory"-only test MISSED (the 5.1b 10-shot failure was most likely this), and a data-parallel worker
    that died without a message (the kernel's host-RAM OOM killer). Accepts an exception or its text."""
    if isinstance(e, str):
        return any(m in e.lower() for m in _OOM_MARKERS)
    return any(m in f"{type(e).__name__} {e}".lower() for m in _OOM_MARKERS) or type(e).__name__ in ("OutOfMemoryError", "MemoryError")


_EX, _REAL = "### Example ", "### Now the real input"


def fit_messages(messages: list[dict], count_tokens, max_tokens: int | None) -> tuple[list[dict], int | None]:
    """Cap the prompt length WITHOUT cutting text mid-way: whole few-shot examples are dropped from the END of the
    example list until the prompt fits. Always kept: system message, instructions, the first examples (the greedy
    label-coverage order puts the most informative ones first) and the real chunk. If it still does not fit with zero
    examples, the prompt is sent as is (the OOM back-off then decides). Returns (messages, examples_kept).
    Without a cap nothing is dropped and ``examples_kept`` is the number of examples present in the prompt (it was ``None`` before
    5.1b; the value is stored per chunk in raw_outputs.jsonl and summarised in meta.json -> shots_kept_hist).
    ``count_tokens(messages) -> int`` must count the chat-templated prompt."""
    user = messages[-1]["content"]
    if _REAL not in user:
        return messages, None
    pre, real = user.split(_REAL, 1)
    parts = pre.split(_EX)                       # [instructions, ex1, ex2, ...]
    head, exs = parts[0], parts[1:]
    n = len(exs)
    if not max_tokens:
        return messages, n                       # uncapped: nothing is dropped, but the count is still recorded (5.1b checks it)
    while True:
        cand = messages[:-1] + [{**messages[-1], "content": head + "".join(_EX + e for e in exs[:n]) + _REAL + real}]
        if n == 0 or count_tokens(cand) <= max_tokens:
            return cand, n
        n -= 1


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

    def __init__(self, spec: ModelSpec, batch_size: int | None = None, max_new_tokens: int | None = None,
                 dtype: str = "auto", device: str | None = None, device_map: str = "balanced",
                 max_memory: dict | None = None, max_input_tokens: int | None = None,
                 cpu_offload: bool = False, cpu_mem_gib: float = 24.0, offload_reserve_gib: float = 5.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.dtype = resolve_dtype(dtype)
        self.spec = spec
        self.max_new_tokens = max_new_tokens or getattr(spec, "max_new_tokens", None) or LLM.max_new_tokens
        self.max_input_tokens = max_input_tokens or getattr(spec, "max_input_tokens", None)
        self.cpu_offload = cpu_offload
        self.batch_size = batch_size or getattr(spec, "batch_size", 4)
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if device is not None:
            kw = {"device_map": {"": device}}
            self.placement = f"single:{device}"
        elif cpu_offload:
            # Last resort: leave extra VRAM for activations and let accelerate spill layers that do not fit to CPU RAM.
            # Much slower (weights cross PCIe at every forward pass). UNTESTED on Kaggle T4 x2.
            mm = balanced_max_memory(offload_reserve_gib); mm["cpu"] = f"{cpu_mem_gib:.0f}GiB"
            kw = {"device_map": "auto", "max_memory": mm}
            self.placement = "model_parallel+cpu_offload"
        else:
            kw = {"device_map": device_map, "max_memory": max_memory or balanced_max_memory()}
            self.placement = f"model_parallel:{device_map}"
        self.precision = spec.effective_precision
        if spec.precision is None:
            # legacy path (1.1): exactly what 1.1 ran, so old runs stay reproducible
            if spec.quant4:
                kw["quantization_config"] = bnb_config("nf4", getattr(torch, self.dtype), bool(cpu_offload))
            else:
                kw["torch_dtype"] = getattr(torch, self.dtype)
        else:
            # 1.1a path: the non-quantised parts (embeddings, norms, lm_head) are set to the same 16-bit dtype in EVERY arm
            kw["torch_dtype"] = getattr(torch, self.dtype)
            if self.precision in ("int8", "nf4", "fp4"):
                kw["quantization_config"] = bnb_config(self.precision, getattr(torch, self.dtype), bool(cpu_offload))
            elif self.precision != "fp16":
                raise ValueError(f"unsupported LLM precision {self.precision!r} (fp16, int8, nf4, fp4)")
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kw).eval()
        self._torch = torch

    oom_retries = 0
    n_prompts = n_capped = 0           # prompts seen / prompts that lost at least one few-shot example to the input cap

    def describe(self):
        rev = getattr(self.model.config, "_commit_hash", None)
        dm = getattr(self.model, "hf_device_map", None) or {}
        peak = [round(self._torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(self._torch.cuda.device_count())]
        try: foot = round(self.model.get_memory_footprint() / 2**30, 3)
        except Exception: foot = None
        try: nq = count_quantised_linear(self.model)
        except Exception: nq = {}
        return {"backend": self.name, "model": self.spec.hf_id, "revision": rev, "quantised_4bit": self.spec.quant4,
                "precision": self.precision, "memory_footprint_gib": foot, **nq,
                "dtype": self.dtype, "placement": self.placement, "devices_used": sorted({str(v) for v in dm.values()}),
                "batch_size": self.batch_size, "oom_backoffs": self.oom_retries, "peak_alloc_gib_per_visible_gpu": peak,
                "max_new_tokens": self.max_new_tokens, "max_input_tokens": self.max_input_tokens,
                "cpu_offload": self.cpu_offload, "decoding": "greedy"}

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
                               f"({'4-bit' if self.spec.quant4 else self.dtype}, {self.placement}). Options: lower max_new_tokens or "
                               f"max_input_tokens, raise the VRAM reserve, use 4-bit, or CPU-offload.")
        h = len(ids) // 2
        return self._run_batch_safe(texts, ids[:h]) + self._run_batch_safe(texts, ids[h:])

    def _count(self, messages) -> int:
        return len(self.tok(self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)).input_ids)

    def generate(self, reqs):
        fitted = [fit_messages(r.messages, self._count, self.max_input_tokens) for r in reqs]
        kept = [k for _, k in fitted]
        self.n_prompts += len(reqs)
        self.n_capped += sum(1 for r, (m, k) in zip(reqs, fitted) if k is not None and m[-1]["content"] != r.messages[-1]["content"])
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m, _ in fitted]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))           # length-sort: less padding
        out: list[GenResult | None] = [None] * len(texts)
        for s in range(0, len(order), self.batch_size):
            ids = order[s:s + self.batch_size]
            for i, r in zip(ids, self._run_batch_safe(texts, ids)):
                r.shots_kept = kept[i]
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

    def __init__(self, spec: ModelSpec, n_gpus: int | None = None, _factory: str | None = None, serial_load: bool = True, **kw):
        """``serial_load=True`` (default): replica g+1 is started only after replica g reported ready. Loading both replicas at the
        same time doubles the peak HOST-RAM use (two copies of the shards in flight; Kaggle has ~29 GB), makes both read the same
        cache files at once, and was a suspect for 'worker died without a message'. It costs one extra model-load time (~1 min for
        a 3B once the weights are cached). ``serial_load=False`` restores the old start-all-then-wait behaviour."""
        import multiprocessing as mp
        if n_gpus is None:
            import torch
            n_gpus = torch.cuda.device_count()
        n = n_gpus
        if n < 1:
            raise RuntimeError("data parallel needs at least one CUDA device")
        self.spec, self.n, self._ctx, self.serial_load = spec, n, mp.get_context("spawn"), serial_load
        self.in_qs = [self._ctx.Queue() for _ in range(n)]
        self.out_qs = [self._ctx.Queue() for _ in range(n)]
        self.procs = [self._ctx.Process(target=_dp_worker, args=(spec, g, kw, self.in_qs[g], self.out_qs[g], _factory), daemon=True)
                      for g in range(n)]
        self.replica_info: list[dict] = []
        try:
            if serial_load:
                for g in range(n):
                    self.procs[g].start()
                    self.replica_info.append(self._recv(g)[1])             # replica g is fully loaded before g+1 starts
            else:
                for p in self.procs:
                    p.start()
                self.replica_info = [self._recv(g)[1] for g in range(n)]   # blocks until every replica has loaded
        except BaseException:
            self.close()                                                   # do not leave half-loaded replicas holding VRAM
            raise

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
        d.update({"backend": self.name, "placement": f"data_parallel:{self.n}x", "n_replicas": self.n, "serial_load": self.serial_load})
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
        for q, p in zip(self.in_qs, self.procs):
            if p.is_alive():
                try: q.put(None)
                except Exception: pass
        for p in self.procs:
            if p.pid is None:                                              # never started
                continue
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


# --------------------------------------------------------------------------- #
# vLLM (recommended for full-fold runs and for 1.3 cost measurements)
# --------------------------------------------------------------------------- #
class VLLMBackend(Backend):
    """vLLM engine. ``prefix_caching`` is a switch because 1.3 measures its effect. T4 notes: fp16 only (``dtype="half"``), no
    FlashAttention-2 (vLLM falls back to another attention backend; UNTESTED on Kaggle T4 x2 for the vLLM version you install -
    check ``describe()`` and the first-batch timing before trusting a long run)."""
    name = "vllm"

    def __init__(self, spec: ModelSpec, max_new_tokens: int | None = None, gpu_mem_util: float = 0.90,
                 tensor_parallel: int = 1, max_model_len: int = 16384, dtype: str = "half", prefix_caching: bool = True,
                 enforce_eager: bool = False, max_num_seqs: int | None = None, quantization: str | None = None):
        from vllm import LLM as _LLM, SamplingParams
        from transformers import AutoTokenizer
        max_new_tokens = max_new_tokens or getattr(spec, "max_new_tokens", None) or LLM.max_new_tokens
        self.spec, self.max_new_tokens, self.prefix_caching = spec, max_new_tokens, prefix_caching
        self.tensor_parallel, self.max_model_len, self.gpu_mem_util = tensor_parallel, max_model_len, gpu_mem_util
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id)
        kw = dict(model=spec.hf_id, enable_prefix_caching=prefix_caching, gpu_memory_utilization=gpu_mem_util,
                  tensor_parallel_size=tensor_parallel, max_model_len=max_model_len, dtype=dtype, enforce_eager=enforce_eager)
        if max_num_seqs:
            kw["max_num_seqs"] = max_num_seqs
        if quantization:
            kw["quantization"] = quantization
        elif spec.quant4:
            kw["quantization"] = "bitsandbytes"
        self.llm = _LLM(**kw)
        self.sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        self.n_prompts = self.cached_tokens = self.prompt_tokens = 0

    def describe(self):
        return {"backend": self.name, "model": self.spec.hf_id, "quantised_4bit": self.spec.quant4,
                "prefix_caching": self.prefix_caching, "tensor_parallel": self.tensor_parallel, "max_model_len": self.max_model_len,
                "gpu_mem_util": self.gpu_mem_util, "max_new_tokens": self.max_new_tokens, "decoding": "greedy",
                "prompts_seen": self.n_prompts, "prompt_tokens_seen": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_tokens,        # 0 when the vLLM version does not report it (then: unknown, not zero)
                "cached_share": (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens and self.cached_tokens else None}

    def generate(self, reqs):
        prompts = [self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True) for r in reqs]
        outs = self.llm.generate(prompts, self.sp)
        res = []
        for r, o in zip(reqs, outs):
            self.n_prompts += 1; self.prompt_tokens += len(o.prompt_token_ids)
            self.cached_tokens += int(getattr(o, "num_cached_tokens", 0) or 0)
            res.append(GenResult(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids),
                                 shots_kept=fit_messages(r.messages, None, None)[1]))
        return res

    def close(self):
        import torch
        try:
            self.llm.llm_engine.engine_core.shutdown()          # V1 engine runs in a child process; ignore if the attribute is absent
        except Exception:
            pass
        self.llm = None; gc.collect(); torch.cuda.empty_cache()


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
