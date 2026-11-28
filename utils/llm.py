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
class HFBackend(Backend):
    name = "hf-transformers"

    def __init__(self, spec: ModelSpec, batch_size: int = 4, max_new_tokens: int = LLM.max_new_tokens,
                 dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.spec, self.batch_size, self.max_new_tokens = spec, batch_size, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"device_map": "auto"}
        if spec.quant4:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        else:
            kw["torch_dtype"] = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kw).eval()
        self._torch = torch

    def describe(self):
        rev = getattr(self.model.config, "_commit_hash", None)
        return {"backend": self.name, "model": self.spec.hf_id, "revision": rev, "quantised_4bit": self.spec.quant4,
                "batch_size": self.batch_size, "max_new_tokens": self.max_new_tokens, "decoding": "greedy"}

    def generate(self, reqs):
        torch = self._torch
        texts = [self.tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True) for r in reqs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))           # length-sort: less padding
        out: list[GenResult | None] = [None] * len(texts)
        for s in range(0, len(order), self.batch_size):
            ids = order[s:s + self.batch_size]
            enc = self.tok([texts[i] for i in ids], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for row, i in enumerate(ids):
                toks = new[row]
                n_out = int((toks != self.tok.pad_token_id).sum())
                out[i] = GenResult(self.tok.decode(toks, skip_special_tokens=True),
                                   int(enc["attention_mask"][row].sum()), n_out)
        return out

    def close(self):
        import torch
        del self.model; gc.collect(); torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# vLLM (recommended for full-fold runs and for 1.3 cost measurements)
# --------------------------------------------------------------------------- #
class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, spec: ModelSpec, max_new_tokens: int = LLM.max_new_tokens, gpu_mem_util: float = 0.90,
                 tensor_parallel: int = 1, max_model_len: int = 32768):
        from vllm import LLM as _LLM, SamplingParams
        from transformers import AutoTokenizer
        self.spec, self.max_new_tokens = spec, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id)
        kw = dict(model=spec.hf_id, enable_prefix_caching=True, gpu_memory_utilization=gpu_mem_util,
                  tensor_parallel_size=tensor_parallel, max_model_len=max_model_len)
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
    """Factory. In dry-run mode the model size controls the mock skill so size trends are visible."""
    if dry_run:
        skill = mock_skill if mock_skill is not None else min(0.95, 0.25 + 0.55 * math.log2(spec.params_b / 2) / 4)
        return MockBackend(skill=skill, label=spec.key)
    return VLLMBackend(spec, **kw) if engine == "vllm" else HFBackend(spec, **kw)


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu (torch not installed)"
