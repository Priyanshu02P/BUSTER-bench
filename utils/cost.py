"""
Cost model for hypotheses 1.3 (serving) and 1.2 (LoRA): dollars per 1,000 documents, cost ratios, break-even volume.

DEFINITIONS (state them in every write-up; they are the whole content of the "554x" claim)
-----------------------------------------------------------------------------------------
* ``gpu_seconds_per_doc``  = wall-clock seconds per document x number of GPUs ALLOCATED to the run. A naive model-parallel run
  keeps both GPUs allocated although one computes at a time, so it is billed for both. Model-LOAD time is reported separately
  (it is paid once per service start, not per document).
* ``cost per 1,000 docs``  = gpu_seconds_per_doc x 1000 / 3600 x price per GPU-hour.
* ``ratio``                = cost(LLM arm) / cost(encoder inference) per 1,000 documents. When both run on the same GPU type the
  price cancels, so the ratio depends on HARDWARE USE, not on the price list. The price only matters for absolute dollars, the
  break-even volume and the "encoder on CPU" scenario.
* ``break-even volume``    = documents N at which a model with a fixed cost (training, annotation) and a low per-document cost
  becomes cheaper than a model with no fixed cost: N* = fixed / (marginal_llm - marginal_encoder).

PRICES ARE ASSUMPTIONS ("suggested", not measured): check current T4 / CPU prices of the provider you would deploy on, edit the
dict below BEFORE the run and log the change in the pre-registration.
The paper's 554x was computed with the paper's own timing set-up; confirm its definition (per document? per 1,000? GPU or wall
time? which hardware?) and set ``PAPER_RATIO`` / ``PAPER_RATIO_DEFINITION`` accordingly.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

PRICE_USD_PER_GPU_HOUR = {"spot (low)": 0.20, "on-demand (mid)": 0.50, "managed (high)": 1.00}    # (suggested) one T4
PRICE_USD_PER_VCPU_HOUR = {"spot (low)": 0.015, "on-demand (mid)": 0.04, "managed (high)": 0.08}   # (suggested) for the CPU scenario
PAPER_RATIO = 554.0                                    # (paper) cost ratio LLM / encoder that H2 reports
PAPER_RATIO_DEFINITION = "UNVERIFIED - copy the paper's definition here"
TEN_X = 10.0                                           # H2's own threshold: "stays above 10x"


@dataclass
class Measurement:
    """What one serving arm cost, in resource terms (no prices)."""
    arm: str
    kind: str                       # "llm" | "encoder_gpu" | "encoder_cpu"
    n_docs: int
    wall_s: float                   # processing time of all n_docs, model already loaded
    n_units: int                    # GPUs (llm, encoder_gpu) or vCPUs (encoder_cpu) allocated
    load_s: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def unit_seconds_per_doc(self) -> float:
        return self.wall_s * self.n_units / max(1, self.n_docs)

    @property
    def sec_per_doc_wall(self) -> float:
        return self.wall_s / max(1, self.n_docs)

    def to_row(self) -> dict:
        d = asdict(self); d.pop("extra"); d["unit_seconds_per_doc"] = self.unit_seconds_per_doc
        return d


# --------------------------------------------------------------------------- #
# prices -> dollars
# --------------------------------------------------------------------------- #
def usd_per_1000(m: Measurement, scenario: str) -> float:
    price = (PRICE_USD_PER_VCPU_HOUR if m.kind == "encoder_cpu" else PRICE_USD_PER_GPU_HOUR)[scenario]
    return m.unit_seconds_per_doc * 1000 / 3600 * price


def cost_table(llm_arms: Mapping[str, Measurement], encoder: Mapping[str, Measurement]) -> pd.DataFrame:
    """One row per (arm, price scenario): $ per 1,000 documents, and for every LLM arm the ratio to every encoder variant."""
    rows = []
    for sc in PRICE_USD_PER_GPU_HOUR:
        enc_cost = {k: usd_per_1000(v, sc) for k, v in encoder.items()}
        for name, m in {**llm_arms, **encoder}.items():
            c = usd_per_1000(m, sc)
            row = {"scenario": sc, "arm": name, "kind": m.kind, "sec/doc (wall)": m.sec_per_doc_wall,
                   "unit-s/doc": m.unit_seconds_per_doc, "$ / 1000 docs": c}
            if m.kind == "llm":
                for k, ec in enc_cost.items():
                    row[f"x {k}"] = c / ec if ec > 0 else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


# Cost uncertainty: batched serving has no per-document wall time (documents are processed together), so a document bootstrap of
# cost is not defined. Uncertainty is the spread over REPEATED runs of the same arm.
def spread(values: Sequence[float]) -> dict:
    v = np.asarray(list(values), float)
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "rel_range": float((v.max() - v.min()) / v.mean()) if v.size > 1 and v.mean() else 0.0}


# --------------------------------------------------------------------------- #
# break-even
# --------------------------------------------------------------------------- #
def encoder_fixed_cost(train_seconds: float, train_gpus: int, scenario: str, annotation_usd_per_doc: float = 0.0,
                       n_train_docs: int = 2270) -> float:
    """Dollars paid once before the encoder can serve: GPU training + (optionally) annotation of the training documents.
    5.1a trained with ``train_gpus`` T4s in ``train_seconds`` of wall-clock (about 1,750 s for 2,270 documents)."""
    return train_seconds * train_gpus / 3600 * PRICE_USD_PER_GPU_HOUR[scenario] + annotation_usd_per_doc * n_train_docs


def break_even_docs(fixed_usd: float, marginal_cheap_per_doc: float, marginal_dear_per_doc: float) -> float:
    """N* where  fixed + cheap*N = dear*N.  inf if the 'dear' model is not dearer per document."""
    d = marginal_dear_per_doc - marginal_cheap_per_doc
    return float("inf") if d <= 0 else fixed_usd / d


def break_even_table(llm_arms: Mapping[str, Measurement], enc: Measurement, train_seconds: float, train_gpus: int,
                     annotation_usd_per_doc: Sequence[float] = (0.0, 1.0, 5.0, 20.0)) -> pd.DataFrame:
    rows = []
    for sc in PRICE_USD_PER_GPU_HOUR:
        for ann in annotation_usd_per_doc:
            fixed = encoder_fixed_cost(train_seconds, train_gpus, sc, ann)
            for name, m in llm_arms.items():
                rows.append({"scenario": sc, "annotation $/doc": ann, "arm": name, "encoder fixed $": fixed,
                             "break-even docs": break_even_docs(fixed, usd_per_1000(enc, sc) / 1000, usd_per_1000(m, sc) / 1000)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# decision rule of hypothesis 1.3
# --------------------------------------------------------------------------- #
def verdict_13(r0: float, r1_lo: float, r1_hi: float, factor: float = TEN_X, floor: float = TEN_X) -> dict:
    """H1.3: batched + prefix-cached serving shrinks the LLM/encoder cost ratio by at least ``factor`` (10x) and the ratio stays above ``floor`` (10x).

    r0              ratio of the BASELINE arm (unbatched HF, as in 5.1b) to the encoder, one measurement.
    r1_lo, r1_hi    ratio of the best quality-preserving optimised arm: its FASTEST and SLOWEST repeat. Both ends are used so that
                    a verdict never rests on a lucky or unlucky timing run:
        shrink  = r0 / r1           passes only if even the slowest repeat shrinks it by >= factor, fails only if even the fastest does not
        floor   = r1 > floor        passes only if even the fastest repeat is above, fails only if even the slowest is at or below
    Overall: SUPPORTED (both pass) | NOT SUPPORTED (either fails) | UNDECIDED."""
    shrink_lo, shrink_hi = r0 / r1_hi, r0 / r1_lo
    c1 = "pass" if shrink_lo >= factor else "fail" if shrink_hi < factor else "undecided"
    c2 = "pass" if r1_lo > floor else "fail" if r1_hi <= floor else "undecided"
    overall = "SUPPORTED" if (c1, c2) == ("pass", "pass") else "NOT SUPPORTED" if "fail" in (c1, c2) else "UNDECIDED"
    return {"verdict": overall, "shrink_ge_10x": c1, "stays_above_10x": c2, "shrink_range": [shrink_lo, shrink_hi],
            "ratio_after_range": [r1_lo, r1_hi], "ratio_before": r0}


# --------------------------------------------------------------------------- #
# reading a finished run
# --------------------------------------------------------------------------- #
def gpus_allocated(meta: dict, default: int = 2) -> int:
    """GPUs held by a run. Prefers an explicit ``n_gpus`` written by the notebook, then the serving description."""
    if meta.get("n_gpus"):
        return int(meta["n_gpus"])
    sv = meta.get("serving") or {}
    if sv.get("n_replicas"):
        return int(sv["n_replicas"])
    if sv.get("tensor_parallel"):
        return int(sv["tensor_parallel"])
    if "model_parallel" in str(sv.get("placement", "")):
        return max(len(sv.get("devices_used") or []), default)
    return default


def measurement_from_meta(meta: dict, arm: str, kind: str = "llm", n_units: int | None = None, notes: str = "") -> Measurement:
    sv = meta.get("serving") or {}
    return Measurement(arm=arm, kind=kind, n_docs=len(meta["doc_ids_covered"]), wall_s=float(meta["wall_clock_s"]),
                       n_units=n_units or gpus_allocated(meta), load_s=meta.get("load_s"),
                       tokens_in=meta.get("tokens_in"), tokens_out=meta.get("tokens_out"), notes=notes,
                       extra={"strategy": sv.get("strategy_used") or sv.get("placement"), "backend": sv.get("backend"),
                              "prefix_caching": sv.get("prefix_caching"), "cached_share": sv.get("cached_share"),
                              "batch_size": sv.get("batch_size"), "resumed": meta.get("resumed")})


def measurement_from_run(ws, run_id: str, arm: str, **kw) -> Measurement:
    return measurement_from_meta(json.loads((Path(ws.runs) / run_id / "meta.json").read_text()), arm, **kw)


# --------------------------------------------------------------------------- #
# encoder inference timing (weights do not change the time, so an untrained head is fine)
# --------------------------------------------------------------------------- #
def time_roberta_inference(docs, device: str = "cuda", batch_windows: int = 32, repeats: int = 3, warmup_docs: int = 8,
                           model_name: str = "roberta-base", checkpoint: str | None = None, n_threads: int | None = None) -> Measurement:
    """Wall-clock to tag ``docs`` with RoBERTa-base using the SAME windowing as the 5.1a predictions (512 / 128), tokenisation
    included, one device, batched, fp16 autocast on GPU / fp32 on CPU. Weights are random unless ``checkpoint`` is given: the
    time does not depend on them. Returns the MEDIAN of ``repeats`` passes (n_units = 1 GPU, or the CPU thread count)."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from .config import EncoderConfig
    from .encoder import BIO_LABELS, L2I, _collate, _encode_doc_windows

    cfg = EncoderConfig(model_name=model_name)
    cpu = device == "cpu"
    if cpu and n_threads:
        torch.set_num_threads(n_threads)
    tok = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    t_load = time.time()
    model = AutoModelForTokenClassification.from_pretrained(checkpoint or model_name, num_labels=len(BIO_LABELS),
                                                            id2label=dict(enumerate(BIO_LABELS)), label2id=L2I).to(device).eval()
    load_s = time.time() - t_load

    def one_pass(ds):
        n_win = 0
        for d in ds:
            wins = _encode_doc_windows(tok, d, cfg, False); n_win += len(wins)
            for s in range(0, len(wins), batch_windows):
                ids, mask, _ = _collate(wins[s:s + batch_windows], tok.pad_token_id)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=not cpu):
                    model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu()
        if not cpu:
            torch.cuda.synchronize()
        return n_win

    one_pass(docs[:warmup_docs])                                       # CUDA / kernel warm-up, excluded
    times, n_win = [], 0
    for _ in range(repeats):
        t0 = time.time(); n_win = one_pass(docs); times.append(time.time() - t0)
    units = (n_threads or torch.get_num_threads()) if cpu else 1
    model = None
    if not cpu:
        torch.cuda.empty_cache()
    return Measurement(arm=f"RoBERTa-base ({'CPU' if cpu else 'GPU'})", kind="encoder_cpu" if cpu else "encoder_gpu",
                       n_docs=len(docs), wall_s=float(np.median(times)), n_units=units, load_s=load_s,
                       extra={"windows": n_win, "passes_s": times, "batch_windows": batch_windows, "random_weights": checkpoint is None})
