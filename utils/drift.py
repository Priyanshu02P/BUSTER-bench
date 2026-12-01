"""
Prediction-drift metrics for the precision ladder (1.1a).

F1 can stay flat while individual predictions change (errors cancel), so every precision arm is also compared with the
fp16 reference at the level of single predictions:

  * mention agreement   typed exact (start, end, label) items of two runs on the same documents. Per document:
                        both / relabel / only_ref / only_other  ->  agreement = both / (both + relabel + only_ref + only_other)
  * token agreement     (encoder only) share of words whose arg-max BIO tag is unchanged, and mean KL(ref || other) per word
  * chunk agreement     (LLM only) share of chunks whose raw output is string-identical / parses to the same set of (text, label)

Every per-document array has one row per document, so the SAME bootstrap index matrix as in stats.py gives paired CIs.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .config import ROLES
from .data import Mention
from .prompts import parse_format_a

MENTION_COLS = ("both", "relabel", "only_ref", "only_other")


def mention_agreement_arrays(ref: Mapping[str, Sequence[Mention]], other: Mapping[str, Sequence[Mention]],
                             doc_ids: Sequence[str]) -> np.ndarray:
    """(docs, 4) counts: identical (span,label) | same span but different label | span only in ref | span only in other."""
    out = np.zeros((len(doc_ids), 4))
    for i, d in enumerate(doc_ids):
        a = {(m.start, m.end): m.label for m in ref.get(d, [])}
        b = {(m.start, m.end): m.label for m in other.get(d, [])}
        both = sum(1 for k, v in a.items() if k in b and b[k] == v)
        relabel = sum(1 for k, v in a.items() if k in b and b[k] != v)
        out[i] = (both, relabel, len(a) - both - relabel, len(b) - both - relabel)
    return out


def ratio_stat(arr: np.ndarray, idx: np.ndarray | None, num: Sequence[int], den: Sequence[int]):
    """sum(num cols) / sum(den cols) on the original documents (point) and on each bootstrap replicate (B,)."""
    def f(a):
        n, d = a[..., list(num)].sum(-1), a[..., list(den)].sum(-1)
        return np.divide(n, d, out=np.full(np.shape(n), np.nan), where=np.asarray(d) > 0)
    point = float(f(arr.sum(axis=0)))
    if idx is None:
        return point, None
    boot = np.empty(idx.shape[0])
    for s in range(0, idx.shape[0], 100):
        boot[s:s + 100] = f(arr[idx[s:s + 100]].sum(axis=1))
    return point, boot


def agreement(arr: np.ndarray, idx: np.ndarray | None = None):
    """mention agreement = both / (all four). Returns (point, lo, hi); lo/hi are NaN when idx is None."""
    p, b = ratio_stat(arr, idx, [0], [0, 1, 2, 3])
    return (p, np.nan, np.nan) if b is None else (p, float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975)))


def drift_diff(arr_a: np.ndarray, arr_b: np.ndarray, idx: np.ndarray):
    """Paired bootstrap of  drift(A) - drift(B)  with drift = 1 - agreement (>0: A moved MORE than B). -> (point, lo, hi)."""
    pa, ba = ratio_stat(arr_a, idx, [0], [0, 1, 2, 3]); pb, bb = ratio_stat(arr_b, idx, [0], [0, 1, 2, 3])
    d = (1 - ba) - (1 - bb)
    return (1 - pa) - (1 - pb), float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))


def error_kinds(arr: np.ndarray) -> dict:
    """How the disagreement is made up (counts): relabelled / lost (only in ref) / gained (only in other)."""
    t = arr.sum(axis=0)
    return {"same": int(t[0]), "relabelled": int(t[1]), "lost": int(t[2]), "gained": int(t[3])}


# ----------------------------- encoder: word-level --------------------------------------------------------------
def token_drift_arrays(probs_ref: Mapping[str, np.ndarray], probs_other: Mapping[str, np.ndarray],
                       doc_ids: Sequence[str]) -> np.ndarray:
    """(docs, 3): n_words | n_words with the same arg-max tag | summed KL(ref || other) in nats."""
    out = np.zeros((len(doc_ids), 3)); eps = 1e-8
    for i, d in enumerate(doc_ids):
        p, q = probs_ref[d].astype(np.float64), probs_other[d].astype(np.float64)
        kl = (p * (np.log(p + eps) - np.log(q + eps))).sum(1)
        out[i] = (len(p), int((p.argmax(1) == q.argmax(1)).sum()), float(kl.sum()))
    return out


def token_summary(arr: np.ndarray, idx: np.ndarray | None = None) -> dict:
    pa, ba = ratio_stat(arr, idx, [1], [0]); pk, bk = ratio_stat(arr, idx, [2], [0])
    r = {"tag_agreement": pa, "mean_kl_nats": pk}
    if ba is not None:
        r.update({"tag_agreement_lo": float(np.nanquantile(ba, .025)), "tag_agreement_hi": float(np.nanquantile(ba, .975))})
    return r


# ----------------------------- LLM: chunk-level -----------------------------------------------------------------
def _raw(ws, run_id: str) -> dict[str, str]:
    p = Path(ws.runs) / run_id / "raw_outputs.jsonl"
    out = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if not r.get("skipped"):
            out[r["key"]] = r["text"]
    return out


def chunk_agreement(ws, ref_id: str, other_id: str, keys: Sequence[str] | None = None) -> dict:
    """Share of chunks (same document::chunk key) where the two runs produced the identical raw string / the same parsed answer set.
    ``keys`` restricts the comparison (e.g. to the chunks of the 100-document sample, when a run also covers more)."""
    a, b = _raw(ws, ref_id), _raw(ws, other_id)
    ks = [k for k in (keys if keys is not None else a) if k in a and k in b]
    same_str = same_set = 0
    for k in ks:
        same_str += a[k] == b[k]
        pa, _ = parse_format_a(a[k]); pb, _ = parse_format_a(b[k])
        same_set += (pa is None and pb is None) or (pa is not None and pb is not None and set(pa) == set(pb))
    n = max(1, len(ks))
    return {"n_chunks": len(ks), "identical_output": same_str / n, "same_answer_set": same_set / n}


# ----------------------------- DRY RUN only ---------------------------------------------------------------------
def simulate_degraded(preds: Mapping[str, Sequence[Mention]], doc_ids: Sequence[str], eps: float, seed: int = 0) -> dict:
    """DRY RUN stand-in for a quantised model: drop a share ``eps`` of mentions and re-label a share ``eps``/2 of the rest.
    Says nothing about real quantisation; it only exercises the tables, figures and the verdict logic."""
    rng = random.Random(seed); out = {}
    for d in doc_ids:
        keep = []
        for m in preds.get(d, []):
            if rng.random() < eps: continue
            if rng.random() < eps / 2:
                m = Mention(m.start, m.end, m.text, rng.choice([r for r in ROLES if r != m.label]), m.confidence, m.source_stage)
            keep.append(m)
        out[d] = keep
    return out
