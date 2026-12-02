"""
Run registry: prediction files (standard schema), run metadata, evaluation helpers and the LLM extraction pipeline.

Prediction file schema (workbook section 4), one CSV per run:
    run_id, document_id, start, end, text, label, confidence, source_stage
plus ``meta.json`` with config, seeds, model + revision, serving set-up, wall-clock, GPU, token counts.
Every run directory:  <workspace>/runs/<run_id>/{predictions.csv, meta.json, raw_outputs.jsonl (LLM runs)}
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import evaluator as ev
from .config import LLM, NONE_LABEL, config_dict
from .data import Chunk, Doc, Mention, chunk_doc, mentions_in_chunk
from .llm import Backend, GenRequest, gpu_name
from .prompts import (build_prefix, build_prompt_a, build_prompt_b, parse_format_a, parse_format_b, to_messages)
from .propagation import propagate
from .shots import ShotBank

PRED_COLUMNS = ["run_id", "document_id", "start", "end", "text", "label", "confidence", "source_stage"]


# --------------------------------------------------------------------------- #
# Reading / writing
# --------------------------------------------------------------------------- #
def run_dir(ws, run_id: str) -> Path:
    d = Path(ws.runs) / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_exists(ws, run_id: str) -> bool:
    d = Path(ws.runs) / run_id
    return (d / "predictions.csv").exists() and (d / "meta.json").exists()


def save_run(ws, run_id: str, preds: Mapping[str, Sequence[Mention]], meta: dict, doc_ids: Sequence[str]) -> None:
    rows = [(run_id, did, m.start, m.end, m.text, m.label, m.confidence, m.source_stage)
            for did, ms in preds.items() for m in ms]
    df = pd.DataFrame(rows, columns=PRED_COLUMNS)
    d = run_dir(ws, run_id)
    df.to_csv(d / "predictions.csv", index=False)
    meta = {**meta, "run_id": run_id, "evaluator_version": ev.EVALUATOR_VERSION, "gpu": gpu_name(),
            "doc_ids_covered": sorted(doc_ids), "n_predictions": len(df), "config": config_dict()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


def load_run(ws, run_id: str) -> tuple[dict[str, list[Mention]], dict]:
    d = Path(ws.runs) / run_id
    df = pd.read_csv(d / "predictions.csv", keep_default_na=False, dtype={"document_id": str})
    preds: dict[str, list[Mention]] = defaultdict(list)
    for r in df.itertuples(index=False):
        conf = None if r.confidence in ("", None) else float(r.confidence)
        preds[str(r.document_id)].append(Mention(int(r.start), int(r.end), r.text, r.label, conf,
                                                 r.source_stage or None))
    return dict(preds), json.loads((d / "meta.json").read_text())


def evaluate_run(ws, run_id: str, gold_docs: Sequence[Doc], protocol="exact", typed=True) -> ev.Score:
    """Score a saved run on ``gold_docs``; refuses to score documents the run never processed."""
    preds, meta = load_run(ws, run_id)
    missing = {d.doc_id for d in gold_docs} - set(meta["doc_ids_covered"])
    if missing:
        raise ValueError(f"{run_id} did not process {len(missing)} of the requested documents "
                         f"(e.g. {sorted(missing)[:3]}). Evaluate only on documents the run covers.")
    return ev.score(preds, gold_docs, protocol, typed)


# --------------------------------------------------------------------------- #
# Pre-registration helper (workbook section 4: commit BEFORE running)
# --------------------------------------------------------------------------- #
def write_prereg(ws, hid: str, hypothesis: str, systems: str, documents: str, metrics: str,
                 support_rule: str, extra: str = "") -> Path:
    p = Path(ws.prereg) / f"{hid}.md"
    if p.exists():
        print(f"pre-registration {p.name} already exists – NOT overwritten (it must be committed before the run).")
        return p
    p.write_text(f"# Pre-registration {hid}\n\n- **Hypothesis**: {hypothesis}\n- **Systems**: {systems}\n"
                 f"- **Documents**: {documents}\n- **Metrics**: {metrics}\n- **Support rule**: {support_rule}\n"
                 f"- **Evaluator version**: {ev.EVALUATOR_VERSION}\n\n{extra}\n\n"
                 f"> Commit this file to the repository BEFORE running the experiment.\n")
    print(f"wrote {p}")
    return p


# --------------------------------------------------------------------------- #
# LLM extraction pipeline
# --------------------------------------------------------------------------- #
def _central_score(chunk: Chunk, m: Mention) -> float:
    mid = (m.start + m.end) / 2
    return -abs(mid - (chunk.char_start + chunk.char_end) / 2)


def run_llm_extraction(ws, run_id: str, backend: Backend, docs: Sequence[Doc], fmt: str, bank: ShotBank,
                       n_shots: int, candidates: Mapping[str, Sequence[Mention]] | None = None,
                       block_docs: int = 20, extra_meta: dict | None = None, overwrite: bool = False,
                       progress: bool = True) -> tuple[dict[str, list[Mention]], dict]:
    """Run one few-shot configuration end-to-end and save it in the standard schema.

    fmt 'A'  chunk -> [{text,label}] -> string collapse + expansion (propagation.py)
    fmt 'B'  chunk with numbered ``candidates`` -> [{id,label}] -> mention-level labels (no propagation)

    Raw model outputs are appended to ``raw_outputs.jsonl`` per block, so an interrupted run resumes without
    re-generating finished chunks (key = document::chunk-index). A resumed run re-parses cached outputs.
    """
    if run_exists(ws, run_id) and not overwrite:
        # allow extension to more documents: only skip if all requested docs are covered
        _, m0 = load_run(ws, run_id)
        if {d.doc_id for d in docs} <= set(m0["doc_ids_covered"]):
            print(f"[{run_id}] already complete – loading")
            return load_run(ws, run_id)
    if fmt == "B" and candidates is None:
        raise ValueError("Format B needs candidate mentions (gold spans for the oracle test, or a stage-1 detector).")

    prefix = build_prefix(fmt, bank.shots(n_shots))
    raw_path = run_dir(ws, run_id) / "raw_outputs.jsonl"
    cache: dict[str, dict] = {}
    if raw_path.exists() and not overwrite:
        for line in raw_path.read_text().splitlines():
            r = json.loads(line); cache[r["key"]] = r
    resumed = bool(cache)             # True: part of the run came from an earlier session -> wall_clock_s covers only the rest (1.3 timing arms must not be resumed)

    t0 = time.time()
    chunks_by_doc = {d.doc_id: chunk_doc(d, LLM.chunk_size, LLM.chunk_overlap) for d in docs}
    n_fail = n_bad = n_calls = tok_in = tok_out = 0
    preds: dict[str, list[Mention]] = {}
    iterator = range(0, len(docs), block_docs)
    if progress:
        from tqdm.auto import tqdm
        iterator = tqdm(iterator, desc=run_id, total=(len(docs) + block_docs - 1) // block_docs)

    for s in iterator:
        block = docs[s:s + block_docs]
        reqs, keys, ctx = [], [], []
        for d in block:
            for c in chunks_by_doc[d.doc_id]:
                if c.key in cache:
                    continue
                if fmt == "A":
                    gold = mentions_in_chunk(d.mentions, c)
                    pairs = [(m.text, m.label) for m in sorted(gold, key=lambda x: x.start)]
                    prompt = build_prompt_a(prefix, c)
                    meta = {"format": "A", "n_shots": n_shots, "gold_pairs": list(dict.fromkeys(pairs))}
                else:
                    cands = sorted(mentions_in_chunk(candidates.get(d.doc_id, []), c), key=lambda m: m.start)
                    if not cands:
                        cache[c.key] = {"key": c.key, "text": "[]", "n_in": 0, "n_out": 0, "skipped": True}
                        continue
                    gold_lab = {(m.start, m.end): m.label for m in d.mentions}
                    prompt = build_prompt_b(prefix, c, cands)
                    meta = {"format": "B", "n_shots": n_shots, "cand_labels": [gold_lab.get((m.start, m.end), NONE_LABEL) for m in cands]}
                reqs.append(GenRequest(to_messages(prompt), meta)); keys.append(c.key)
        if reqs:
            outs = backend.generate(reqs)
            with raw_path.open("a") as fh:
                for k, o in zip(keys, outs):
                    rec = {"key": k, "text": o.text, "n_in": o.n_in, "n_out": o.n_out, "shots_kept": getattr(o, "shots_kept", None)}
                    cache[k] = rec; fh.write(json.dumps(rec) + "\n")

    # ---- parse + aggregate (cheap, always recomputed from raw outputs) -------------------------------
    for d in docs:
        if fmt == "A":
            votes: dict[str, Counter] = defaultdict(Counter)
            first_seen: dict[tuple, int] = {}
            for c in chunks_by_doc[d.doc_id]:
                rec = cache[c.key]; n_calls += 1; tok_in += rec["n_in"]; tok_out += rec["n_out"]
                pairs, bad = parse_format_a(rec["text"]); n_bad += bad
                if pairs is None:
                    n_fail += 1; continue
                for t, lab in pairs:
                    votes[t][lab] += 1
                    first_seen.setdefault((t, lab), c.idx)
            labels = {t: sorted(v, key=lambda l: (-v[l], first_seen[(t, l)]))[0] for t, v in votes.items()}
            preds[d.doc_id] = propagate(d.text, labels, "llm_A")
        else:
            best: dict[tuple[int, int], tuple[float, str]] = {}
            for c in chunks_by_doc[d.doc_id]:
                rec = cache[c.key]
                if rec.get("skipped"):
                    continue
                n_calls += 1; tok_in += rec["n_in"]; tok_out += rec["n_out"]
                cands = sorted(mentions_in_chunk(candidates.get(d.doc_id, []), c), key=lambda m: m.start)
                labs, bad = parse_format_b(rec["text"], len(cands)); n_bad += bad
                if labs is None:
                    n_fail += 1; continue
                for i, lab in labs.items():
                    m = cands[i - 1]
                    sc = _central_score(c, m)            # keep the label from the chunk where the mention is most central
                    if (m.start, m.end) not in best or sc > best[(m.start, m.end)][0]:
                        best[(m.start, m.end)] = (sc, lab)
            out = []
            for m in candidates.get(d.doc_id, []):
                lab = best.get((m.start, m.end), (0, None))[1]
                if lab and lab != NONE_LABEL:
                    out.append(Mention(m.start, m.end, m.text, lab, source_stage="llm_B"))
            preds[d.doc_id] = out

    meta = {"format": fmt, "n_shots": n_shots, "n_chunks_called": n_calls, "parse_failures": n_fail,
            "parse_failure_rate": n_fail / max(1, n_calls), "invalid_items": n_bad,
            "tokens_in": tok_in, "tokens_out": tok_out, "wall_clock_s": time.time() - t0, "resumed": resumed,
            "shots_kept_hist": dict(Counter(str(r.get("shots_kept")) for r in cache.values() if not r.get("skipped"))),
            "serving": backend.describe(), **(extra_meta or {})}
    save_run(ws, run_id, preds, meta, [d.doc_id for d in docs])
    return preds, meta


# --------------------------------------------------------------------------- #
# Shared naming so 1.1, 1.4 and 5.1 can reuse each other's runs
# --------------------------------------------------------------------------- #
def llm_run_id(model_key: str, fmt: str, shots: int, tag: str = "") -> str:
    return f"llm_{model_key}_fmt{fmt}_shots{shots}" + (f"_{tag}" if tag else "")


def roberta_run_id(size: int, seed: int) -> str:
    return f"roberta_n{size}_s{seed}"


def run_covers(ws, run_id: str, docs: Sequence[Doc]) -> bool:
    """True if a saved run already processed every document in ``docs`` (lets notebooks skip loading a big model)."""
    if not run_exists(ws, run_id):
        return False
    meta = json.loads((Path(ws.runs) / run_id / "meta.json").read_text())
    return {d.doc_id for d in docs} <= set(meta["doc_ids_covered"])


def raw_output_stats(ws, run_id: str) -> dict:
    """Per-chunk generation statistics of a finished LLM run, read from raw_outputs.jsonl (restricted to the run's own documents).

    * ``tokens_in_mean`` / ``tokens_out_mean``  prompt / generated tokens per chunk
    * ``share_at_cap``     share of chunks whose generation used the whole ``max_new_tokens`` budget (such an output is cut off, usually
                           unbalanced JSON, i.e. a parse failure and therefore a miss). NaN when the cap is unknown (mock back-end)
    * ``shots_kept_mean``  mean number of few-shot examples really in the prompt (NaN if the run did not record it)
    * ``shots_kept_hist``  the same as a histogram {"2": 221, ...} as stored in meta.json
    """
    d = Path(ws.runs) / run_id
    meta = json.loads((d / "meta.json").read_text())
    docs = set(meta.get("doc_ids_covered", []))
    recs = [json.loads(l) for l in (d / "raw_outputs.jsonl").read_text().splitlines() if l.strip()]
    recs = [r for r in recs if not r.get("skipped") and (not docs or r["key"].rsplit("::", 1)[0] in docs)]
    n_in = np.array([r["n_in"] for r in recs], float); n_out = np.array([r["n_out"] for r in recs], float)
    cap = (meta.get("serving") or {}).get("max_new_tokens") or meta.get("max_new_tokens")
    kept = [r["shots_kept"] for r in recs if r.get("shots_kept") is not None]
    return {"n_chunks": len(recs), "tokens_in_mean": float(n_in.mean()) if len(recs) else float("nan"),
            "tokens_out_mean": float(n_out.mean()) if len(recs) else float("nan"),
            "share_at_cap": float((n_out >= cap).mean()) if (cap and len(recs)) else float("nan"),
            "max_new_tokens": cap, "shots_kept_mean": float(np.mean(kept)) if kept else float("nan"),
            "shots_kept_hist": meta.get("shots_kept_hist")}
