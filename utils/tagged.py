"""
FORMAT C - inline tags (hypothesis 1.2, the LoRA-tuned LLM).

WHY A NEW FORMAT.  1.4 showed that Format A (``[{"text", "label"}]`` + string expansion) caps ANY LLM, even a perfect one, at
typed F1 0.483, because the gold labels are NOT on every occurrence of a string. A LoRA model that is trained to emit Format A
would inherit that cap and the comparison with RoBERTa would be rigged against the LLM. Format C is mention-level: the model
COPIES the chunk and wraps each annotated mention in role tags, so position is implicit and no propagation exists:

    ... agreed to buy <BUY> Acme Corp </BUY> , a unit of <SELL> Beta Inc. </SELL> , for $ 5 million ...

Tags are separate whitespace-delimited tokens (the BUSTER text is already ``" ".join(tokens)``), so the output has exactly the
chunk's words plus tag tokens. ``parse_tagged`` recovers token spans; if the model dropped or changed a word, the output is aligned
back to the chunk with difflib so offsets stay correct. Training targets are rendered from the gold labels the same way.

1.4 found that a mention-level format did NOT help a FEW-SHOT LLM once spans must be detected (-3.5 points). Here the format
is learned from 2,270 documents, which is a different question; do not extrapolate either result to the other.
"""
from __future__ import annotations

import difflib
import json
import random
import re
import time
from bisect import bisect_left
from dataclasses import dataclass
from typing import Sequence

from .config import LLM, ROLES, ROLE_DEFINITIONS
from .data import Chunk, Doc, Mention, chunk_doc, mentions_in_chunk
from .llm import Backend, GenRequest, GenResult
from . import runs as R

ROLE_TAG = {"BUYING_COMPANY": "BUY", "SELLING_COMPANY": "SELL", "ACQUIRED_COMPANY": "ACQ",
            "LEGAL_CONSULTING_COMPANY": "LEGAL", "GENERIC_CONSULTING_COMPANY": "ADV", "ANNUAL_REVENUES": "REV"}
TAG_ROLE = {v: k for k, v in ROLE_TAG.items()}
assert set(ROLE_TAG) == set(ROLES)
_TAG_RE = re.compile(r"(</?(?:" + "|".join(TAG_ROLE) + r")>)")
SYSTEM = "You are a precise information-extraction engine."
LOW_COVERAGE = 0.80          # a chunk whose output reproduces < 80% of the chunk's words is counted as a parse failure (truncation / rewrite)


# --------------------------------------------------------------------------- #
# prompt and target
# --------------------------------------------------------------------------- #
def instruction_c() -> str:
    legend = "\n".join(f"<{ROLE_TAG[r]}> ... </{ROLE_TAG[r]}>  {r}: {ROLE_DEFINITIONS[r]}" for r in ROLES)
    return ("Copy the text below word for word, and wrap every mention that plays one of these roles in M&A deal tags "
            "(each tag is its own word, separated by spaces):\n" + legend + "\n"
            "Change nothing else. Do not add, drop or reorder words.\n")


def build_prompt_c(chunk_text: str) -> list[dict]:
    """The SAME prompt is used for training and inference (no few-shot examples: the model has been fine-tuned)."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": instruction_c() + f"\nText:\n{chunk_text}\nTagged text:\n"}]


def chunk_gold_spans(doc: Doc, chunk: Chunk) -> list[tuple[int, int, str]]:
    """Gold mentions fully inside ``chunk`` as (first_word, last_word_exclusive, role) in CHUNK-LOCAL word indices."""
    starts = [a for a, _ in doc.token_spans]
    out = []
    for m in mentions_in_chunk(doc.mentions, chunk):
        a = bisect_left(starts, m.start)
        b = a
        while b < len(doc.token_spans) and doc.token_spans[b][1] <= m.end:
            b += 1
        if b > a:
            out.append((a - chunk.tok_start, b - chunk.tok_start, m.label))
    return sorted(out)


def render_tagged(words: Sequence[str], spans: Sequence[tuple[int, int, str]]) -> str:
    opens, closes = {}, {}
    for a, b, lab in spans:
        opens.setdefault(a, []).append(lab); closes.setdefault(b, []).append(lab)
    out = []
    for i in range(len(words) + 1):
        out += [f"</{ROLE_TAG[l]}>" for l in closes.get(i, [])]
        if i < len(words):
            out += [f"<{ROLE_TAG[l]}>" for l in opens.get(i, [])]
            out.append(words[i])
    return " ".join(out)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
@dataclass
class Parsed:
    spans: list[tuple[int, int, str]]     # (first_word, last_exclusive, role) in the CHUNK's word indices
    malformed: int                        # unmatched / nested / empty tags
    unaligned: int                        # well-formed spans whose words could not be located in the chunk
    coverage: float                       # share of the chunk's words that the output reproduces (1.0 = exact copy)
    exact_copy: bool


def parse_tagged(raw: str, words: Sequence[str]) -> Parsed:
    plain: list[str] = []
    raw_spans, malformed, cur = [], 0, None
    for part in _TAG_RE.split(raw):
        if _TAG_RE.fullmatch(part):
            closing, role = part.startswith("</"), TAG_ROLE[part.strip("</>")]
            if not closing:
                malformed += cur is not None              # an open tag while another is open: the earlier one is dropped
                cur = (len(plain), role)
            elif cur is not None and cur[1] == role and len(plain) > cur[0]:
                raw_spans.append((cur[0], len(plain), role)); cur = None
            else:
                malformed += 1                            # stray / mismatched / empty
                if cur is not None and cur[1] == role:
                    cur = None
        else:
            plain.extend(part.split())
    malformed += cur is not None                          # unclosed at the end (typically a truncated generation)
    words = list(words)
    if plain == words:
        return Parsed(raw_spans, malformed, 0, 1.0, True)
    p2w, matched = {}, 0
    for i, j, n in difflib.SequenceMatcher(None, words, plain, autojunk=False).get_matching_blocks():
        for k in range(n):
            p2w[j + k] = i + k
        matched += n
    spans, unaligned = [], 0
    for pa, pb, role in raw_spans:
        if pa in p2w and (pb - 1) in p2w and p2w[pb - 1] >= p2w[pa]:
            spans.append((p2w[pa], p2w[pb - 1] + 1, role))
        else:
            unaligned += 1
    return Parsed(spans, malformed, unaligned, matched / max(1, len(words)), False)


def spans_to_mentions(doc: Doc, chunk: Chunk, spans: Sequence[tuple[int, int, str]], source: str = "lora_C") -> list[Mention]:
    out = []
    for a, b, role in spans:
        ta, tb = chunk.tok_start + a, chunk.tok_start + b - 1
        if 0 <= ta <= tb < doc.n_tokens:
            s, e = doc.token_spans[ta][0], doc.token_spans[tb][1]
            out.append(Mention(s, e, doc.text[s:e], role, None, source))
    return out


def aggregate_chunks(per_chunk: Sequence[tuple[Chunk, Sequence[Mention]]]) -> list[Mention]:
    """Merge the predictions of overlapping chunks. A mention seen in two chunks keeps the prediction of the chunk in which it is
    most central (it has the most context there); different spans that overlap are resolved the same way, greedily."""
    best: dict[tuple[int, int], tuple[float, Mention]] = {}
    for c, ms in per_chunk:
        for m in ms:
            sc = R._central_score(c, m)
            if (m.start, m.end) not in best or sc > best[(m.start, m.end)][0]:
                best[(m.start, m.end)] = (sc, m)
    chosen: list[Mention] = []
    for _, m in sorted(best.values(), key=lambda t: -t[0]):
        if not any(m.start < c.end and m.end > c.start for c in chosen):
            chosen.append(m)
    return sorted(chosen, key=lambda m: (m.start, m.end))


# --------------------------------------------------------------------------- #
# training data
# --------------------------------------------------------------------------- #
def build_sft_examples(docs: Sequence[Doc], size: int = LLM.chunk_size, overlap: int = LLM.chunk_overlap,
                       neg_keep: float = 1.0, seed: int = 13) -> list[dict]:
    """One example per 500/100 chunk (the chunking the LLM is evaluated with). ``neg_keep`` < 1 keeps that share of chunks that
    contain NO gold mention (a training-time saving knob; inference still sees every chunk, so keep it at 1.0 unless you must)."""
    rng, out = random.Random(seed), []
    for d in docs:
        for c in chunk_doc(d, size, overlap):
            gold = chunk_gold_spans(d, c)
            if not gold and neg_keep < 1.0 and rng.random() > neg_keep:
                continue
            out.append({"key": c.key, "messages": build_prompt_c(c.text), "target": render_tagged(c.text.split(" "), gold), "n_gold": len(gold)})
    return out


def write_jsonl(path, rows: Sequence[dict]) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")


# --------------------------------------------------------------------------- #
# extraction pipeline (same caching / resume / schema as runs.run_llm_extraction)
# --------------------------------------------------------------------------- #
def run_tagged_extraction(ws, run_id: str, backend: Backend, docs: Sequence[Doc], block_docs: int = 20,
                          extra_meta: dict | None = None, overwrite: bool = False, progress: bool = True,
                          chunk_size: int = LLM.chunk_size, overlap: int = LLM.chunk_overlap) -> tuple[dict, dict]:
    if R.run_exists(ws, run_id) and not overwrite:
        _, m0 = R.load_run(ws, run_id)
        if {d.doc_id for d in docs} <= set(m0["doc_ids_covered"]):
            print(f"[{run_id}] already complete - loading")
            return R.load_run(ws, run_id)
    raw_path = R.run_dir(ws, run_id) / "raw_outputs.jsonl"
    cache: dict[str, dict] = {}
    if raw_path.exists() and not overwrite:
        for line in raw_path.read_text().splitlines():
            r = json.loads(line); cache[r["key"]] = r
    resumed = bool(cache)
    t0 = time.time()
    chunks = {d.doc_id: chunk_doc(d, chunk_size, overlap) for d in docs}
    it = range(0, len(docs), block_docs)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc=run_id, total=(len(docs) + block_docs - 1) // block_docs)
    for s in it:
        reqs, keys = [], []
        for d in docs[s:s + block_docs]:
            for c in chunks[d.doc_id]:
                if c.key in cache:
                    continue
                words = c.text.split(" ")
                reqs.append(GenRequest(build_prompt_c(c.text), {"format": "C", "words": words, "gold_spans": chunk_gold_spans(d, c)}))
                keys.append(c.key)
        if reqs:
            outs = backend.generate(reqs)
            with raw_path.open("a") as fh:
                for k, o in zip(keys, outs):
                    rec = {"key": k, "text": o.text, "n_in": o.n_in, "n_out": o.n_out, "shots_kept": None}
                    cache[k] = rec; fh.write(json.dumps(rec) + "\n")
    # ---- parse + aggregate (cheap; always recomputed from the raw outputs) ----------------------------
    preds, n_calls, tok_in, tok_out, malformed, unaligned, low_cov, covs = {}, 0, 0, 0, 0, 0, 0, []
    for d in docs:
        per_chunk = []
        for c in chunks[d.doc_id]:
            rec = cache[c.key]; n_calls += 1; tok_in += rec["n_in"]; tok_out += rec["n_out"]
            p = parse_tagged(rec["text"], c.text.split(" "))
            malformed += p.malformed; unaligned += p.unaligned; covs.append(p.coverage); low_cov += p.coverage < LOW_COVERAGE
            per_chunk.append((c, spans_to_mentions(d, c, p.spans)))
        preds[d.doc_id] = aggregate_chunks(per_chunk)
    meta = {"format": "C", "n_shots": 0, "n_chunks_called": n_calls, "parse_failures": low_cov,
            "parse_failure_rate": low_cov / max(1, n_calls), "invalid_items": malformed, "unaligned_spans": unaligned,
            "mean_coverage": float(sum(covs) / max(1, len(covs))), "tokens_in": tok_in, "tokens_out": tok_out,
            "wall_clock_s": time.time() - t0, "resumed": resumed, "shots_kept_hist": {}, "serving": backend.describe(), **(extra_meta or {})}
    R.save_run(ws, run_id, preds, meta, [d.doc_id for d in docs])
    return preds, meta


# --------------------------------------------------------------------------- #
# DRY RUN back-end
# --------------------------------------------------------------------------- #
class MockTaggedBackend(Backend):
    """NO MODEL. Re-renders the gold spans handed in ``GenRequest.meta`` with dropped spans, wrong roles, invented spans and
    occasional truncation, so the parser / aligner / aggregator are exercised. Plumbing only."""
    name = "mock-tagged"

    def __init__(self, skill: float = 0.8, seed: int = 0):
        self.skill, self.seed = skill, seed

    def describe(self): return {"backend": self.name, "model": f"MOCK(skill={self.skill})", "decoding": "n/a (synthetic)"}

    def generate(self, reqs):
        import hashlib
        res = []
        for r in reqs:
            rng = random.Random(int(hashlib.sha256((r.messages[-1]["content"] + str(self.seed)).encode()).hexdigest()[:12], 16))
            words, gold = r.meta["words"], r.meta["gold_spans"]
            spans = []
            for a, b, lab in gold:
                if rng.random() < 0.5 * (1 - self.skill) + 0.02:
                    continue
                if rng.random() < 0.25 * (1 - self.skill):
                    lab = rng.choice([x for x in ROLES if x != lab])
                spans.append((a, b, lab))
            for _ in range(int(rng.expovariate(1 / max(0.05, 2 * (1 - self.skill) + 0.05)))):
                a = rng.randrange(0, max(1, len(words) - 2))
                if not any(a < sb and a + 2 > sa for sa, sb, _ in spans):
                    spans.append((a, a + 2, rng.choice(ROLES)))
            text = render_tagged(words, sorted(spans))
            if rng.random() < 0.04 * (1 - self.skill):
                text = text[: len(text) // 2]                           # truncated generation
            elif rng.random() < 0.10 * (1 - self.skill) and len(words) > 5:
                text = text.replace(" " + words[3] + " ", " ", 1)       # the model drops a word -> exercises the aligner
            res.append(GenResult(text, len(r.messages[-1]["content"]) // 4, len(text) // 3))
        return res
