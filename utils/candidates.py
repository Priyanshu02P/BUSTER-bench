"""
Candidate-mention providers for Format B (numbered candidates).

* oracle_candidates   gold spans of the document. Isolates *role assignment* from *span detection*.
                      ONLY valid for diagnostics; never use on the test fold for a system comparison (it leaks gold spans).
* gliner_candidates   REAL stage 1 (hypothesis 2.1): GLiNER with generic labels, low threshold for high recall.
* simulated_stage1    DRY RUN stand-in: most gold spans + capitalised distractors.
"""
from __future__ import annotations

import random
from typing import Sequence

from .data import Chunk, Doc, Mention, chunk_doc

CANDIDATE_LABEL = "CANDIDATE"


def oracle_candidates(docs: Sequence[Doc]) -> dict[str, list[Mention]]:
    return {d.doc_id: [Mention(m.start, m.end, m.text, CANDIDATE_LABEL, source_stage="oracle") for m in d.mentions] for d in docs}


def gliner_candidates(docs: Sequence[Doc], threshold: float = 0.3, size: int = 200, overlap: int = 40,
                      model_name: str = "urchade/gliner_large-v2.1",
                      labels: Sequence[str] = ("company", "annual revenue amount")) -> dict[str, list[Mention]]:
    """GLiNER truncates inputs at ~384 sub-words, hence the paper's 200/40 chunking for the detector.
    PICK ``threshold`` ON FOLD 4 (workbook 2.1) – never on the test fold."""
    from gliner import GLiNER
    model = GLiNER.from_pretrained(model_name)
    out: dict[str, list[Mention]] = {}
    for d in docs:
        seen, ms = set(), []
        for c in chunk_doc(d, size, overlap):
            for e in model.predict_entities(c.text, list(labels), threshold=threshold):
                a, b = c.char_start + e["start"], c.char_start + e["end"]
                if (a, b) not in seen:
                    seen.add((a, b)); ms.append(Mention(a, b, d.text[a:b], CANDIDATE_LABEL, float(e["score"]), "gliner"))
        out[d.doc_id] = sorted(ms, key=lambda m: m.start)
    return out


def simulated_stage1(docs: Sequence[Doc], recall: float = 0.93, distractors_per_doc: float = 6.0, seed: int = 0):
    """Dry-run only. Keeps ``recall`` of gold spans and adds capitalised, un-annotated tokens as false candidates."""
    rng = random.Random(seed); out = {}
    for d in docs:
        ms = [Mention(m.start, m.end, m.text, CANDIDATE_LABEL, source_stage="sim_stage1") for m in d.mentions if rng.random() < recall]
        gold_tok = {i for i, (a, b) in enumerate(d.token_spans) for m in d.mentions if a < m.end and b > m.start}
        pool = [i for i, t in enumerate(d.tokens) if t[:1].isupper() and i not in gold_tok and t.isalpha()]
        for i in rng.sample(pool, min(len(pool), int(rng.expovariate(1 / distractors_per_doc)) + 1)):
            a, b = d.token_spans[i]
            ms.append(Mention(a, b, d.text[a:b], CANDIDATE_LABEL, source_stage="sim_stage1"))
        out[d.doc_id] = sorted({(m.start, m.end): m for m in ms}.values(), key=lambda m: m.start)
    return out


def candidate_recall(cands: dict[str, Sequence[Mention]], docs: Sequence[Doc], relaxed: bool = False) -> float:
    """Share of gold mentions that appear among the candidates (exact span, or IoU>=0.5 if relaxed): the CEILING of stage 2."""
    hit = tot = 0
    for d in docs:
        cs = [(c.start, c.end) for c in cands.get(d.doc_id, [])]
        for g in d.mentions:
            tot += 1
            if (g.start, g.end) in cs: hit += 1
            elif relaxed and any(min(g.end, e) - max(g.start, s) > 0 and
                                 (min(g.end, e) - max(g.start, s)) / (max(g.end, e) - min(g.start, s)) >= 0.5 for s, e in cs): hit += 1
    return hit / max(1, tot)


def cached_candidates(path, docs: Sequence[Doc], builder) -> dict[str, list[Mention]]:
    """Compute candidates for the documents not yet in the JSON cache at ``path`` and persist them.
    Detector runs are slow and must be identical across notebooks, so they are computed once."""
    import json
    from pathlib import Path
    p = Path(path); cache = json.loads(p.read_text()) if p.exists() else {}
    need = [d for d in docs if d.doc_id not in cache]
    if need:
        new = builder(need)
        for k, ms in new.items():
            cache[k] = [[m.start, m.end, m.text, m.confidence, m.source_stage] for m in ms]
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(cache))
    return {d.doc_id: [Mention(s, e, t, CANDIDATE_LABEL, c, st) for s, e, t, c, st in cache[d.doc_id]] for d in docs}
