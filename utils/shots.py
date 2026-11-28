"""
Few-shot example selection: GREEDY LABEL COVERAGE on the training folds (paper).

Algorithm
---------
Pool  = all chunks (500/100) of FOLD 1-3 that contain at least one gold mention.
Step k picks the chunk with the highest *marginal coverage gain*:

    gain(chunk) = sum over roles r present in chunk of 1 / (1 + times r is already covered)

The first picks therefore cover new roles (classic greedy set cover); later picks keep the role mix
balanced instead of repeating the commonest role. Ties go to the shorter chunk, then to the id,
so selection is fully deterministic. The pick ORDER is stored and ``shots(k)`` is its first k elements,
which makes the 0/1/3/5/10/20-shot curve of hypothesis 5.1 NESTED (each larger prompt contains the smaller).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from .config import LLM, ROLES
from .data import Chunk, Doc, chunk_doc, mentions_in_chunk
from .prompts import Shot


def build_pool(train_docs: Sequence[Doc], size: int = LLM.chunk_size, overlap: int = LLM.chunk_overlap):
    pool = []
    for d in train_docs:
        for c in chunk_doc(d, size, overlap):
            g = mentions_in_chunk(d.mentions, c)
            if g:
                pool.append((c, g))
    return pool


def greedy_label_coverage(pool, k_max: int = 20) -> list[tuple[Chunk, list]]:
    covered, chosen, used = Counter(), [], set()
    for _ in range(min(k_max, len(pool))):
        best, best_key = None, None
        for c, g in pool:
            if c.key in used:
                continue
            roles = {m.label for m in g}
            gain = sum(1.0 / (1 + covered[r]) for r in roles)
            key = (-round(gain, 9), c.tok_end - c.tok_start, c.key)
            if best_key is None or key < best_key:
                best, best_key = (c, g), key
        chosen.append(best); used.add(best[0].key)
        for r in {m.label for m in best[1]}:
            covered[r] += 1
    return chosen


class ShotBank:
    """Ordered shot list cached on disk so every notebook uses identical examples."""

    def __init__(self, train_docs: Sequence[Doc], cache_file: str | Path, k_max: int = 20):
        self.cache_file = Path(cache_file)
        by_id = {d.doc_id: d for d in train_docs}
        if self.cache_file.exists():
            keys = json.loads(self.cache_file.read_text())["order"]
            self._shots = []
            for key in keys:
                doc_id, idx = key.rsplit("::", 1)
                c = chunk_doc(by_id[doc_id], LLM.chunk_size, LLM.chunk_overlap)[int(idx)]
                self._shots.append(Shot(c, mentions_in_chunk(by_id[doc_id].mentions, c)))
        else:
            sel = greedy_label_coverage(build_pool(train_docs), k_max)
            self._shots = [Shot(c, g) for c, g in sel]
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps({"order": [s.chunk.key for s in self._shots],
                                                   "k_max": k_max}, indent=1))

    def shots(self, k: int) -> list[Shot]:
        return self._shots[:k]

    def coverage_table(self):
        import pandas as pd
        rows = []
        for k in range(1, len(self._shots) + 1):
            c = Counter(m.label for s in self._shots[:k] for m in s.gold)
            rows.append({"k": k, **{r: c.get(r, 0) for r in ROLES}})
        return pd.DataFrame(rows).set_index("k")
