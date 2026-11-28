"""
Data layer: documents, gold mentions, chunking, deterministic samples and nested subsets.

Design decisions (read these, they affect every number downstream)
-----------------------------------------------------------------
* BUSTER is distributed as word tokens + BIO labels. We rebuild each document's text as
  ``" ".join(tokens)`` and compute character offsets on THAT string. Gold, predictions and
  the LLM prompt all live in this one coordinate system, so offsets can never drift.
  If your paper scored against the dataset's raw ``text`` field, convert once and keep one convention.
* A *mention* is a contiguous run of tokens carrying one role (B-/I- decoding).
* A *chunk* is a window of ``chunk_size`` dataset tokens with ``chunk_overlap`` tokens shared with
  its neighbour (500/100 per the matched setting in workbook section 2).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .config import (HF_DATASET, ROLES, SAMPLE_SEED, SAMPLE_SIZE, TEST_FOLD, TRAIN_FOLDS, VAL_FOLD,
                      EXPECTED_COUNTS)


# --------------------------------------------------------------------------- #
# Core containers
# --------------------------------------------------------------------------- #
@dataclass
class Mention:
    start: int                      # character offset (inclusive) in Doc.text
    end: int                        # character offset (exclusive)
    text: str
    label: str
    confidence: float | None = None
    source_stage: str | None = None

    def span(self) -> tuple[int, int]:
        return (self.start, self.end)


@dataclass
class Doc:
    doc_id: str
    tokens: list[str]
    token_spans: list[tuple[int, int]]       # char span of every token inside ``text``
    text: str
    mentions: list[Mention] = field(default_factory=list)   # GOLD mentions (empty for predictions)

    @classmethod
    def from_tokens(cls, doc_id: str, tokens: Sequence[str], mentions_tok: Iterable[tuple[int, int, str]]):
        """Build a Doc from tokens and gold token-level mentions ``(tok_start, tok_end_exclusive, label)``."""
        tokens = list(tokens)
        spans, pos = [], 0
        for t in tokens:
            spans.append((pos, pos + len(t)))
            pos += len(t) + 1                         # single space separator
        text = " ".join(tokens)
        ments = [Mention(spans[a][0], spans[b - 1][1], text[spans[a][0]:spans[b - 1][1]], lab)
                 for a, b, lab in mentions_tok]
        return cls(doc_id, tokens, spans, text, sorted(ments, key=lambda m: (m.start, m.end)))

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)


@dataclass
class Chunk:
    doc_id: str
    idx: int
    tok_start: int
    tok_end: int            # exclusive
    char_start: int
    char_end: int
    text: str

    @property
    def key(self) -> str:
        return f"{self.doc_id}::{self.idx}"


# --------------------------------------------------------------------------- #
# BIO decoding / encoding
# --------------------------------------------------------------------------- #
def normalise_label(name: str) -> str | None:
    """'B-PARTIES.BUYING_COMPANY' / 'BUYING_COMPANY' / 'Buying Company' -> 'BUYING_COMPANY'; 'O' -> None."""
    n = name.strip()
    if n in ("O", "", "-100"):
        return None
    if n[:2] in ("B-", "I-"):
        n = n[2:]
    n = n.split(".")[-1].upper().replace(" ", "_")
    if n not in ROLES:
        raise ValueError(f"Unknown BUSTER label '{name}' -> '{n}'. Extend ROLES or the mapping.")
    return n


def bio_to_token_mentions(tag_names: Sequence[str]) -> list[tuple[int, int, str]]:
    """Decode BIO tags (strings) into ``(start, end_exclusive, label)`` over token indices.
    Tolerates an I- tag that starts a span (treated as B-)."""
    out, cur_lab, cur_start = [], None, None
    for i, tag in enumerate(list(tag_names) + ["O"]):
        lab = normalise_label(tag)
        is_b = tag.startswith("B-")
        if cur_lab is not None and (lab != cur_lab or is_b):
            out.append((cur_start, i, cur_lab))
            cur_lab = None
        if lab is not None and cur_lab is None:
            cur_lab, cur_start = lab, i
    return out


def mentions_to_bio(doc: Doc | tuple[int, list], mentions: Sequence[Mention]) -> list[str]:
    """Project character-level mentions back to word-level BIO tags (used to build training targets)."""
    tags = ["O"] * len(doc.tokens)
    for m in sorted(mentions, key=lambda x: x.start):
        idx = [i for i, (a, b) in enumerate(doc.token_spans) if a < m.end and b > m.start]
        if not idx or any(tags[i] != "O" for i in idx):
            continue                                   # skip overlaps – keeps targets well-formed
        tags[idx[0]] = f"B-{m.label}"
        for i in idx[1:]:
            tags[i] = f"I-{m.label}"
    return tags


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_buster_hf(dataset: str = HF_DATASET) -> dict[str, list[Doc]]:
    """Load BUSTER from the Hugging Face hub.

    EXPECTED SCHEMA (verify once with ``describe_schema``): columns ``document_id``, ``tokens`` and ``labels``
    (BIO tags as ClassLabel ints or strings); splits ``FOLD_1`` ... ``FOLD_5``.
    The loader fails loudly if the schema differs – adjust the three column names below, nothing else.
    """
    from datasets import load_dataset  # lazy import

    ds = load_dataset(dataset)
    folds: dict[str, list[Doc]] = {}
    for split_name in ds.keys():
        split = ds[split_name]
        feats = split.features
        id_col = "document_id" if "document_id" in feats else next(c for c in feats if "id" in c.lower())
        tok_col = "tokens"
        lab_col = "labels" if "labels" in feats else "ner_tags"
        names = None
        try:
            names = feats[lab_col].feature.names
        except Exception:
            pass
        docs = []
        for row in split:
            tags = [names[t] if names and isinstance(t, int) else str(t) for t in row[lab_col]]
            docs.append(Doc.from_tokens(str(row[id_col]), row[tok_col], bio_to_token_mentions(tags)))
        folds[split_name.upper()] = docs
    return folds


def load_buster_jsonl(directory: str | Path) -> dict[str, list[Doc]]:
    """Offline alternative: one ``FOLD_k.jsonl`` per fold, each line
    ``{"document_id": str, "tokens": [...], "labels": ["O","B-BUYING_COMPANY",...]}``."""
    folds = {}
    for p in sorted(Path(directory).glob("FOLD_*.jsonl")):
        docs = []
        for line in p.read_text().splitlines():
            r = json.loads(line)
            docs.append(Doc.from_tokens(str(r["document_id"]), r["tokens"], bio_to_token_mentions(r["labels"])))
        folds[p.stem.upper()] = docs
    return folds


def load_data(source: str = "hf", dry_run: bool = False, **kw) -> dict[str, list[Doc]]:
    """Single entry point. ``dry_run=True`` returns a small synthetic corpus (see synthetic.py)."""
    if dry_run:
        from .synthetic import make_synthetic_folds
        return make_synthetic_folds(**kw)
    if source == "hf":
        return load_buster_hf(**kw)
    return load_buster_jsonl(**kw)


def get_splits(folds: dict[str, list[Doc]], dry_run: bool = False) -> tuple[list[Doc], list[Doc], list[Doc]]:
    """Return (train FOLD1-3, val FOLD4, test FOLD5), sorted by document id for a stable order."""
    key = lambda d: d.doc_id
    train = sorted([d for f in TRAIN_FOLDS for d in folds[f]], key=key)
    val, test = sorted(folds[VAL_FOLD], key=key), sorted(folds[TEST_FOLD], key=key)
    if not dry_run:
        got = {"train": len(train), "val": len(val), "test": len(test)}
        if got != EXPECTED_COUNTS:
            print(f"WARNING: split sizes {got} differ from the workbook's {EXPECTED_COUNTS}. "
                  f"Investigate before running anything (see Phase 0: seven-mention difference).")
    return train, val, test


def describe_split(docs: list[Doc]) -> dict:
    n_m = sum(len(d.mentions) for d in docs)
    per_label = {r: sum(1 for d in docs for m in d.mentions if m.label == r) for r in ROLES}
    return {"docs": len(docs), "tokens": sum(d.n_tokens for d in docs), "mentions": n_m, **per_label}


# --------------------------------------------------------------------------- #
# Deterministic samples
# --------------------------------------------------------------------------- #
def sample_docs(docs: list[Doc], n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED,
                id_file: str | Path | None = None) -> list[Doc]:
    """The 100-document fallback sample (seed 13), always a subset of the full test fold.

    If you have the exact id list the paper used, pass ``id_file`` (one id per line): this guarantees old and
    new numbers use identical documents even if your sampling code differs from the paper's.
    """
    by_id = {d.doc_id: d for d in docs}
    if id_file is not None and Path(id_file).exists():
        ids = [i.strip() for i in Path(id_file).read_text().splitlines() if i.strip()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} sample ids not in the supplied fold, e.g. {missing[:3]}")
        return [by_id[i] for i in ids]
    rng = random.Random(seed)
    ids = rng.sample(sorted(by_id), min(n, len(by_id)))
    return [by_id[i] for i in sorted(ids)]


def nested_subset(train_docs: list[Doc], size: int, seed: int) -> list[Doc]:
    """Prefix of one seeded permutation => subsets are NESTED within a seed (the 50 contain the 25, ...),
    and each seed draws its own subsets (workbook 5.1)."""
    order = sorted(train_docs, key=lambda d: d.doc_id)
    random.Random(seed).shuffle(order)
    return order[:size]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_doc(doc: Doc, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Overlapping token windows. The last chunk always reaches the end of the document."""
    n, step = doc.n_tokens, max(1, size - overlap)
    chunks, start, idx = [], 0, 0
    while True:
        end = min(n, start + size)
        cs, ce = doc.token_spans[start][0], doc.token_spans[end - 1][1]
        chunks.append(Chunk(doc.doc_id, idx, start, end, cs, ce, doc.text[cs:ce]))
        if end >= n:
            break
        start += step
        idx += 1
    return chunks


def mentions_in_chunk(mentions: Sequence[Mention], chunk: Chunk) -> list[Mention]:
    """Mentions lying fully inside a chunk (mentions cut by a chunk edge are dropped for that chunk)."""
    return [m for m in mentions if m.start >= chunk.char_start and m.end <= chunk.char_end]
