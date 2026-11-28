"""
FROZEN EVALUATOR  (workbook sections 4 and 5)
=============================================
Protocols
    exact     predicted span == gold span (character offsets)
    relaxed   one-to-one matching with IoU >= 0.5
    unique    per document, compare the SET of normalised entity strings
Each can be scored TYPED (label must match) or UNTYPED (label ignored).

Counting unit: per-(document, label) cells. Micro-F1 sums TP/FP/FN over all cells.
    * typed   : cells = (document, role)          -> 6 cells per document
    * untyped : cells = (document,)               -> 1 cell per document

Metrics returned by ``score``
    micro_f1     F1 from counts summed over all documents and cells
    role_macro   mean of the per-role F1 over roles that have any support (typed only)
    doc_macro    mean of per-document micro-F1 over documents with >= 1 gold or predicted mention
                 ("macro-F1" in the workbook is ambiguous; we pick document-macro and state it.)

Five-way error taxonomy (``error_breakdown``), mention level, computed by greedy matching
    correct     same span AND same label
    wrong_role  same span, different label
    boundary    spans overlap but are not identical (label may or may not agree)
    missed      gold mention with no counterpart
    spurious    predicted mention with no counterpart

A failed JSON parse yields NO predictions for that chunk, so its gold mentions appear as ``missed``
(workbook section 12: parse failures count as misses). The parse-failure rate is reported separately.

Never change this file after Phase 0. Bump EVALUATOR_VERSION and recompute everything if you must.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .config import ROLES
from .data import Doc, Mention

EVALUATOR_VERSION = "1.0.0"
PROTOCOLS = ("exact", "relaxed", "unique")
ERROR_TYPES = ("correct", "wrong_role", "boundary", "missed", "spurious")
UNTYPED = ["ENTITY"]


# --------------------------------------------------------------------------- #
# Normalisation for the unique-entity protocol
# --------------------------------------------------------------------------- #
def default_normalise(text: str) -> str:
    """Case-fold, drop punctuation, collapse whitespace.
    SWAP IN the paper's unique-entity normalisation here if it differs (e.g. legal-suffix stripping)."""
    t = re.sub(r"[^\w\s$%.,]", " ", text.casefold())
    t = re.sub(r"[.,](?!\d)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------- #
# Span helpers
# --------------------------------------------------------------------------- #
def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def _overlap(a, b) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


def _greedy_match(gold: list[tuple[int, int]], pred: list[tuple[int, int]], thr: float) -> int:
    """Number of one-to-one matches with IoU >= thr, taking highest-IoU pairs first."""
    pairs = sorted(((_iou(g, p), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)), reverse=True)
    ug, up, n = set(), set(), 0
    for iou, i, j in pairs:
        if iou < thr:
            break
        if i in ug or j in up:
            continue
        ug.add(i); up.add(j); n += 1
    return n


# --------------------------------------------------------------------------- #
# Per-document, per-label counts
# --------------------------------------------------------------------------- #
def _cell_counts(gold: list[Mention], pred: list[Mention], protocol: str,
                 normalise: Callable[[str], str]) -> tuple[int, int, int]:
    """(tp, fp, fn) for ONE (document, label) cell."""
    if protocol == "exact":
        g, p = Counter(m.span() for m in gold), Counter(m.span() for m in pred)
        tp = sum((g & p).values())
        return tp, sum(p.values()) - tp, sum(g.values()) - tp
    if protocol == "relaxed":
        tp = _greedy_match([m.span() for m in gold], [m.span() for m in pred], 0.5)
        return tp, len(pred) - tp, len(gold) - tp
    if protocol == "unique":
        g, p = {normalise(m.text) for m in gold}, {normalise(m.text) for m in pred}
        tp = len(g & p)
        return tp, len(p) - tp, len(g) - tp
    raise ValueError(protocol)


def per_doc_counts(preds: Mapping[str, Sequence[Mention]], gold_docs: Sequence[Doc], protocol: str = "exact",
                   typed: bool = True, normalise: Callable[[str], str] = default_normalise) -> np.ndarray:
    """Array of shape (n_docs, n_labels, 3) holding (tp, fp, fn); doc order follows ``gold_docs``.
    This array is all that bootstrap resampling needs."""
    labels = ROLES if typed else UNTYPED
    out = np.zeros((len(gold_docs), len(labels), 3), dtype=np.int64)
    for di, doc in enumerate(gold_docs):
        pm = preds.get(doc.doc_id, [])
        for li, lab in enumerate(labels):
            g = [m for m in doc.mentions if (not typed or m.label == lab)]
            p = [m for m in pm if (not typed or m.label == lab)]
            out[di, li] = _cell_counts(g, p, protocol, normalise)
    return out


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


@dataclass
class Score:
    protocol: str
    typed: bool
    counts: np.ndarray                 # (docs, labels, 3)
    labels: list[str]

    @property
    def totals(self) -> np.ndarray:
        return self.counts.sum(axis=(0, 1))

    @property
    def micro(self) -> tuple[float, float, float]:
        return prf(*self.totals)

    @property
    def micro_f1(self) -> float:
        return self.micro[2]

    @property
    def per_label(self) -> dict[str, tuple[float, float, float]]:
        t = self.counts.sum(axis=0)
        return {lab: prf(*t[i]) for i, lab in enumerate(self.labels)}

    @property
    def role_macro(self) -> float:
        if not self.typed:
            return float("nan")
        t = self.counts.sum(axis=0)
        f = [prf(*t[i])[2] for i in range(len(self.labels)) if t[i].sum() > 0]
        return float(np.mean(f)) if f else 0.0

    @property
    def doc_macro(self) -> float:
        d = self.counts.sum(axis=1)                    # (docs, 3)
        keep = d.sum(axis=1) > 0
        return float(np.mean([prf(*row)[2] for row in d[keep]])) if keep.any() else 0.0

    def summary(self) -> dict:
        p, r, f = self.micro
        return {"protocol": self.protocol, "typed": self.typed, "precision": p, "recall": r, "micro_f1": f,
                "role_macro_f1": self.role_macro, "doc_macro_f1": self.doc_macro}


def score(preds: Mapping[str, Sequence[Mention]], gold_docs: Sequence[Doc], protocol: str = "exact",
          typed: bool = True, normalise: Callable[[str], str] = default_normalise) -> Score:
    c = per_doc_counts(preds, gold_docs, protocol, typed, normalise)
    return Score(protocol, typed, c, ROLES if typed else UNTYPED)


def score_all(preds, gold_docs) -> "pd.DataFrame":
    """All six protocol x typing combinations in one tidy table."""
    import pandas as pd
    rows = [score(preds, gold_docs, p, t).summary() for p in PROTOCOLS for t in (True, False)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Five-way error taxonomy
# --------------------------------------------------------------------------- #
def _doc_errors(gold: list[Mention], pred: list[Mention]) -> list[tuple[str, str]]:
    """Return a list of (error_type, label) events for one document.
    label = gold label for correct/wrong_role/boundary/missed; predicted label for spurious."""
    ev: list[tuple[str, str]] = []
    gu, pu = [False] * len(gold), [False] * len(pred)
    # 1) correct: same span and same label
    by_key = defaultdict(list)
    for j, p in enumerate(pred):
        by_key[(p.start, p.end, p.label)].append(j)
    for i, g in enumerate(gold):
        lst = by_key.get((g.start, g.end, g.label))
        if lst:
            j = lst.pop(); gu[i] = pu[j] = True; ev.append(("correct", g.label))
    # 2) wrong role: same span, different label
    by_span = defaultdict(list)
    for j, p in enumerate(pred):
        if not pu[j]:
            by_span[(p.start, p.end)].append(j)
    for i, g in enumerate(gold):
        if gu[i]:
            continue
        lst = by_span.get((g.start, g.end))
        if lst:
            j = lst.pop(); gu[i] = pu[j] = True; ev.append(("wrong_role", g.label))
    # 3) boundary: overlapping spans, best IoU first
    cand = sorted(((_iou(g.span(), p.span()), i, j) for i, g in enumerate(gold) if not gu[i]
                   for j, p in enumerate(pred) if not pu[j] and _overlap(g.span(), p.span())), reverse=True)
    for _, i, j in cand:
        if gu[i] or pu[j]:
            continue
        gu[i] = pu[j] = True; ev.append(("boundary", gold[i].label))
    # 4) leftovers
    ev += [("missed", g.label) for i, g in enumerate(gold) if not gu[i]]
    ev += [("spurious", p.label) for j, p in enumerate(pred) if not pu[j]]
    return ev


def error_breakdown(preds: Mapping[str, Sequence[Mention]], gold_docs: Sequence[Doc]) -> dict:
    """Totals and per-label counts of the five error types, plus derived rates."""
    tot = Counter(); per = defaultdict(Counter)
    for d in gold_docs:
        for etype, lab in _doc_errors(list(d.mentions), list(preds.get(d.doc_id, []))):
            tot[etype] += 1; per[lab][etype] += 1
    res = {e: tot.get(e, 0) for e in ERROR_TYPES}
    n_gold = res["correct"] + res["wrong_role"] + res["boundary"] + res["missed"]
    n_pred = res["correct"] + res["wrong_role"] + res["boundary"] + res["spurious"]
    assert n_gold == sum(len(d.mentions) for d in gold_docs), "taxonomy lost a gold mention"
    res["n_gold"], res["n_pred"] = n_gold, n_pred
    res["wrong_role_rate"] = res["wrong_role"] / max(1, res["correct"] + res["wrong_role"])   # as in 3.1
    res["per_label"] = {lab: {e: per[lab].get(e, 0) for e in ERROR_TYPES} for lab in ROLES}
    return res


def role_confusion(preds, gold_docs) -> np.ndarray:
    """(6+1) x (6+1) confusion over exactly matched spans; last row = spurious, last column = missed."""
    k = len(ROLES); idx = {r: i for i, r in enumerate(ROLES)}
    m = np.zeros((k + 1, k + 1), dtype=int)
    for d in gold_docs:
        pm = list(preds.get(d.doc_id, [])); used = [False] * len(pm)
        by_span = defaultdict(list)
        for j, p in enumerate(pm):
            by_span[(p.start, p.end)].append(j)
        for g in d.mentions:
            lst = by_span.get((g.start, g.end))
            if lst:
                j = lst.pop(); used[j] = True; m[idx[g.label], idx[pm[j].label]] += 1
            else:
                m[idx[g.label], k] += 1
        for j, p in enumerate(pm):
            if not used[j]:
                m[k, idx[p.label]] += 1
    return m


# --------------------------------------------------------------------------- #
# Self-tests (also run from tests/test_evaluator.py and from every notebook)
# --------------------------------------------------------------------------- #
def selftest(gold_docs: Sequence[Doc]) -> None:
    """A gold file scored against itself must give F1 = 1.0 under every protocol (workbook Phase 0)."""
    gold_preds = {d.doc_id: [Mention(m.start, m.end, m.text, m.label) for m in d.mentions] for d in gold_docs}
    for p in PROTOCOLS:
        for t in (True, False):
            f = score(gold_preds, gold_docs, p, t).micro_f1
            assert abs(f - 1.0) < 1e-12, f"selftest failed: gold-vs-gold F1={f} under {p}/typed={t}"
    eb = error_breakdown(gold_preds, gold_docs)
    assert eb["correct"] == eb["n_gold"] and eb["spurious"] == 0 and eb["missed"] == 0
    empty = score({}, gold_docs, "exact", True)
    assert empty.micro_f1 == 0.0
    # relaxed accepts a shifted span with IoU >= 0.5 but exact does not
    d = next(x for x in gold_docs if x.mentions)
    m = d.mentions[0]
    shifted = {d.doc_id: [Mention(m.start, max(m.start + 1, m.end - 1), m.text, m.label)]}
    one = [d]
    if (m.end - m.start) >= 4:
        assert score(shifted, one, "exact", True).totals[0] == 0
        assert score(shifted, [Doc(d.doc_id, d.tokens, d.token_spans, d.text, [m])], "relaxed", True).totals[0] == 1
    print(f"evaluator v{EVALUATOR_VERSION}: self-tests passed ✔")
