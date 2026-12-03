"""
Deal-level metrics for hypothesis 4.2 (spec: instructions/09_spec_4.1_4.2_rank_stability_deal_metric.md, section 5.2).

The frozen evaluator scores mentions. A deal-tracking product needs, per document, WHO bought WHAT from WHOM.
This module turns a document's mentions into a *deal object* and scores it.

Deal object (per document)
    for each slot in SLOTS = (BUYING_COMPANY, ACQUIRED_COMPANY, SELLING_COMPANY): a list of entity CLUSTERS.
    A mention's entity key is ``deal_key(text)``: the evaluator's ``default_normalise``, then a leading "the" and
    trailing legal suffixes ("inc", "ltd", "s p a", ...) are stripped. Keys in ``STOPLIST`` (generic references such as
    "the company") are dropped from gold AND predictions. With ``alias=True`` two keys of one slot merge when the token
    list of one is a prefix of the other's ("acme" + "acme technologies"); merging is transitive (union-find).

Metrics (all return count arrays that ``stats.replicate_metric`` resamples unchanged)
    D1  slot-level F1   ``deal_counts_slots``   (docs, 3, 3) = (tp, fp, fn) per (document, slot); use ``stats.micro_f1_stat``
    D2  strict tuple    ``deal_counts_strict``  (docs, 1, 3) = (match, mismatch, 0): every slot's clusters equal gold
                        (empty equals empty); use ``strict_acc_stat``
    D3  core tuple      ``deal_counts_strict(..., slots=CORE_SLOTS)``  as D2 on (BUYING, ACQUIRED) only

Limits (state them in the write-up): BUSTER has no buyer-target links, so the deal object POOLS a document's mentions
(a two-deal document cannot be checked pair by pair); the alias rule is a heuristic tuned on FOLD_4 gold only; a string
that carries two gold roles sits in two slots by construction. Advisors and revenues are outside the deal object.

A document missing from ``preds`` counts as a document with no predictions (as in ``evaluator.per_doc_counts``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .data import Doc, Mention
from .evaluator import default_normalise

DEAL_METRIC_VERSION = "1.0.0"
SLOTS = ("BUYING_COMPANY", "ACQUIRED_COMPANY", "SELLING_COMPANY")
CORE_SLOTS = ("BUYING_COMPANY", "ACQUIRED_COMPANY")

# Trailing legal-form tokens, as they look AFTER default_normalise ("S.p.A." -> "s p a", "Inc." -> "inc").
# Multi-token forms are listed as tuples. Words that are often part of a real name ("holdings", "group", "company")
# are deliberately NOT stripped.
LEGAL_SUFFIXES: tuple[tuple[str, ...], ...] = tuple(sorted({
    ("inc",), ("incorporated",), ("corp",), ("corporation",), ("co",), ("ltd",), ("limited",), ("llc",), ("plc",),
    ("lp",), ("llp",), ("l", "p"), ("l", "l", "c"), ("sa",), ("s", "a"), ("spa",), ("s", "p", "a"), ("srl",),
    ("s", "r", "l"), ("ag",), ("gmbh",), ("nv",), ("n", "v"), ("bv",), ("b", "v"), ("ab",), ("oy",), ("oyj",), ("se",),
    ("sas",), ("s", "a", "s"), ("pty",), ("pty", "ltd"), ("co", "ltd"), ("kk",), ("as",), ("asa",), ("a", "s"),
}, key=lambda t: (-len(t), t)))

# Generic references that name no entity. Matched on the key AFTER suffix stripping (so "the company" -> "company").
STOPLIST: frozenset[str] = frozenset({
    "company", "the company", "buyer", "the buyer", "seller", "the seller", "target", "the target", "acquirer",
    "the acquirer", "purchaser", "the purchaser", "vendor", "the vendor", "group", "the group", "business",
    "the business", "parent", "the parent", "subsidiary", "the subsidiary", "it", "they", "we", "us",
})


# --------------------------------------------------------------------------- #
# Keys and clusters
# --------------------------------------------------------------------------- #
def deal_key(text: str, normalise: Callable[[str], str] = default_normalise,
             suffixes: Sequence[tuple[str, ...]] = LEGAL_SUFFIXES) -> str:
    """Entity key of a mention string: normalise, drop a leading 'the', strip trailing legal suffixes (repeatedly).
    Never strips a key down to nothing: 'Inc.' alone stays 'inc'."""
    toks = normalise(text).split()
    if len(toks) > 1 and toks[0] == "the":
        toks = toks[1:]
    changed = True
    while changed:
        changed = False
        for suf in suffixes:
            n = len(suf)
            if len(toks) > n and tuple(toks[-n:]) == suf:
                toks = toks[:-n]
                changed = True
                break
    return " ".join(toks)


def is_prefix_related(a: str, b: str) -> bool:
    """True when the token list of one key is a prefix of the other's (equal keys included)."""
    ta, tb = a.split(), b.split()
    n = min(len(ta), len(tb))
    return n > 0 and ta[:n] == tb[:n]


@dataclass(frozen=True)
class Cluster:
    members: frozenset[str]

    @property
    def key(self) -> str:
        """Longest member (ties broken alphabetically): the cluster's display name."""
        return sorted(self.members, key=lambda k: (-len(k.split()), -len(k), k))[0]


def cluster_keys(keys: Iterable[str], alias: bool = True) -> list[Cluster]:
    """Group distinct keys into clusters. alias=False: one cluster per distinct key."""
    uniq = sorted(set(k for k in keys if k))
    if not alias:
        return [Cluster(frozenset([k])) for k in uniq]
    parent = list(range(len(uniq)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            if is_prefix_related(uniq[i], uniq[j]):
                parent[find(i)] = find(j)
    groups: dict[int, set[str]] = {}
    for i, k in enumerate(uniq):
        groups.setdefault(find(i), set()).add(k)
    return sorted((Cluster(frozenset(g)) for g in groups.values()), key=lambda c: c.key)


def build_deal(mentions: Sequence[Mention], slots: Sequence[str] = SLOTS, alias: bool = True,
               stoplist: frozenset[str] = STOPLIST, normalise: Callable[[str], str] = default_normalise
               ) -> dict[str, list[Cluster]]:
    """Deal object of one document: slot -> clusters. Mentions outside ``slots`` are ignored."""
    by_slot: dict[str, list[str]] = {s: [] for s in slots}
    for m in mentions:
        if m.label in by_slot:
            k = deal_key(m.text, normalise)
            if k and k not in stoplist:
                by_slot[m.label].append(k)
    return {s: cluster_keys(ks, alias) for s, ks in by_slot.items()}


def match_clusters(gold: Sequence[Cluster], pred: Sequence[Cluster]) -> int:
    """One-to-one matches between gold and predicted clusters of one slot.
    Pass 1 pairs clusters that share a key; pass 2 pairs the rest when any keys are prefix-related."""
    used_g, used_p, n = set(), set(), 0
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if j not in used_p and g.members & p.members:
                used_g.add(i); used_p.add(j); n += 1
                break
    for i, g in enumerate(gold):
        if i in used_g:
            continue
        for j, p in enumerate(pred):
            if j in used_p:
                continue
            if any(is_prefix_related(a, b) for a in g.members for b in p.members):
                used_g.add(i); used_p.add(j); n += 1
                break
    return n


# --------------------------------------------------------------------------- #
# Count arrays
# --------------------------------------------------------------------------- #
def _deals(preds: Mapping[str, Sequence[Mention]], docs: Sequence[Doc], slots, alias, stoplist, normalise):
    for d in docs:
        yield (build_deal(d.mentions, slots, alias, stoplist, normalise),
               build_deal(preds.get(d.doc_id, []), slots, alias, stoplist, normalise))


def deal_counts_slots(preds: Mapping[str, Sequence[Mention]], docs: Sequence[Doc], slots: Sequence[str] = SLOTS,
                      alias: bool = True, stoplist: frozenset[str] = STOPLIST,
                      normalise: Callable[[str], str] = default_normalise) -> np.ndarray:
    """D1: (n_docs, len(slots), 3) int64 of (tp, fp, fn) over matched clusters; document order follows ``docs``,
    slot columns follow ``slots`` (by name, never by index into config.ROLES)."""
    out = np.zeros((len(docs), len(slots), 3), dtype=np.int64)
    for di, (g, p) in enumerate(_deals(preds, docs, slots, alias, stoplist, normalise)):
        for si, s in enumerate(slots):
            tp = match_clusters(g[s], p[s])
            out[di, si] = (tp, len(p[s]) - tp, len(g[s]) - tp)
    return out


def deal_counts_strict(preds: Mapping[str, Sequence[Mention]], docs: Sequence[Doc], slots: Sequence[str] = SLOTS,
                       alias: bool = True, stoplist: frozenset[str] = STOPLIST,
                       normalise: Callable[[str], str] = default_normalise) -> np.ndarray:
    """D2 (slots=SLOTS) / D3 (slots=CORE_SLOTS): (n_docs, 1, 3) int64 = (1, 0, 0) if every slot's cluster set matches
    gold exactly (all clusters matched one-to-one, none extra, empty equals empty), else (0, 1, 0)."""
    c = deal_counts_slots(preds, docs, slots, alias, stoplist, normalise)
    ok = (c[:, :, 1] == 0) & (c[:, :, 2] == 0)                 # no fp and no fn in any slot
    match = ok.all(axis=1).astype(np.int64)
    out = np.zeros((len(docs), 1, 3), dtype=np.int64)
    out[:, 0, 0] = match
    out[:, 0, 1] = 1 - match
    return out


def strict_acc_stat(sums: np.ndarray) -> np.ndarray:
    """sums (B, 1, 3) of (match, mismatch, 0) -> (B,) share of documents that match."""
    s = sums.astype(float)
    tot = s[:, 0, 0] + s[:, 0, 1]
    return np.divide(s[:, 0, 0], tot, out=np.zeros_like(tot), where=tot > 0)


def docs_with_all_slots(docs: Sequence[Doc], slots: Sequence[str] = SLOTS, stoplist: frozenset[str] = STOPLIST,
                        normalise: Callable[[str], str] = default_normalise) -> np.ndarray:
    """Boolean mask over ``docs``: gold has at least one entity in every slot. D2 restricted to these documents
    cannot be won by predicting nothing on documents whose slots are empty."""
    return np.array([all(build_deal(d.mentions, slots, False, stoplist, normalise)[s] for s in slots) for d in docs])


def deal_table(mentions: Sequence[Mention], slots: Sequence[str] = SLOTS, alias: bool = True) -> dict[str, list[str]]:
    """Human-readable deal: slot -> sorted cluster display names (used for the 4.2c rating sheet)."""
    return {s: [c.key for c in cl] for s, cl in build_deal(mentions, slots, alias).items()}


# --------------------------------------------------------------------------- #
# Alias analysis (gate G1, FOLD_4 gold only)
# --------------------------------------------------------------------------- #
def alias_report(docs: Sequence[Doc], slots: Sequence[str] = SLOTS, stoplist: frozenset[str] = STOPLIST,
                 normalise: Callable[[str], str] = default_normalise) -> tuple[dict, list[dict]]:
    """Summary of what the key + alias rules do on GOLD mentions, and every merged key pair (for a spot check).

    Returns (summary, merged_pairs); merged_pairs rows: doc_id, slot, key_a, key_b, raw strings of both."""
    summary = {s: {"docs_nonempty": 0, "distinct_surface": 0, "distinct_keys": 0, "clusters": 0, "merges": 0,
                   "docs_multi_entity": 0, "stoplisted_mentions": 0} for s in slots}
    pairs: list[dict] = []
    for d in docs:
        for s in slots:
            ms = [m for m in d.mentions if m.label == s]
            raw_by_key: dict[str, set[str]] = {}
            for m in ms:
                k = deal_key(m.text, normalise)
                if not k or k in stoplist:
                    summary[s]["stoplisted_mentions"] += 1
                    continue
                raw_by_key.setdefault(k, set()).add(m.text)
            if not raw_by_key:
                continue
            cl = cluster_keys(raw_by_key, alias=True)
            r = summary[s]
            r["docs_nonempty"] += 1
            r["distinct_surface"] += len({m.text for m in ms})
            r["distinct_keys"] += len(raw_by_key)
            r["clusters"] += len(cl)
            r["merges"] += len(raw_by_key) - len(cl)
            r["docs_multi_entity"] += int(len(cl) > 1)
            for c in cl:
                mem = sorted(c.members)
                for i in range(len(mem)):
                    for j in range(i + 1, len(mem)):
                        pairs.append({"doc_id": d.doc_id, "slot": s, "key_a": mem[i], "key_b": mem[j],
                                      "raw_a": " | ".join(sorted(raw_by_key[mem[i]])),
                                      "raw_b": " | ".join(sorted(raw_by_key[mem[j]])),
                                      "prefix_related": is_prefix_related(mem[i], mem[j])})
    n = len(docs)
    for s in slots:
        summary[s]["share_docs_empty"] = 1 - summary[s]["docs_nonempty"] / max(1, n)
    return summary, pairs


# --------------------------------------------------------------------------- #
# Self-test on real gold (gate G2; also run from every 4.x notebook)
# --------------------------------------------------------------------------- #
def selftest(docs: Sequence[Doc]) -> None:
    """Gold vs gold = 1.0 for D1, D2 and D3; empty predictions give D1 = 0 (when gold has any deal entity) and
    D2 = share of documents whose gold deal is empty."""
    from .stats import micro_f1_stat
    gold = {d.doc_id: list(d.mentions) for d in docs}
    d1 = deal_counts_slots(gold, docs)
    assert d1[:, :, 1].sum() == 0 and d1[:, :, 2].sum() == 0, "D1 gold-vs-gold has fp/fn"
    if d1[:, :, 0].sum() > 0:
        assert abs(micro_f1_stat(d1.sum(axis=0, keepdims=True))[0] - 1.0) < 1e-12
    for slots in (SLOTS, CORE_SLOTS):
        st = deal_counts_strict(gold, docs, slots)
        assert st[:, 0, 0].all(), f"strict gold-vs-gold failed for {slots}"
    empty = deal_counts_slots({}, docs)
    assert empty[:, :, 0].sum() == 0 and empty[:, :, 1].sum() == 0
    st0 = deal_counts_strict({}, docs)
    empty_gold = np.array([not any(build_deal(d.mentions)[s] for s in SLOTS) for d in docs])
    assert (st0[:, 0, 0].astype(bool) == empty_gold).all()
    print(f"deal_metric v{DEAL_METRIC_VERSION}: self-tests passed on {len(docs)} documents ✔")
