"""
Synthetic BUSTER-like corpus for DRY RUNS ONLY.

Purpose: let you execute every notebook end-to-end in minutes, without data or GPUs, to check that the
plumbing (splits, evaluator, bootstrap, plots, file schema) works before spending compute.
The numbers it produces are meaningless; every figure is watermarked while dry-run mode is on.

The generator deliberately includes the phenomena the experiments probe:
  * the same company string carrying TWO roles inside one document (label-propagation conflicts, 1.4)
  * capitalised distractor names that are NOT annotated (spurious predictions)
  * revenue figures, law firms and generic advisors
"""
from __future__ import annotations

import random

from .data import Doc, bio_to_token_mentions  # noqa: F401

_FIRST = ["Acme", "Borealis", "Cobalt", "Delta", "Everest", "Falcon", "Granite", "Helix", "Ionic", "Juniper",
          "Kestrel", "Lumen", "Meridian", "Nimbus", "Orion", "Pinnacle", "Quartz", "Redwood", "Sierra", "Titan",
          "Umbra", "Vertex", "Willow", "Xenon", "Yarrow", "Zenith"]
_SECOND = ["Holdings", "Industries", "Systems", "Partners", "Group", "Capital", "Labs", "Energy", "Logistics", "Media"]
_SUFFIX = ["Inc.", "Ltd.", "LLC", "plc", "S.p.A.", "GmbH"]
_LAW = ["Baker", "Clifford", "Dunmore", "Ellis", "Fairbanks", "Garrick", "Hale"]
_BANK = ["Goldwyn", "Lazar", "Morrow", "Sterling", "Pemberton", "Rowan"]
_FILLER = ("The transaction is expected to close in the second half of the year subject to customary regulatory approvals "
           "and shareholder consent . Management stated that integration planning is under way and that no material "
           "changes to operations are anticipated during the transition period . Analysts noted that the market "
           "reaction was muted . The board reviewed several strategic alternatives before reaching this decision .").split()


def _company(rng):
    return f"{rng.choice(_FIRST)} {rng.choice(_SECOND)} {rng.choice(_SUFFIX)}".split()


def _filler(rng, n):
    start = rng.randrange(0, max(1, len(_FILLER) - n))
    out = _FILLER[start:start + n]
    # sprinkle capitalised distractors that are NOT annotated
    if rng.random() < 0.5:
        out = out + ["According", "to", rng.choice(["Reuters", "Bloomberg", "Nasdaq"]), "."]
    return out


def make_doc(doc_id: str, rng: random.Random, target_tokens: int = 700) -> Doc:
    buyer, target, seller = _company(rng), _company(rng), _company(rng)
    law = [rng.choice(_LAW), "&", rng.choice(_LAW), "LLP"]
    bank = [rng.choice(_BANK), "Securities"]
    toks: list[str] = []
    ments: list[tuple[int, int, str]] = []

    def add(words, label=None):
        a = len(toks)
        toks.extend(words)
        if label:
            ments.append((a, len(toks), label))

    # conflicts: with some probability the SAME string plays two roles in the document
    conflict = rng.random() < 0.18
    seller_tokens = target if conflict else seller

    add(["Today"]); add(buyer, "BUYING_COMPANY"); add(["announced", "that", "it", "will", "acquire"])
    add(target, "ACQUIRED_COMPANY"); add(["from"]); add(seller_tokens, "SELLING_COMPANY")
    add(["in", "a", "transaction", "valued", "at", "$", str(rng.randrange(20, 900)), "million", "."])
    while len(toks) < target_tokens:
        r = rng.random()
        if r < 0.05:
            add(["The", "buyer"]); add(buyer, "BUYING_COMPANY")
            add(["reported", "annual", "revenues", "of"]); add(["$", f"{rng.randrange(1, 90)}.{rng.randrange(0, 9)}", "billion"], "ANNUAL_REVENUES"); add(["."])
        elif r < 0.10:
            add(["The", "target"]); add(target, "ACQUIRED_COMPANY"); add(["has", "annual", "revenues", "of"])
            add(["$", str(rng.randrange(5, 800)), "million"], "ANNUAL_REVENUES"); add(["."])
        elif r < 0.15:
            add(["Legal", "counsel", "to", "the", "buyer", "is"]); add(law, "LEGAL_CONSULTING_COMPANY"); add(["."])
        elif r < 0.20:
            add(["Financial", "advice", "was", "provided", "by"]); add(bank, "GENERIC_CONSULTING_COMPANY"); add(["."])
        elif r < 0.25:
            add(["The", "seller"]); add(seller_tokens, "SELLING_COMPANY"); add(["will", "retain", "a", "minority", "stake", "."])
        elif r < 0.30:
            add(["Shares", "of"]); add(_company(rng)); add(["rose", "on", "the", "news", "."])   # un-annotated distractor
        else:
            add(_filler(rng, rng.randrange(40, 90)))
    return Doc.from_tokens(doc_id, toks, ments)


def make_synthetic_folds(n_train: int = 300, n_val: int = 80, n_test: int = 120, seed: int = 7,
                         tokens_per_doc: int = 700) -> dict[str, list[Doc]]:
    """Return {'FOLD_1'..'FOLD_5': docs}. Train is split evenly over FOLD_1-3."""
    rng = random.Random(seed)
    def docs(prefix, n):
        return [make_doc(f"{prefix}{i:05d}", rng, tokens_per_doc + rng.randrange(-200, 400)) for i in range(n)]
    tr = docs("TR", n_train)
    third = n_train // 3
    return {"FOLD_1": tr[:third], "FOLD_2": tr[third:2 * third], "FOLD_3": tr[2 * third:],
            "FOLD_4": docs("VA", n_val), "FOLD_5": docs("TE", n_test)}
