"""
Label propagation (hypothesis 1.4).

The current LLM pipeline (Format A) asks the model for ``(text, label)`` pairs. Because it returns a STRING
rather than a position, the pipeline must decide which occurrences of that string receive the label.
The convention modelled here is the one stated in the workbook:

    1. collapse: every (document, string) gets ONE label
    2. expand : every occurrence of that string in the document receives that label

If a document contains one string with two different gold roles (e.g. a company that is first the
target and later the seller), this pipeline is wrong on at least one of them *by construction*,
no matter how good the LLM is. ``oracle_propagation`` measures that ceiling with perfect labels.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Mapping, Sequence

from .config import ROLES
from .data import Doc, Mention


def find_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """All occurrences of ``needle`` delimited by non-word characters (so 'Acme' does not match 'Acmeville')."""
    if not needle.strip():
        return []
    pat = re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)")
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def collapse_labels(mentions: Sequence[Mention]) -> dict[str, str]:
    """One label per string: the most frequent gold label for that string; ties go to the earliest mention."""
    seen: dict[str, Counter] = defaultdict(Counter)
    first: dict[tuple[str, str], int] = {}
    for m in mentions:
        seen[m.text][m.label] += 1
        first.setdefault((m.text, m.label), m.start)
    out = {}
    for s, c in seen.items():
        out[s] = sorted(c, key=lambda lab: (-c[lab], first[(s, lab)]))[0]
    return out


def propagate(doc_text: str, string_labels: Mapping[str, str], source_stage: str = "propagate") -> list[Mention]:
    """Expand string->label to every occurrence. Longer strings win overlaps ('Acme Holdings Inc.' beats 'Acme')."""
    taken: list[tuple[int, int]] = []
    out: list[Mention] = []
    for s in sorted(string_labels, key=lambda x: (-len(x), x)):
        for a, b in find_occurrences(doc_text, s):
            if any(a < tb and b > ta for ta, tb in taken):
                continue
            taken.append((a, b))
            out.append(Mention(a, b, doc_text[a:b], string_labels[s], source_stage=source_stage))
    return sorted(out, key=lambda m: (m.start, m.end))


def oracle_propagation(docs: Sequence[Doc], expand: bool = True) -> dict[str, list[Mention]]:
    """Perfect-LLM predictions under the propagation convention.

    expand=True  : faithful pipeline - labels go to EVERY occurrence of the string (can add spurious mentions
                   at un-annotated occurrences as well as wrong roles).
    expand=False : "label-collapse only" - re-labels the GOLD spans with the collapsed label; isolates the
                   role-conflict effect from the extra-occurrence effect.
    """
    out = {}
    for d in docs:
        lab = collapse_labels(d.mentions)
        if expand:
            out[d.doc_id] = propagate(d.text, lab, "oracle_expand")
        else:
            out[d.doc_id] = [Mention(m.start, m.end, m.text, lab[m.text], source_stage="oracle_collapse")
                             for m in d.mentions]
    return out


def conflict_table(docs: Sequence[Doc]) -> list[dict]:
    """Every (document, string) whose gold mentions carry >= 2 different roles."""
    rows = []
    for d in docs:
        by = defaultdict(list)
        for m in d.mentions:
            by[m.text].append(m)
        for s, ms in by.items():
            roles = sorted({m.label for m in ms})
            if len(roles) >= 2:
                rows.append({"doc_id": d.doc_id, "string": s, "roles": tuple(roles),
                             "n_mentions": len(ms), "n_roles": len(roles),
                             "mentions": ms})
    return rows


def ambiguity_summary(docs: Sequence[Doc]) -> dict:
    rows = conflict_table(docs)
    docs_aff = {r["doc_id"] for r in rows}
    n_ment = sum(len(d.mentions) for d in docs)
    n_aff_ment = sum(r["n_mentions"] for r in rows)
    pair_counts = Counter(r["roles"] for r in rows)
    return {"n_docs": len(docs), "n_docs_affected": len(docs_aff),
            "share_docs_affected": len(docs_aff) / max(1, len(docs)),
            "n_conflicting_strings": len(rows),
            "n_mentions": n_ment, "n_mentions_in_conflicts": n_aff_ment,
            "share_mentions_in_conflicts": n_aff_ment / max(1, n_ment),
            "pair_counts": pair_counts, "rows": rows}
