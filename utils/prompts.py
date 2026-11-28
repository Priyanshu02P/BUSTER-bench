"""
Prompt construction and output parsing for the few-shot LLM extractors.

FORMAT A  (current)   the chunk goes in, the model returns ``[{"text": ..., "label": ...}]``.
                      Offsets are NOT requested (LLMs count characters poorly); the pipeline locates
                      the strings and propagates labels (see propagation.py).
FORMAT B  (mention)   the chunk is shown with numbered candidate mentions ``[1] Acme Corp ... [2] Beta``;
                      the model returns ``[{"id": 1, "label": ...}]``. Offsets come from the candidate list,
                      so there is no propagation and no string matching.

All prompts are a single user message of the form  INSTRUCTIONS + EXAMPLES + CHUNK. The chunk is always last,
which keeps the long shared prefix identical across requests (good for vLLM prefix caching, workbook 1.3).
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Sequence

from .config import NONE_LABEL, ROLE_DEFINITIONS, ROLES
from .data import Chunk, Doc, Mention, mentions_in_chunk

FORMATS = ("A", "B")


# --------------------------------------------------------------------------- #
# Instruction blocks
# --------------------------------------------------------------------------- #
def _role_block(include_none: bool) -> str:
    lines = [f"- {r}: {d}" for r, d in ROLE_DEFINITIONS.items()]
    if include_none:
        lines.append(f"- {NONE_LABEL}: the candidate is not one of the roles above")
    return "\n".join(lines)


def instruction_a() -> str:
    return (
        "You extract entities from English corporate M&A (mergers and acquisitions) documents.\n"
        "Find every mention that plays one of these roles:\n" + _role_block(False) + "\n\n"
        "Rules:\n"
        "1. Copy each entity string EXACTLY as it appears in the text.\n"
        "2. Assign exactly one role to each distinct string.\n"
        "3. Output ONLY a JSON list, no commentary. Each element is {\"text\": <string>, \"label\": <ROLE>}.\n"
        "4. If there are no such entities output [].\n"
    )


def instruction_b() -> str:
    return (
        "You classify candidate mentions in English corporate M&A (mergers and acquisitions) documents.\n"
        "In the text, candidate mentions are marked with numbered tags like [3] placed right before the mention. "
        "The list of candidates follows the text. Choose the role that the mention plays IN THIS PASSAGE:\n"
        + _role_block(True) + "\n\n"
        "Rules:\n"
        "1. Classify every candidate in the list.\n"
        "2. Output ONLY a JSON list, no commentary. Each element is {\"id\": <number>, \"label\": <ROLE or NONE>}.\n"
    )


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def dedupe_pairs(mentions: Sequence[Mention]) -> list[dict]:
    seen, out = set(), []
    for m in sorted(mentions, key=lambda x: x.start):
        k = (m.text, m.label)
        if k not in seen:
            seen.add(k); out.append({"text": m.text, "label": m.label})
    return out


def render_candidates(chunk_text: str, chunk_char_start: int, cands: Sequence[Mention]) -> tuple[str, str]:
    """Insert ``[n] `` before each candidate; return (marked_text, candidate_list_text). ``cands`` sorted by start."""
    out, pos, lines = [], 0, []
    for n, c in enumerate(cands, 1):
        a, b = c.start - chunk_char_start, c.end - chunk_char_start
        out.append(chunk_text[pos:a]); out.append(f"[{n}] "); out.append(chunk_text[a:b]); pos = b
        lines.append(f"[{n}] {c.text}")
    out.append(chunk_text[pos:])
    return "".join(out), "\n".join(lines)


@dataclass
class Shot:
    chunk: Chunk
    gold: list[Mention]            # gold mentions inside the chunk


def _example_a(shot: Shot, k: int) -> str:
    return f"### Example {k}\nText:\n{shot.chunk.text}\nAnswer:\n{json.dumps(dedupe_pairs(shot.gold), ensure_ascii=False)}\n"


def _example_b(shot: Shot, k: int) -> str:
    cands = sorted(shot.gold, key=lambda m: m.start)
    marked, lst = render_candidates(shot.chunk.text, shot.chunk.char_start, cands)
    ans = [{"id": i, "label": c.label} for i, c in enumerate(cands, 1)]
    return f"### Example {k}\nText:\n{marked}\nCandidates:\n{lst}\nAnswer:\n{json.dumps(ans)}\n"


def build_prefix(fmt: str, shots: Sequence[Shot]) -> str:
    """Instructions + few-shot examples: identical for every request of a run."""
    head = instruction_a() if fmt == "A" else instruction_b()
    ex = _example_a if fmt == "A" else _example_b
    body = "\n".join(ex(s, i) for i, s in enumerate(shots, 1))
    return head + ("\n" + body if body else "") + "\n"


def build_prompt_a(prefix: str, chunk: Chunk) -> str:
    return prefix + f"### Now the real input\nText:\n{chunk.text}\nAnswer:\n"


def build_prompt_b(prefix: str, chunk: Chunk, cands: Sequence[Mention]) -> str:
    marked, lst = render_candidates(chunk.text, chunk.char_start, sorted(cands, key=lambda m: m.start))
    return prefix + f"### Now the real input\nText:\n{marked}\nCandidates:\n{lst}\nAnswer:\n"


def to_messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": "You are a precise information-extraction engine."},
            {"role": "user", "content": prompt}]


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
_LABEL_ALIASES = {r: r for r in ROLES}
_LABEL_ALIASES.update({r.replace("_COMPANY", ""): r for r in ROLES if r.endswith("_COMPANY")})
_LABEL_ALIASES.update({"BUYER": "BUYING_COMPANY", "ACQUIRER": "BUYING_COMPANY", "SELLER": "SELLING_COMPANY",
                       "TARGET": "ACQUIRED_COMPANY", "REVENUE": "ANNUAL_REVENUES", "REVENUES": "ANNUAL_REVENUES"})


def canon_label(x) -> str | None:
    """Normalise a model-emitted label; returns None for unknown labels (counted as invalid items)."""
    if not isinstance(x, str):
        return None
    k = x.strip().upper().replace(" ", "_").replace("-", "_")
    if k == NONE_LABEL:
        return NONE_LABEL
    return _LABEL_ALIASES.get(k)


def _extract_list_text(raw: str) -> str | None:
    s = re.sub(r"```(?:json)?", "", raw).strip()
    a = s.find("[")
    if a < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(a, len(s)):
        ch = s[i]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
            continue
        if ch == '"': in_str = True
        elif ch == "[": depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[a:i + 1]
    return None            # unbalanced (typically truncated generation)


def parse_json_list(raw: str) -> list | None:
    """Return the parsed list, or None on FAILURE. A valid empty list ``[]`` is a success, not a failure."""
    t = _extract_list_text(raw)
    if t is None:
        return None
    for loader in (json.loads, ast.literal_eval):
        try:
            v = loader(t)
            return v if isinstance(v, list) else None
        except Exception:
            continue
    return None


def parse_format_a(raw: str) -> tuple[list[tuple[str, str]] | None, int]:
    """-> (pairs | None on failure, number of invalid items dropped)."""
    items = parse_json_list(raw)
    if items is None:
        return None, 0
    pairs, bad = [], 0
    for it in items:
        lab = canon_label(it.get("label")) if isinstance(it, dict) else None
        txt = it.get("text") if isinstance(it, dict) else None
        if isinstance(txt, str) and txt.strip() and lab in ROLES:
            pairs.append((txt, lab))
        else:
            bad += 1
    return pairs, bad


def parse_format_b(raw: str, n_cands: int) -> tuple[dict[int, str] | None, int]:
    items = parse_json_list(raw)
    if items is None:
        return None, 0
    out, bad = {}, 0
    for it in items:
        try:
            i, lab = int(it["id"]), canon_label(it["label"])
        except Exception:
            bad += 1; continue
        if lab is None or not (1 <= i <= n_cands):
            bad += 1; continue
        out[i] = lab
    return out, bad
