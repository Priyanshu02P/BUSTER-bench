"""Tests for the few-shot input cap (llm.fit_messages) and the per-run output statistics (runs.raw_output_stats)."""
import json
import math

from . import llm, runs as R
from .config import Workspace, shots_curve_spec, MODEL_SWEEP, LLM


def _msgs(n_shots: int, words_per_shot: int = 100):
    ex = "".join(f"### Example {i}\nText:\n{'w ' * words_per_shot}\nAnswer:\n[]\n" for i in range(1, n_shots + 1))
    user = "instructions words here\n" + ex + "### Now the real input\nText:\n" + "c " * 50 + "\nAnswer:\n"
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": user}]


def _count(messages) -> int:                                   # one 'token' per whitespace-separated word
    return sum(len(m["content"].split()) for m in messages)


def test_cap_drops_whole_examples_from_the_end():
    m = _msgs(5)                                               # ~ 5 * 105 + 60 words
    out, kept = llm.fit_messages(m, _count, 330)
    assert kept == 2 and _count(out) <= 330
    assert "### Example 2" in out[-1]["content"] and "### Example 3" not in out[-1]["content"]
    assert out[-1]["content"].endswith("Answer:\n") and "### Now the real input" in out[-1]["content"]


def test_uncapped_keeps_everything_and_reports_the_count():
    m = _msgs(5)
    out, kept = llm.fit_messages(m, _count, None)
    assert out is m and kept == 5                              # used to be None before 5.1b
    assert llm.fit_messages(_msgs(0), _count, None)[1] == 0    # zero-shot prompt
    assert llm.fit_messages(_msgs(20), _count, None)[1] == 20


def test_nominal_five_shots_collapse_under_a_cap_but_not_without_one():
    """The 1.1 situation in miniature: with a cap that fits ~2 shots, 3 / 5 / 10 / 20 shots are the SAME prompt."""
    kept_capped = {k: llm.fit_messages(_msgs(k), _count, 330)[1] for k in (1, 3, 5, 10, 20)}
    assert kept_capped == {1: 1, 3: 2, 5: 2, 10: 2, 20: 2}
    kept_free = {k: llm.fit_messages(_msgs(k), _count, None)[1] for k in (1, 3, 5, 10, 20)}
    assert kept_free == {1: 1, 3: 3, 5: 5, 10: 10, 20: 20}


def test_prompt_without_marker_is_untouched():
    m = [{"role": "user", "content": "hello"}]
    assert llm.fit_messages(m, _count, 3) == (m, None)


def test_shots_curve_spec_lifts_the_cap_only():
    base = next(s for s in MODEL_SWEEP if s.key == "qwen2.5-3b")
    assert base.max_input_tokens == 3072 and base.max_new_tokens == 256
    s = shots_curve_spec(base)
    assert s.max_input_tokens is None and s.max_new_tokens is None
    assert (s.key, s.hf_id, s.parallel, s.quant4, s.batch_size, s.precision) == (base.key, base.hf_id, base.parallel, base.quant4, base.batch_size, base.precision)


def test_raw_output_stats(tmp_path):
    ws = Workspace(tmp_path)
    d = R.run_dir(ws, "r1")
    recs = [{"key": "docA::0", "text": "[]", "n_in": 1000, "n_out": 768, "shots_kept": 5},
            {"key": "docA::1", "text": "[]", "n_in": 1200, "n_out": 100, "shots_kept": 5},
            {"key": "docZ::0", "text": "[]", "n_in": 9999, "n_out": 768, "shots_kept": 1},      # not a document of this run -> ignored
            {"key": "docB::0", "text": "[]", "n_in": 0, "n_out": 0, "skipped": True}]
    (d / "raw_outputs.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (d / "meta.json").write_text(json.dumps({"doc_ids_covered": ["docA", "docB"], "serving": {"max_new_tokens": 768},
                                              "shots_kept_hist": {"5": 2}}))
    st = R.raw_output_stats(ws, "r1")
    assert st["n_chunks"] == 2 and st["tokens_in_mean"] == 1100 and st["tokens_out_mean"] == 434
    assert st["share_at_cap"] == 0.5 and st["shots_kept_mean"] == 5 and st["max_new_tokens"] == 768
    (d / "meta.json").write_text(json.dumps({"doc_ids_covered": ["docA"], "serving": {}}))          # unknown cap (mock back-end)
    assert math.isnan(R.raw_output_stats(ws, "r1")["share_at_cap"])
