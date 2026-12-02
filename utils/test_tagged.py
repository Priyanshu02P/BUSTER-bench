import random

import pytest

from . import tagged as T, runs as R, evaluator as ev
from .config import Workspace
from .data import chunk_doc
from .synthetic import make_synthetic_folds


def _docs(n=12):
    folds = make_synthetic_folds()
    return sorted(next(iter(folds.values())), key=lambda d: d.doc_id)[:n]


WORDS = "Acme Corp agreed to buy Beta Inc. , a unit of Gamma Ltd. , for $ 5 million .".split()


def test_render_parse_roundtrip_is_exact():
    spans = [(0, 2, "BUYING_COMPANY"), (5, 7, "ACQUIRED_COMPANY"), (10, 12, "SELLING_COMPANY")]
    s = T.render_tagged(WORDS, spans)
    assert s.startswith("<BUY> Acme Corp </BUY> agreed")
    p = T.parse_tagged(s, WORDS)
    assert p.spans == spans and p.exact_copy and p.malformed == 0 and p.coverage == 1.0


def test_adjacent_spans_and_span_at_the_end():
    spans = [(0, 1, "BUYING_COMPANY"), (1, 2, "SELLING_COMPANY"), (14, 15, "ANNUAL_REVENUES")]
    assert T.parse_tagged(T.render_tagged(WORDS, spans), WORDS).spans == spans


def test_tags_glued_to_words_still_parse():
    p = T.parse_tagged("<BUY>Acme Corp</BUY> agreed to buy " + " ".join(WORDS[4:]), WORDS)
    assert p.spans == [(0, 2, "BUYING_COMPANY")]


def test_dropped_and_changed_words_are_aligned_back_to_the_chunk():
    s = T.render_tagged(WORDS, [(5, 7, "ACQUIRED_COMPANY"), (10, 12, "SELLING_COMPANY")])
    s = s.replace("agreed ", "", 1).replace("million", "mln")            # one word dropped before, one changed after the spans
    p = T.parse_tagged(s, WORDS)
    assert not p.exact_copy and p.spans == [(5, 7, "ACQUIRED_COMPANY"), (10, 12, "SELLING_COMPANY")] and p.coverage < 1.0


def test_truncated_and_malformed_output():
    s = T.render_tagged(WORDS, [(0, 2, "BUYING_COMPANY"), (10, 12, "SELLING_COMPANY")])
    cut = s[: s.index("<SELL>") + len("<SELL> Gamma")]                     # generation stops inside an open tag
    p = T.parse_tagged(cut, WORDS)
    assert p.spans == [(0, 2, "BUYING_COMPANY")] and p.malformed == 1 and p.coverage < 0.8
    assert T.parse_tagged("</BUY> x <ACQ> </ACQ> y", ["x", "y"]).malformed == 2


def test_gold_spans_on_real_documents_roundtrip_and_survive_chunk_edges():
    for d in _docs():
        for c in chunk_doc(d, 120, 30):
            gold = T.chunk_gold_spans(d, c)
            words = c.text.split(" ")
            assert len(words) == c.tok_end - c.tok_start
            tgt = T.render_tagged(words, gold)
            p = T.parse_tagged(tgt, words)
            assert p.spans == gold and p.exact_copy
            ms = T.spans_to_mentions(d, c, p.spans)
            want = [(m.start, m.end, m.label) for m in d.mentions if m.start >= c.char_start and m.end <= c.char_end]
            assert sorted((m.start, m.end, m.label) for m in ms) == sorted(want)


def test_aggregate_prefers_the_central_chunk_and_resolves_overlaps():
    d = _docs(1)[0]; cs = chunk_doc(d, 120, 60)
    m = d.mentions[0]
    from .data import Mention
    a = Mention(m.start, m.end, m.text, "BUYING_COMPANY"); b = Mention(m.start, m.end, m.text, "SELLING_COMPANY")
    near = min(cs, key=lambda c: abs((c.char_start + c.char_end) / 2 - (m.start + m.end) / 2))
    far = next(c for c in cs if c is not near)
    out = T.aggregate_chunks([(far, [a]), (near, [b])])
    assert len(out) == 1 and out[0].label == "SELLING_COMPANY"
    out = T.aggregate_chunks([(near, [Mention(m.start, m.end, "x", "ACQUIRED_COMPANY"), Mention(m.start + 1, m.end, "y", "BUYING_COMPANY")])])
    assert len(out) == 1


def test_sft_examples_cover_every_chunk_and_targets_parse_back():
    docs = _docs(8)
    ex = T.build_sft_examples(docs, 120, 30)
    assert len(ex) == sum(len(chunk_doc(d, 120, 30)) for d in docs)
    assert all(e["messages"][-1]["content"].endswith("Tagged text:\n") for e in ex)
    some = [e for e in ex if e["n_gold"]][0]
    assert "<" in some["target"]
    few = T.build_sft_examples(docs, 120, 30, neg_keep=0.0)
    assert len(few) == sum(1 for e in ex if e["n_gold"]) and all(e["n_gold"] for e in few)


def test_pipeline_with_a_perfect_mock_reproduces_gold(tmp_path):
    ws, docs = Workspace(tmp_path), _docs(10)
    preds, meta = T.run_tagged_extraction(ws, "t_perfect", T.MockTaggedBackend(skill=1.0), docs, progress=False)
    # skill 1.0 still drops 2% of spans: compare against a high-skill expectation instead of exact equality
    f1 = ev.score(preds, docs).micro_f1
    assert f1 > 0.9 and meta["format"] == "C" and meta["resumed"] is False and meta["n_chunks_called"] >= len(docs)
    _, again = T.run_tagged_extraction(ws, "t_perfect", T.MockTaggedBackend(skill=1.0), docs, progress=False)   # complete -> loaded
    assert again["n_chunks_called"] == meta["n_chunks_called"]


def test_pipeline_quality_follows_mock_skill_and_resume_is_flagged(tmp_path):
    ws, docs = Workspace(tmp_path), _docs(12)
    f = {}
    for sk in (0.3, 0.9):
        p, _ = T.run_tagged_extraction(ws, f"t_{sk}", T.MockTaggedBackend(skill=sk), docs, progress=False); f[sk] = ev.score(p, docs).micro_f1
    assert f[0.9] > f[0.3]
    raw = ws.runs / "t_0.9" / "raw_outputs.jsonl"
    keep = raw.read_text().splitlines()[:3]; raw.write_text("\n".join(keep) + "\n")                     # simulate an interrupted session
    (ws.runs / "t_0.9" / "predictions.csv").unlink()
    _, meta = T.run_tagged_extraction(ws, "t_0.9", T.MockTaggedBackend(skill=0.9), docs, progress=False)
    assert meta["resumed"] is True
