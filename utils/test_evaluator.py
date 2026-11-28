import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from buster_lib.synthetic import make_synthetic_folds
from buster_lib.data import get_splits, Mention
from buster_lib import evaluator as ev, stats

def _docs():
    f = make_synthetic_folds(n_train=30, n_val=9, n_test=20)
    return get_splits(f, True)[2]

def test_gold_vs_gold():
    ev.selftest(_docs())

def test_error_taxonomy_counts_everything():
    docs = _docs(); d = docs[0]; m = d.mentions
    preds = {d.doc_id: [Mention(m[0].start, m[0].end, m[0].text, "SELLING_COMPANY"),      # wrong role
                         Mention(m[1].start, m[1].end - 2, m[1].text[:-2], m[1].label),    # boundary
                         Mention(0, 3, "xyz", "BUYING_COMPANY")]}                          # spurious
    e = ev.error_breakdown(preds, [d])
    assert e["wrong_role"] == 1 and e["boundary"] == 1 and e["spurious"] == 1
    assert e["missed"] == len(m) - 2 and e["n_gold"] == len(m)

def test_bootstrap_is_paired_and_deterministic():
    docs = _docs()
    gold = {x.doc_id: list(x.mentions) for x in docs}
    c = ev.score(gold, docs).counts
    idx = stats.bootstrap_indices(len(docs), 200)
    assert np.allclose(stats.replicate_metric(c, idx), 1.0)
    pd_ = stats.paired_diff(c, c, idx)
    assert pd_.point == 0 and pd_.lo == 0 and pd_.hi == 0
    assert (stats.bootstrap_indices(len(docs), 50) == stats.bootstrap_indices(len(docs), 50)).all()

def test_unique_protocol_ignores_duplicates():
    docs = _docs(); d = docs[0]
    dup = {d.doc_id: [Mention(m.start, m.end, m.text, m.label) for m in d.mentions] * 2}
    s = ev.score(dup, [d], "unique", True)
    assert s.totals[1] == 0 and s.totals[2] == 0
