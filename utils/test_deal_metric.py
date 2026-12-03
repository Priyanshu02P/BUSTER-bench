"""Tests for deal_metric.py (gate G2 of spec 09). Run from the repo root: pytest utils"""
import numpy as np

from . import deal_metric as DM
from . import stats
from .data import Doc, Mention, get_splits
from .synthetic import make_synthetic_folds


def _docs():
    return get_splits(make_synthetic_folds(n_train=30, n_val=9, n_test=20), True)[2]


def _doc(doc_id, mentions):
    return Doc(doc_id, [], [], "", [Mention(0, len(t), t, lab) for t, lab in mentions])


def test_deal_key_strips_suffix_and_article():
    assert DM.deal_key("The Acme Holdings, Inc.") == "acme holdings"
    assert DM.deal_key("Borealis S.p.A.") == "borealis"
    assert DM.deal_key("Kestrel Co. Ltd.") == "kestrel"
    assert DM.deal_key("Inc.") == "inc"                     # never stripped to nothing
    assert DM.deal_key("Acme Group") == "acme group"        # 'group' is part of the name


def test_alias_merge_prefix_and_transitive():
    cl = DM.cluster_keys(["acme", "acme technologies", "zenith"])
    assert sorted(c.key for c in cl) == ["acme technologies", "zenith"]
    assert len(DM.cluster_keys(["acme", "acme technologies"], alias=False)) == 2
    assert not DM.is_prefix_related("acme tech", "acme holdings")


def test_gold_vs_gold_is_one_and_selftest():
    docs = _docs()
    DM.selftest(docs)
    gold = {d.doc_id: list(d.mentions) for d in docs}
    c = DM.deal_counts_slots(gold, docs)
    assert c.shape == (len(docs), 3, 3)
    assert stats.micro_f1_stat(c.sum(axis=0, keepdims=True))[0] == 1.0
    for slots in (DM.SLOTS, DM.CORE_SLOTS):
        s = DM.deal_counts_strict(gold, docs, slots)
        assert s.shape == (len(docs), 1, 3) and DM.strict_acc_stat(s.sum(axis=0, keepdims=True))[0] == 1.0


def test_empty_and_missing_documents():
    d = _doc("d1", [("Acme Inc.", "BUYING_COMPANY"), ("Zenith", "ACQUIRED_COMPANY")])
    c = DM.deal_counts_slots({}, [d])                       # document absent from preds -> all missed
    assert c[0, :, 0].sum() == 0 and c[0, :, 2].sum() == 2 and c[0, :, 1].sum() == 0
    assert DM.deal_counts_strict({}, [d])[0, 0].tolist() == [0, 1, 0]
    empty_doc = _doc("d2", [("Baker LLP", "LEGAL_CONSULTING_COMPANY")])   # no deal slot filled
    assert DM.deal_counts_strict({}, [empty_doc])[0, 0].tolist() == [1, 0, 0]   # empty equals empty


def test_alias_and_suffix_count_as_match():
    d = _doc("d1", [("Acme Technologies Inc.", "BUYING_COMPANY"), ("Zenith Labs", "ACQUIRED_COMPANY"),
                    ("Orion plc", "SELLING_COMPANY")])
    p = {"d1": [Mention(0, 4, "Acme", "BUYING_COMPANY"), Mention(0, 1, "the Zenith Labs Ltd", "ACQUIRED_COMPANY"),
                Mention(0, 1, "Orion", "SELLING_COMPANY")]}
    assert DM.deal_counts_slots(p, [d])[0].tolist() == [[1, 0, 0]] * 3
    assert DM.deal_counts_strict(p, [d])[0, 0, 0] == 1
    # without alias merge 'acme' still matches 'acme technologies' through the prefix rule of match_clusters
    assert DM.deal_counts_slots(p, [d], alias=False)[0, 0].tolist() == [1, 0, 0]


def test_extra_entity_breaks_strict_but_not_d1_recall():
    d = _doc("d1", [("Acme", "BUYING_COMPANY"), ("Zenith", "ACQUIRED_COMPANY")])
    p = {"d1": [Mention(0, 1, "Acme", "BUYING_COMPANY"), Mention(0, 1, "Zenith", "ACQUIRED_COMPANY"),
                Mention(0, 1, "Helix", "ACQUIRED_COMPANY")]}
    c = DM.deal_counts_slots(p, [d])
    assert c[0, :, 0].sum() == 2 and c[0, :, 1].sum() == 1 and c[0, :, 2].sum() == 0
    assert DM.deal_counts_strict(p, [d])[0, 0, 0] == 0
    assert DM.deal_counts_strict(p, [d], DM.CORE_SLOTS)[0, 0, 0] == 0


def test_stoplist_and_role_filter():
    d = _doc("d1", [("Acme", "BUYING_COMPANY"), ("the Company", "ACQUIRED_COMPANY"), ("$5 million", "ANNUAL_REVENUES")])
    deal = DM.build_deal(d.mentions)
    assert [c.key for c in deal["BUYING_COMPANY"]] == ["acme"] and deal["ACQUIRED_COMPANY"] == []
    assert set(deal) == set(DM.SLOTS)


def test_docs_with_all_slots_and_alias_report():
    full = _doc("a", [("Acme", "BUYING_COMPANY"), ("Zenith", "ACQUIRED_COMPANY"), ("Orion", "SELLING_COMPANY")])
    part = _doc("b", [("Acme", "BUYING_COMPANY"), ("Acme Technologies", "BUYING_COMPANY")])
    assert DM.docs_with_all_slots([full, part]).tolist() == [True, False]
    summ, pairs = DM.alias_report([full, part])
    assert summ["BUYING_COMPANY"]["merges"] == 1 and len(pairs) == 1
    assert summ["SELLING_COMPANY"]["share_docs_empty"] == 0.5


def test_strict_stat_replicates():
    s = np.array([[[1, 0, 0]], [[0, 1, 0]], [[1, 0, 0]], [[1, 0, 0]]])
    idx = stats.bootstrap_indices(4, 50)
    r = stats.replicate_metric(s, idx, DM.strict_acc_stat)
    assert r.shape == (50,) and ((0 <= r) & (r <= 1)).all()
    assert DM.strict_acc_stat(s.sum(axis=0, keepdims=True))[0] == 0.75
