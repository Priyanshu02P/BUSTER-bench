"""Tests for rank_stability.py (gates G2/G3 of spec 09). Run from the repo root: pytest utils"""
import json

import numpy as np
import pytest

from . import rank_stability as RS
from . import stats
from .config import Workspace
from .data import Mention, get_splits
from .runs import save_run
from .synthetic import make_synthetic_folds


def _docs():
    return get_splits(make_synthetic_folds(n_train=30, n_val=9, n_test=40), True)[2]


def _noisy(docs, drop_every, relabel_every=0, seed=0):
    """Gold with every k-th mention dropped and some relabelled: a fake system of controllable quality."""
    out, i = {}, 0
    for d in docs:
        ms = []
        for m in d.mentions:
            i += 1
            if drop_every and i % drop_every == 0:
                continue
            lab = "SELLING_COMPANY" if relabel_every and i % relabel_every == 0 else m.label
            ms.append(Mention(m.start, m.end, m.text, lab))
        out[d.doc_id] = ms
    return out


@pytest.fixture()
def repo(tmp_path):
    """A fake repo with two source workspaces and a panel file."""
    docs = _docs()
    ws_a = Workspace(tmp_path / "notebooks" / "src_a" / "workspace")
    ws_b = Workspace(tmp_path / "notebooks" / "src_b" / "workspace")
    ids = [d.doc_id for d in docs]
    save_run(ws_a, "sys_good", _noisy(docs, 5), {}, ids)
    save_run(ws_a, "sys_mid", _noisy(docs, 3, 7), {}, ids)
    save_run(ws_b, "enc_s1", _noisy(docs, 4, 0), {}, ids)
    save_run(ws_b, "enc_s2", _noisy(docs, 6, 0), {}, ids)
    panels = {"panels": {
        "S": {"docs": "sample", "systems": [
            {"name": "good", "runs": ["sys_good"], "source": "src_a", "family": "llm"},
            {"name": "mid", "runs": ["sys_mid"], "source": "src_a", "family": "llm"},
            {"name": "enc", "runs": ["enc_s1", "enc_s2"], "source": "src_b", "family": "encoder"}]},
        "F": {"docs": "sample", "systems": ["S:*"]}}}
    (tmp_path / "panels.json").write_text(json.dumps(panels))
    return tmp_path, docs


def test_preflight_lists_missing(repo):
    root, _ = repo
    panels = RS.load_panels(root / "panels.json")
    assert [s.name for s in panels["F"].systems] == ["good", "mid", "enc"]
    RS.preflight(panels, root)
    (root / "notebooks" / "src_b" / "workspace" / "runs" / "enc_s2" / "meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="enc_s2"):
        RS.preflight(panels, root)


def test_score_contrast_null_and_alignment(repo, tmp_path):
    root, docs = repo
    panels = RS.load_panels(root / "panels.json")
    ws = Workspace(tmp_path / "nb" / "workspace")
    assert RS.copy_runs(panels, root, ws) == 4 and RS.copy_runs(panels, root, ws) == 0
    scored = [RS.score_system(ws, s, docs, ["exact_typed", "unique_typed", "D1", "D2"]) for s in panels["S"].systems]
    assert len(scored[2].counts["exact_typed"]) == 2                      # two seeds
    idx = stats.bootstrap_indices(len(docs), 400)
    cache = RS.ReplicateCache(idx)
    # null check (gate G3): a system against itself gives contrast 0 and p = 1
    t0 = RS.contrast_table([scored[0], RS.ScoredSystem("copy", "llm", scored[0].doc_ids, scored[0].counts)],
                           [("exact_typed", "unique_typed")], cache)
    assert t0["contrast"].abs().max() == 0 and (t0["contrast_lo"] == 0).all() and t0["p"].iloc[0] == 1.0
    tab = RS.add_tiers(RS.contrast_table(scored, RS.FAMILY_D[:1] + [("exact_typed", "unique_typed")], cache))
    assert len(tab) == 3 * 2 and set(tab["pair_type"]) == {"within-llm", "cross-family"}
    assert RS.reversal_verdict(tab, False).startswith("NO VERDICT")
    # mean over seeds equals stats.ci point
    assert abs(RS.point(scored[2], "exact_typed") - stats.ci(scored[2].counts["exact_typed"], idx).point) < 1e-12
    # misaligned document lists are refused
    bad = RS.ScoredSystem("bad", "llm", scored[0].doc_ids[::-1], scored[0].counts)
    with pytest.raises(AssertionError):
        RS.contrast_table([scored[0], bad], [("exact_typed", "unique_typed")], cache)


def test_coverage_check_refuses_unprocessed_docs(repo, tmp_path):
    root, docs = repo
    ws = Workspace(tmp_path / "w2")
    save_run(ws, "partial", _noisy(docs, 5), {}, [d.doc_id for d in docs[:-1]])
    with pytest.raises(ValueError, match="did not process"):
        RS.load_run_checked(ws, "partial", docs)


def test_bh_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.5])
    adj, rej = RS.bh_fdr(p, 0.05)
    # hand-computed: sorted 0.005,0.01,0.03,0.04,0.5 -> 0.025,0.025,0.05,0.05,0.5
    assert np.allclose(adj, [0.025, 0.05, 0.05, 0.025, 0.5]) and rej.tolist() == [True, True, True, True, False]


def test_kendall_matches_scipy():
    from scipy.stats import kendalltau
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 4, 9).astype(float); y = rng.integers(0, 4, 9).astype(float)
        ref = kendalltau(x, y, variant="b").statistic
        got = RS.kendall_tau_b(x, y)[0]
        assert (np.isnan(ref) and np.isnan(got)) or abs(ref - got) < 1e-12


def test_bootstrap_p_floor_and_prefix():
    assert RS.bootstrap_p(np.ones(1000)) == 0.001          # all replicates positive -> floored at 1/B
    assert RS.bootstrap_p(np.zeros(10)) == 1.0
    assert RS.index_prefix_ok(37, 3000, 1000)


def test_verdict_rules():
    import pandas as pd
    base = dict(tier2_significant=[False, False], contrast_halfwidth=[0.01, 0.02])
    assert RS.reversal_verdict(pd.DataFrame(base), True) == "NOT SUPPORTED"
    assert RS.reversal_verdict(pd.DataFrame({**base, "contrast_halfwidth": [0.01, 0.05]}), True) == "UNDECIDED"
    assert RS.reversal_verdict(pd.DataFrame({**base, "tier2_significant": [True, False]}), True) == "SUPPORTED"
    assert RS.reversal_verdict(pd.DataFrame(base), None).startswith("UNDECIDED")


def test_disagreement_cases_shape(repo, tmp_path):
    root, docs = repo
    panels = RS.load_panels(root / "panels.json")
    ws = Workspace(tmp_path / "w3"); RS.copy_runs(panels, root, ws)
    scored = [RS.score_system(ws, s, docs, ["exact_typed", "D1"]) for s in panels["S"].systems]
    dis = RS.disagreement_cases(scored, "D1", "exact_typed")
    assert set(["doc_id", "A", "B"]).issubset(dis.columns) or dis.empty
    ctx = RS.context_table(scored, docs, reference="good")
    assert ctx.loc[ctx.system == "good", "agreement_with_good"].iloc[0] == 1.0
