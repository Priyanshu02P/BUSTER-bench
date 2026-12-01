"""Sanity tests for drift.py (run: pytest buster_lib/utils/test_drift.py)."""
import numpy as np
from .data import Mention
from . import drift as DR


def M(s, e, lab): return Mention(s, e, "x", lab, None, "t")


def test_agreement_counts_and_ci():
    ref = {"d1": [M(0, 3, "BUYING_COMPANY"), M(5, 9, "SELLING_COMPANY"), M(11, 14, "ANNUAL_REVENUES")], "d2": [M(0, 2, "BUYING_COMPANY")]}
    oth = {"d1": [M(0, 3, "BUYING_COMPANY"), M(5, 9, "ACQUIRED_COMPANY"), M(20, 22, "ANNUAL_REVENUES")], "d2": [M(0, 2, "BUYING_COMPANY")]}
    arr = DR.mention_agreement_arrays(ref, oth, ["d1", "d2"])
    assert arr[0].tolist() == [1, 1, 1, 1]          # same / relabelled / lost / gained
    assert arr[1].tolist() == [1, 0, 0, 0]
    p, lo, hi = DR.agreement(arr, np.random.default_rng(0).integers(0, 2, size=(200, 2)))
    assert abs(p - 2 / 5) < 1e-9 and lo <= hi


def test_identical_runs_have_zero_drift():
    ref = {"d": [M(0, 3, "BUYING_COMPANY")]}
    arr = DR.mention_agreement_arrays(ref, ref, ["d"])
    assert DR.agreement(arr)[0] == 1.0
    idx = np.zeros((10, 1), dtype=int)
    assert DR.drift_diff(arr, arr, idx)[0] == 0.0


def test_token_drift_identical_and_shifted():
    p = {"d": np.array([[0.9, 0.1], [0.2, 0.8]])}
    q = {"d": np.array([[0.9, 0.1], [0.6, 0.4]])}
    a0 = DR.token_drift_arrays(p, p, ["d"]); a1 = DR.token_drift_arrays(p, q, ["d"])
    assert a0[0, 1] == 2 and a0[0, 2] < 1e-6
    assert a1[0, 1] == 1 and a1[0, 2] > 0
