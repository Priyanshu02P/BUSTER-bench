import math
import pytest
from . import cost as K


def _m(kind, n_docs, wall, units, arm="a"):
    return K.Measurement(arm, kind, n_docs, wall, units)


def test_cost_per_1000_docs_and_ratio_price_cancels_for_same_hardware():
    llm = _m("llm", 100, 2080.0, 2)                  # 20.8 s/doc on 2 GPUs  (the 5.1b HF run)
    enc = _m("encoder_gpu", 100, 2.0, 1)             # 0.02 s/doc on 1 GPU
    assert llm.unit_seconds_per_doc == pytest.approx(41.6) and enc.unit_seconds_per_doc == pytest.approx(0.02)
    c = K.usd_per_1000(llm, "on-demand (mid)")
    assert c == pytest.approx(41.6 * 1000 / 3600 * 0.50)
    t = K.cost_table({"hf": llm}, {"rob": enc})
    ratios = t[t.arm == "hf"]["x rob"].tolist()
    assert all(r == pytest.approx(2080.0) for r in ratios)        # identical in every price scenario


def test_cpu_scenario_uses_the_cpu_price():
    cpu = _m("encoder_cpu", 10, 20.0, 4)
    assert K.usd_per_1000(cpu, "spot (low)") == pytest.approx(8.0 * 1000 / 3600 * 0.015)


def test_break_even():
    fixed = K.encoder_fixed_cost(1750, 2, "on-demand (mid)", annotation_usd_per_doc=0.0)
    assert fixed == pytest.approx(1750 * 2 / 3600 * 0.5)
    assert K.break_even_docs(fixed, 0.00001, 0.0005) == pytest.approx(fixed / 0.00049)
    assert math.isinf(K.break_even_docs(5.0, 0.001, 0.0005))     # the "dear" model is cheaper per doc: never breaks even


def test_gpus_allocated_prefers_explicit_value():
    assert K.gpus_allocated({"n_gpus": 2, "serving": {"n_replicas": 1}}) == 2
    assert K.gpus_allocated({"serving": {"tensor_parallel": 2}}) == 2
    assert K.gpus_allocated({"serving": {"n_replicas": 2}}) == 2
    assert K.gpus_allocated({"serving": {"placement": "model_parallel:balanced", "devices_used": ["0", "1"]}}) == 2


def test_spread():
    s = K.spread([10, 11, 12])
    assert s["mean"] == 11 and s["rel_range"] == pytest.approx(2 / 11)


def test_verdict_13_three_way():
    assert K.verdict_13(554, 20, 24)["verdict"] == "SUPPORTED"                  # 23-28x shrink, ratio 20-24 > 10
    assert K.verdict_13(554, 5, 6)["verdict"] == "NOT SUPPORTED"                # ratio falls to <= 10x: the "stays above 10x" half fails
    assert K.verdict_13(554, 80, 90)["verdict"] == "NOT SUPPORTED"              # shrink only 6-7x
    v = K.verdict_13(554, 45, 70)                                                # shrink 7.9-12.3: depends on which repeat
    assert v["verdict"] == "UNDECIDED" and v["shrink_ge_10x"] == "undecided" and v["stays_above_10x"] == "pass"
    u = K.verdict_13(100, 9, 12)                                                 # both halves straddle their threshold -> UNDECIDED, not a guess
    assert u["verdict"] == "UNDECIDED" and u["stays_above_10x"] == "undecided" and u["shrink_ge_10x"] == "undecided"
    assert K.verdict_13(100, 8, 9.5)["verdict"] == "NOT SUPPORTED"                # ratio <= 10x even for the slowest repeat
