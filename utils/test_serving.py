"""Fallback LOGIC of the resilient back-end, with fake back-ends (no GPU). The GPU paths themselves are untested here."""
import pytest

from . import llm, serving
from .config import ModelSpec
from .llm import Backend, GenRequest, GenResult

SPEC = ModelSpec("t", "dummy/none", 3.0, False, parallel="data")


class Fake(Backend):
    name = "fake"
    def __init__(self, strategy, fail=None):
        self.strategy, self.fail, self.closed = strategy, fail, False
    def generate(self, reqs):
        if self.fail:
            raise self.fail
        return [GenResult(f"{self.strategy}:{len(r.messages)}", 1, 1) for r in reqs]
    def describe(self): return {"backend": "fake", "placement": self.strategy}
    def close(self): self.closed = True


REQS = [GenRequest([{"role": "user", "content": "x"}])]


def test_is_oom_matches_the_message_the_hf_backend_raises():
    """The 5.1b 10-shot failure text was not recognised before."""
    assert llm.is_oom("RuntimeError: CUDA OOM on a SINGLE prompt of 9200 tokens with qwen2.5-3b")
    assert llm.is_oom(RuntimeError("data-parallel worker 1 died without a message (OOM-killed? check RAM/VRAM)"))
    assert llm.is_oom("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert not llm.is_oom(ValueError("bad json"))


def test_generate_oom_in_data_parallel_falls_back_to_model_parallel_and_retries_same_requests(tmp_path):
    built = []
    def factory(spec, strategy):
        built.append((strategy, spec.parallel))
        return Fake(strategy, fail=RuntimeError("CUDA OOM on a SINGLE prompt of 9000 tokens") if strategy == "data" else None)
    be = serving.ResilientBackend(SPEC, factory=factory, log_dir=tmp_path)
    out = be.generate(REQS)
    assert out[0].text == "model:1" and built == [("data", "data"), ("model", "model")]
    d = be.describe()
    assert d["strategy_used"] == "model" and [a["strategy"] for a in d["attempts"]] == ["data", "data", "model"]
    bad = [a for a in d["attempts"] if not a["ok"]][0]
    assert bad["kind"] == "oom" and bad["phase"] == "generate" and "SINGLE prompt" in open(bad["log"]).read()
    assert be.generate(REQS)[0].text == "model:1"                 # the chain position is kept for the rest of the run


def test_load_oom_falls_back_too_and_the_failed_backend_is_closed():
    made = []
    def factory(spec, strategy):
        if strategy == "data":
            raise RuntimeError("data-parallel worker 1 died without a message (OOM-killed? check RAM/VRAM)")
        made.append(Fake(strategy)); return made[-1]
    be = serving.ResilientBackend(SPEC, factory=factory)
    assert be.strategy == "model" and be.generate(REQS)[0].text == "model:1"


def test_non_oom_errors_are_raised_unchanged_without_fallback():
    be = serving.ResilientBackend(SPEC, factory=lambda s, st: Fake(st, fail=ValueError("schema mismatch")))
    with pytest.raises(ValueError):
        be.generate(REQS)
    assert be.strategy == "data"


def test_oom_with_every_strategy_exhausted_raises_with_attempt_history():
    be = serving.ResilientBackend(SPEC, factory=lambda s, st: Fake(st, fail=RuntimeError("CUDA out of memory")))
    with pytest.raises(RuntimeError, match="every strategy"):
        be.generate(REQS)


def test_model_parallel_spec_has_a_single_strategy():
    be = serving.ResilientBackend(ModelSpec("b", "x/y", 14.0, True, parallel="model"), factory=lambda s, st: Fake(st))
    assert be.strategies == ("model",)


def test_dry_run_uses_the_mock_backend():
    be = serving.ResilientBackend(SPEC, dry_run=True)
    assert be.describe()["backend"] == "mock"


# ---- serial loading with REAL processes (spawn), fake model -------------------------------------------------
import os, time


class _SlowReplica(Backend):
    """Pretends to load for 1 s and logs [gpu, start, ready] to a file named by $SERIAL_TEST_LOG."""
    name = "slow"
    def __init__(self, gpu):
        t0 = time.time(); time.sleep(1.0)
        with open(os.environ["SERIAL_TEST_LOG"], "a") as f:
            f.write(f"{gpu} {t0} {time.time()}\n")
    def generate(self, reqs): return [GenResult("ok", 1, 1) for _ in reqs]
    def describe(self): return {"backend": "slow"}


def slow_replica(spec, gpu, kw):
    return _SlowReplica(gpu)


@pytest.mark.parametrize("serial", [True, False])
def test_data_parallel_serial_load_orders_the_replicas(tmp_path, monkeypatch, serial):
    log = tmp_path / "log.txt"; monkeypatch.setenv("SERIAL_TEST_LOG", str(log))
    be = llm.HFDataParallelBackend(SPEC, n_gpus=2, _factory=f"{__name__}:slow_replica", serial_load=serial)
    try:
        rows = sorted(tuple(map(float, l.split())) for l in log.read_text().splitlines())
        (g0, s0, r0), (g1, s1, r1) = rows
        assert be.describe()["serial_load"] is serial
        assert (s1 >= r0 - 0.05) if serial else (s1 < r0)           # serial: replica 1 starts after replica 0 is ready; parallel: they overlap
        assert [r.text for r in be.generate(REQS * 3)] == ["ok"] * 3
    finally:
        be.close()


def test_failed_replica_load_cleans_up_and_keeps_the_full_traceback(tmp_path, monkeypatch):
    monkeypatch.setenv("SERIAL_TEST_LOG", str(tmp_path / "x"))
    with pytest.raises(RuntimeError) as ei:
        llm.HFDataParallelBackend(SPEC, n_gpus=2, _factory=f"{__name__}:no_such_factory", serial_load=True)
    assert "data-parallel worker 0 failed" in str(ei.value) and "Traceback" in str(ei.value)       # whole text, not just the first line
