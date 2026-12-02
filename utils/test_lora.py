"""Launcher fallback logic with a FAKE worker script (no GPU, no torch). The real worker is untested here."""
import json
import sys
import textwrap

import pytest

from . import lora as L
from .tagged import build_sft_examples
from .synthetic import make_synthetic_folds

FAKE = textwrap.dedent('''
    import argparse, json, sys
    from pathlib import Path
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--strategy"); ap.add_argument("--micro-batch", type=int)
    a = ap.parse_args(); cfg = json.load(open(a.config)); out = Path(cfg["out_dir"])
    plan = json.load(open(out / "plan.json"))            # {"fail": [[strategy, mb, kind], ...]}
    for s, mb, kind in plan["fail"]:
        if (s, mb) == (a.strategy, a.micro_batch):
            if kind == "oom":
                (out / "oom.json").write_text("{}"); print("[lora] CUDA OUT OF MEMORY"); sys.exit(17)
            if kind == "killed":
                import os, signal; os.kill(os.getpid(), signal.SIGKILL)
            print("Traceback: something else"); sys.exit(1)
    (out / "done.json").write_text(json.dumps({"steps": 1, "best_val_loss": 0.5, "strategy": a.strategy, "micro_batch": a.micro_batch}))
    print("[lora] done")
''')


def _run(tmp_path, monkeypatch, fail, n_gpus=2, **kw):
    fake = tmp_path / "fake_worker.py"; fake.write_text(FAKE)
    out = tmp_path / "out"; out.mkdir(); (out / "plan.json").write_text(json.dumps({"fail": fail}))
    monkeypatch.setattr(L, "_cmd", lambda st, mb, cp, n: [sys.executable, str(fake), "--config", str(cp), "--strategy", st, "--micro-batch", str(mb)])
    ex = build_sft_examples(sorted(next(iter(make_synthetic_folds().values())), key=lambda d: d.doc_id)[:3], 120, 30)
    return L.train_lora(L.LoraTrainConfig(), ex, ex[:2], out, n_gpus=n_gpus, stream=False, **kw)


def test_first_attempt_succeeds(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, [])
    assert r["strategy"] == "ddp" and r["micro_batch"] == 2 and [a["outcome"] for a in r["attempts"]] == ["ok"]


def test_oom_in_ddp_steps_down_micro_batch_then_model_parallel(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, [["ddp", 2, "oom"], ["ddp", 1, "oom"], ["model", 2, "oom"]])
    assert (r["strategy"], r["micro_batch"]) == ("model", 1)
    assert [(a["strategy"], a["micro_batch"], a["outcome"]) for a in r["attempts"]] == \
        [("ddp", 2, "oom"), ("ddp", 1, "oom"), ("model", 2, "oom"), ("model", 1, "ok")]


def test_host_oom_kill_counts_as_oom(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, [["ddp", 2, "killed"]])
    assert [a["outcome"] for a in r["attempts"]] == ["oom", "ok"] and r["micro_batch"] == 1


def test_non_oom_failure_stops_with_the_log_tail(tmp_path, monkeypatch):
    with pytest.raises(L.TrainingError, match="not an out-of-memory signal"):
        _run(tmp_path, monkeypatch, [["ddp", 2, "error"]])


def test_everything_oom_raises(tmp_path, monkeypatch):
    plan = [[s, mb, "oom"] for s in ("ddp", "model") for mb in (2, 1)]
    with pytest.raises(L.TrainingError, match="every attempt"):
        _run(tmp_path, monkeypatch, plan)


def test_single_gpu_skips_ddp(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, [], n_gpus=1)
    assert r["strategy"] == "model"


def test_estimate_and_merged_spec():
    assert "h" in L.estimate_training(4000, 1700, 900, 2)
    s = L.merged_spec("/tmp/merged", "lora-qwen2.5-3b")
    assert s.hf_id == "/tmp/merged" and s.max_new_tokens == 2048 and not s.quant4


def test_oom_evidence_of_earlier_attempts_is_kept(tmp_path, monkeypatch):
    r = _run(tmp_path, monkeypatch, [["ddp", 2, "oom"], ["ddp", 1, "oom"]])
    kept = sorted(p.name for p in (tmp_path / "out" / "logs").glob("*_prev_oom.json"))
    assert len(kept) == 2 and (r["strategy"], r["micro_batch"]) == ("model", 2)


def test_occupied_gpu_is_refused_not_tried(monkeypatch):
    monkeypatch.setattr(L, "_gpu_used_gib", lambda: [6.0, 0.2])
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    t = iter(range(0, 10000, 50)); monkeypatch.setattr(L.time, "time", lambda: next(t))
    with pytest.raises(L.TrainingError, match="GPU memory in use before the attempt"):
        L.wait_gpus_free(1.0, timeout_s=90)


def test_free_gpus_pass(monkeypatch):
    monkeypatch.setattr(L, "_gpu_used_gib", lambda: [0.3, 0.3])
    assert L.wait_gpus_free(1.0) == [0.3, 0.3]
