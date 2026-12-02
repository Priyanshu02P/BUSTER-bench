"""Selective (labelled-positions-only, sliced) loss of lora_worker == the Hugging Face loss, values and gradients. Tiny Qwen2 on CPU."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from . import lora_worker as W


def _model(targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg)
    return get_peft_model(m, LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM", target_modules=list(targets)))


def _batch():
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 300, (2, 40), generator=g)
    att = torch.ones_like(ids); att[1, 33:] = 0                       # padded second row
    lab = ids.clone(); lab[:, :15] = -100; lab[1, 33:] = -100
    return ids, att, lab


@pytest.mark.parametrize("slice_len", [1000, 7])
def test_selective_loss_matches_hf_value_and_gradients(monkeypatch, slice_len):
    monkeypatch.setattr(W, "LOSS_SLICE", slice_len)
    monkeypatch.setattr(W.selective_ce, "__defaults__", (slice_len,))
    m = _model(); m.train()
    ids, att, lab = _batch()
    ref = W.make_loss_module(m, torch, chunked=False)
    new = W.make_loss_module(m, torch, chunked=True)
    l_ref = ref(ids, att, lab); l_ref.backward()
    g_ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}
    m.zero_grad()
    l_new = new(ids, att, lab); l_new.backward()
    assert torch.allclose(l_ref, l_new, atol=1e-5), (float(l_ref), float(l_new))
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert torch.allclose(g_ref[n], p.grad, atol=1e-5, rtol=1e-4), n


def test_no_target_positions_gives_zero_loss():
    m = _model(); ids, att, _ = _batch()
    lab = torch.full_like(ids, -100)
    assert float(W.make_loss_module(m, torch, chunked=True)(ids, att, lab).detach()) == 0.0


def test_attn_only_has_fewer_trainable_parameters_than_all():
    n = lambda mm: sum(p.numel() for p in mm.parameters() if p.requires_grad)
    assert n(_model(("q_proj", "k_proj", "v_proj", "o_proj"))) < n(_model(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")))


def test_gradient_checkpointing_is_skipped_in_eval_mode():
    """Regression: the probe used to run before model.train(). In eval mode HF does not checkpoint, so the probe measured a pass that
    stores every layer's activations (several GiB at 1.8k tokens) which real training never does."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1))
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
    calls = []
    for layer in m.model.layers:
        f = layer._gradient_checkpointing_func
        layer._gradient_checkpointing_func = (lambda f: lambda *a, **k: (calls.append(1), f(*a, **k))[1])(f)
    ids = torch.randint(0, 50, (1, 8))
    m.eval(); m(input_ids=ids, labels=ids).loss.backward()
    assert not calls
    m.train(); m(input_ids=ids, labels=ids).loss.backward()
    assert len(calls) == 2
