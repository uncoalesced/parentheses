"""Unit tests for checkpoint loading, config inference, session edge cases, and CLI plumbing."""

from __future__ import annotations

import pytest
import torch

from parentheses import SlabConfig
from parentheses.checkpoint import load_model, load_state, save_safetensors, sha256_file
from parentheses.session import ChatSession

from test_slab_v4 import TINY, tiny_model


def test_safetensors_round_trip_preserves_tied_head_and_logits(tmp_path):
    pytest.importorskip("safetensors")
    model = tiny_model(31).float().eval()
    ckpt = tmp_path / "tiny.safetensors"
    save_safetensors(model, ckpt)

    raw_state, meta = load_state(ckpt)
    assert "head.weight" not in raw_state
    assert meta == {}

    reloaded = load_model(ckpt, device="cpu", chunk_size=TINY.chunk_size, eot_token_id=TINY.eot_token_id)
    assert reloaded.head.weight is reloaded.tok_emb.weight
    assert reloaded.cfg.n_layer == TINY.n_layer
    assert reloaded.cfg.n_head == TINY.n_head
    assert reloaded.cfg.n_embd == TINY.n_embd
    assert reloaded.cfg.vocab_size == TINY.vocab_size

    ids = torch.randint(2, TINY.vocab_size, (2, 19))
    with torch.no_grad():
        assert torch.allclose(model(ids), reloaded(ids), atol=0.0, rtol=0.0)


def test_legacy_pt_checkpoint_loads_with_safe_unpickler_and_omitted_head(tmp_path):
    model = tiny_model(32).float().eval()
    # Save without head.weight to verify tied-head restoration on meta-device load.
    state_no_head = {k: v for k, v in model.state_dict().items() if k != "head.weight"}
    ckpt = tmp_path / "legacy.pt"
    torch.save({"model": state_no_head, "step": 100, "tokenizer": "v3_32k"}, ckpt)

    state, meta = load_state(ckpt)
    assert meta == {"step": 100, "tokenizer": "v3_32k"}
    assert "tok_emb.weight" in state and "head.weight" not in state

    reloaded = load_model(ckpt, device="cpu", chunk_size=TINY.chunk_size, eot_token_id=TINY.eot_token_id)
    assert reloaded.head.weight is reloaded.tok_emb.weight
    ids = torch.randint(2, TINY.vocab_size, (2, 19))
    with torch.no_grad():
        assert torch.allclose(model(ids), reloaded(ids), atol=0.0, rtol=0.0)

    reloaded_bf16 = load_model(ckpt, device="cpu", dtype=torch.bfloat16, chunk_size=TINY.chunk_size)
    assert reloaded_bf16.head.weight is reloaded_bf16.tok_emb.weight
    assert reloaded_bf16.tok_emb.weight.dtype == torch.bfloat16
    assert len(sha256_file(ckpt)) == 64


def test_from_state_dict_validates_and_accepts_overrides():
    with pytest.raises(ValueError, match="tok_emb.weight"):
        SlabConfig.from_state_dict({})
    with pytest.raises(ValueError, match="blocks"):
        SlabConfig.from_state_dict({"tok_emb.weight": torch.zeros(32, 16)})

    model = tiny_model(33)
    cfg = SlabConfig.from_state_dict(model.state_dict(), n_layer=TINY.n_layer, chunk_size=16)
    assert cfg.n_layer == TINY.n_layer
    assert cfg.chunk_size == 16


class _CpuStaticStepper:
    """CPU stand-in for GraphStepper that returns a reusable static logits buffer."""

    def __init__(self, model):
        self.model = model
        self.states = None
        self.prev_eot = False
        self.buf = torch.zeros(model.cfg.vocab_size, dtype=next(model.parameters()).dtype)

    def load_states(self, states, prev_eot=False):
        self.states = None if states is None else [type(s)(*(t.clone() for t in s)) for s in states]
        self.prev_eot = prev_eot

    def read_states(self):
        return [type(s)(*(t.clone() for t in s)) for s in self.states]

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        tok = torch.tensor([int(token_id)], dtype=torch.long)
        logits, self.states = self.model.step(tok, self.states, boundary=self.prev_eot)
        self.prev_eot = int(token_id) == self.model.cfg.eot_token_id
        self.buf.copy_(logits[0])
        return self.buf


def test_stepper_stop_token_preserves_unmasked_next_logits():
    """Breaking on a stop token while n-gram blocking is active must not corrupt next_logits."""
    model = tiny_model(34)
    stepper = _CpuStaticStepper(model)

    eager = ChatSession(model)
    graph = ChatSession(model, stepper=stepper)
    prompt = [5, 6, 7, 8, 9]
    eager.feed(prompt)
    graph.feed(prompt)

    probe = ChatSession(model)
    probe.feed(prompt)
    seq = probe.generate(max_new_tokens=16, temperature=0.0, no_repeat_ngram_size=3, stop_token_ids=[])
    assert len(seq) == 16
    stop_tok = seq[-1]

    out_e = eager.generate(max_new_tokens=16, temperature=0.0, no_repeat_ngram_size=3, stop_token_ids=[stop_tok])
    out_g = graph.generate(max_new_tokens=16, temperature=0.0, no_repeat_ngram_size=3, stop_token_ids=[stop_tok])
    assert out_g == out_e
    assert torch.isfinite(graph.next_logits).all()
    assert (graph.next_logits - eager.next_logits).abs().max().item() < 1e-9


def test_evaluate_helpers_scrub_paths_and_sanitize_labels():
    pytest.importorskip("lm_eval")
    from parentheses.evaluate import _sanitize_label, _scrub_command

    cmd = _scrub_command(
        ["--checkpoint", "/local/weights/model.safetensors", "--output", "/local/eval/out", "--tasks", "arc_easy"],
        checkpoint="/local/weights/model.safetensors",
        output="/local/eval/out",
    )
    assert "/local/weights/model.safetensors" not in cmd
    assert "/local/eval/out" not in cmd
    assert "<checkpoint>" in cmd and "<output>" in cmd

    assert _sanitize_label("mmlu:abstract/algebra") == "mmlu_abstract_algebra"
    assert _sanitize_label("...") == "eval"


def test_lm_eval_adapter_rejects_zero_batch_size_and_truncates_safely(tmp_path):
    pytest.importorskip("lm_eval")
    from parentheses.lm_eval_adapter import ParenthesesLM

    model = tiny_model(35).float().eval()
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict()}, ckpt)

    with pytest.raises(ValueError, match="batch_size"):
        ParenthesesLM(checkpoint=str(ckpt), device="cpu", batch_size=0)

    lm = ParenthesesLM(checkpoint=str(ckpt), device="cpu", max_length=16, max_gen_toks=16)

    seen_prompt_lens = []
    step_calls = 0
    orig_fwd = lm.model.forward_with_state
    orig_step = lm.model.step

    def spy_fwd(ids, *args, **kwargs):
        seen_prompt_lens.append(ids.shape[1])
        return orig_fwd(ids, *args, **kwargs)

    def spy_step(*args, **kwargs):
        nonlocal step_calls
        step_calls += 1
        return orig_step(*args, **kwargs)

    lm.model.forward_with_state = spy_fwd
    lm.model.step = spy_step

    class _Req:
        def __init__(self, *args):
            self.args = args

    # Exercise max_new == max_length (16) and max_new > max_length (20); both must clamp keep=1.
    out = lm.generate_until([
        _Req("hello world " * 40, {"until": [], "max_gen_toks": 16}),
        _Req("hello world " * 40, {"until": [], "max_gen_toks": 20}),
    ], disable_tqdm=True)
    assert len(out) == 2
    assert seen_prompt_lens == [1, 1]
    assert step_calls <= (16 - 1) + (20 - 1)
