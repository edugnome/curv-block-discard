"""Shape-only parameter counts with a local decoder fixture."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn as nn

from off_block_hessian.experiments.group_sizes import (  # noqa: E402
    _hf_group_sizes,
    group_sizes_for,
)


class _FakeRMSNorm(nn.Module):
    """An RMSNorm stand-in for Llama and Qwen2 with a scale parameter only."""

    def __init__(self, dim: int) -> None:
        """Represent the scale parameter as a meta tensor."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, device="meta"))


class _FakeAttn(nn.Module):
    """Four bias-free attention projections with meta weights."""

    def __init__(self, d_model: int) -> None:
        """Define the shape of the query, key, value and output maps."""
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device="meta")
        self.k_proj = nn.Linear(d_model, d_model, bias=False, device="meta")
        self.v_proj = nn.Linear(d_model, d_model, bias=False, device="meta")

        self.o_proj = nn.Linear(d_model, d_model, bias=False, device="meta")


class _FakeMLP(nn.Module):
    """A 3-Linear SwiGLU-shaped MLP (gate/up/down projections), as Llama/Qwen2 use."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        """Give the gate and feed-forward projections their expected dimensions."""
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, device="meta")
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, device="meta")
        self.down_proj = nn.Linear(d_ff, d_model, bias=False, device="meta")


class _FakeLayer(nn.Module):
    """One Llama-shaped decoder layer on the meta device."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        """Assemble projections and norms in their decoder locations."""
        super().__init__()
        self.self_attn = _FakeAttn(d_model)
        self.mlp = _FakeMLP(d_model, d_ff)
        self.input_layernorm = _FakeRMSNorm(d_model)

        self.post_attention_layernorm = _FakeRMSNorm(d_model)


class _FakeBackbone(nn.Module):
    """An embedding, stacked decoder layers and a final norm."""

    def __init__(self, vocab: int, d_model: int, d_ff: int, n_layers: int) -> None:
        """Construct the meta backbone with the supplied dimensions."""
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model, device="meta")
        self.layers = nn.ModuleList(_FakeLayer(d_model, d_ff) for _ in range(n_layers))
        self.norm = _FakeRMSNorm(d_model)


class _FakeCausalLM(nn.Module):
    """An untied Llama-shaped decoder built entirely on the meta device."""

    def __init__(self, vocab: int, d_model: int, d_ff: int, n_layers: int) -> None:
        """Add an independent output projection to the meta backbone."""
        super().__init__()
        self.model = _FakeBackbone(vocab, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False, device="meta")


_VOCAB, _D_MODEL, _D_FF, _N_LAYERS = 6, 4, 8, 2


def _fake_model() -> _FakeCausalLM:
    """Provide the small untied decoder used by the partition checks."""
    return _FakeCausalLM(_VOCAB, _D_MODEL, _D_FF, _N_LAYERS)


def _expected_sizes() -> list[int]:
    """Derive the expected dimensions from the fixture's model shape."""
    d, ff, v = _D_MODEL, _D_FF, _VOCAB
    per_layer = [d * d + d, d * d, d * d, d * d, 3 * d * ff + d]  # q,k,v,o,mlp
    return [v * d] + per_layer * _N_LAYERS + [d + v * d]  # embed, ...layers..., head


def test_hf_group_sizes_matches_hand_derived_sizes_and_order() -> None:
    """Each group has the count implied by the fixture dimensions."""
    sizes = _hf_group_sizes(_fake_model(), "qkv")
    assert sizes == _expected_sizes()


def test_hf_group_sizes_totals_the_fake_models_parameter_count() -> None:
    # A meta tensor's shape gives its exact element count,
    # so shape-only weights suffice for the partition total.
    """The meta partition accounts for the full parameter count."""
    fake = _fake_model()
    sizes = _hf_group_sizes(fake, "qkv")
    assert sum(sizes) == sum(p.numel() for p in fake.parameters())


def test_group_sizes_for_llm_returns_none_when_transformers_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable optional dependency leaves group sizes unknown."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert group_sizes_for("exp9_a3_llm", "fixture/decoder", None) is None
