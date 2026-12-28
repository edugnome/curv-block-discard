"""Decoder-only transformers grouped for parameter-space curvature measurements.

The local and pretrained decoders use the same partition: embedding, attention
and MLP groups for each layer, then the head. Attention projections can be measured
separately or as a single block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .utils import downloads_allowed

_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

_SAMPLE_TEXT: tuple[str, ...] = (
    "The curvature of a deep network describes how its loss bends as the weights move.",
    "A block-diagonal preconditioner keeps each layer's own curvature and discards the "
    "coupling between layers.",

    "Attention ties queries, keys, and values together, so the curvature shared across "
    "those projections is exactly what a layer-wise approximation throws away.",
    "Measuring this discarded fraction turns an architectural intuition into a number "
    "one can track as a model grows.",
)


def resolve_dtype(name: str) -> torch.dtype:
    """Map a supported precision name to its Torch dtype."""
    if name not in _DTYPES:
        raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(_DTYPES)}")
    return _DTYPES[name]


def _layer_groups(
    prefix: str,
    projections: tuple[nn.Module, nn.Module, nn.Module, nn.Module],
    mlp: list[nn.Parameter],

    *, attn_norm: nn.Module, mlp_norm: nn.Module,
    attn_granularity: str,
) -> dict[str, list[nn.Parameter]]:
    """Group the projections and MLP, attaching each norm to its input branch."""

    q, k, v, o = (list(module.parameters()) for module in projections)
    pre_attn = list(attn_norm.parameters())

    if attn_granularity == "qkv":
        names = ("attn_q", "attn_k", "attn_v", "attn_o")
        params = (q + pre_attn, k, v, o)
        groups = {f"{prefix}.{name}": p for name, p in zip(names, params, strict=True)}

    else:
        groups = {f"{prefix}.attn": q + k + v + o + pre_attn}

    groups[f"{prefix}.mlp"] = mlp + list(mlp_norm.parameters())
    return groups


def _check_granularity(attn_granularity: str) -> None:
    """Reject unknown attention partitions before constructing groups."""
    if attn_granularity not in ("qkv", "block"):
        raise ValueError(
            f"attn_granularity {attn_granularity!r} not in ('qkv', 'block')"
        )


class CausalLMCrossEntropy(nn.Module):
    """Score logits at each position against the token at the next position."""

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute next-token cross-entropy, excluding the final logit row."""
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_targets = targets[:, 1:].reshape(-1)
        return F.cross_entropy(shift_logits, shift_targets)


@dataclass(frozen=True)
class TransformerSpec:
    """Shape of a toy decoder-only transformer."""

    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    vocab_size: int = 512

    max_seq_len: int = 512


_TOY_PRESETS: dict[str, TransformerSpec] = {
    "tiny": TransformerSpec(d_model=64, n_layers=2, n_heads=2, d_ff=256),
    "small": TransformerSpec(d_model=128, n_layers=4, n_heads=4, d_ff=512),
    "base": TransformerSpec(d_model=256, n_layers=6, n_heads=8, d_ff=1024),
}


class _DecoderBlock(nn.Module):
    """Pre-norm decoder block with a twice-differentiable attention path.

    Attention uses explicit tensor operations to support second derivatives
    independently of the available fused kernels.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        """Build the attention projections, normalisations and feed-forward layers."""
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads

        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual attention followed by the residual feed-forward update."""
        x = x + self._attn(self.ln1(x))
        x = x + self.fc2(self.act(self.fc1(self.ln2(x))))
        return x

    def _attn(self, h: Tensor) -> Tensor:
        """Apply causal scaled dot-product attention to normalised activations."""
        b, s, _ = h.shape
        q = self._split_heads(self.q_proj(h), b, s)
        k = self._split_heads(self.k_proj(h), b, s)
        v = self._split_heads(self.v_proj(h), b, s)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=h.device), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1, 2).reshape(b, s, self.n_heads * self.head_dim)
        return self.o_proj(out)

    def _split_heads(self, t: Tensor, b: int, s: int) -> Tensor:
        """Move the head axis before the token axis for batched attention."""
        return t.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)


class SegmentedTransformer(nn.Module):
    """Toy causal decoder exposing its parameter groups in execution order."""

    def __init__(self, spec: TransformerSpec, *, attn_granularity: str = "qkv") -> None:
        """Build the token and position embeddings, decoder blocks and head."""
        super().__init__()
        _check_granularity(attn_granularity)
        self._spec = spec
        self._attn_granularity = attn_granularity

        self.tok_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Embedding(spec.max_seq_len, spec.d_model)

        self.blocks = nn.ModuleList(
            _DecoderBlock(spec.d_model, spec.n_heads, spec.d_ff)
            for _ in range(spec.n_layers)
        )
        self.ln_f = nn.LayerNorm(spec.d_model)

        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

    @classmethod
    def from_preset(
        cls, name: str, *, attn_granularity: str = "qkv"
    ) -> SegmentedTransformer:
        """Build a toy model from a named size preset."""

        if name not in _TOY_PRESETS:
            raise ValueError(
                f"unknown toy preset {name!r}; expected one of {sorted(_TOY_PRESETS)}"
            )

        return cls(_TOY_PRESETS[name], attn_granularity=attn_granularity)

    @property
    def vocab_size(self) -> int:
        """Return the input and output vocabulary size."""
        return self._spec.vocab_size

    def forward(self, input_ids: Tensor) -> Tensor:
        """Compute token logits with the causal mask on the input device."""
        _, s = input_ids.shape

        if s > self._spec.max_seq_len:
            raise ValueError(
                f"sequence length {s} exceeds max_seq_len {self._spec.max_seq_len}"
            )

        pos = torch.arange(s, device=input_ids.device)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :]

        for block in self.blocks:
            h = block(h)
        return self.lm_head(self.ln_f(h))

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Partition the local decoder into embeddings, attention, MLPs and head."""
        groups: dict[str, list[nn.Parameter]] = {
            "embed": list(self.tok_emb.parameters()) + list(self.pos_emb.parameters()),
        }

        for i, raw_block in enumerate(self.blocks):
            block = cast(_DecoderBlock, raw_block)
            projections = (block.q_proj, block.k_proj, block.v_proj, block.o_proj)
            mlp = list(block.fc1.parameters()) + list(block.fc2.parameters())

            layer = _layer_groups(
                f"L{i}", projections, mlp,
                attn_norm=block.ln1, mlp_norm=block.ln2,
                attn_granularity=self._attn_granularity,
            )

            groups.update(layer)

        groups["head"] = list(self.ln_f.parameters()) + list(self.lm_head.parameters())
        return groups


def _dedupe_groups(
    groups: dict[str, list[nn.Parameter]],
) -> dict[str, list[nn.Parameter]]:
    """Assign tied weights to the earliest group that uses them."""
    seen: set[int] = set()
    deduped: dict[str, list[nn.Parameter]] = {}

    for name, params in groups.items():
        kept = [p for p in params if id(p) not in seen]
        seen.update(id(p) for p in kept)
        if kept:
            deduped[name] = kept

    return deduped


def _assert_partition_complete(
    groups: dict[str, list[nn.Parameter]],
    model: Any,
) -> None:
    """Reject incompatible decoders before omitted weights can bias the measurement."""

    grouped = {id(p) for ps in groups.values() for p in ps}

    expected = {id(p) for p in model.parameters()}
    missing = expected - grouped
    if missing:

        raise ValueError(
            f"segmentation missed {len(missing)} of {len(expected)} parameter tensors; "
            "the model layout differs from the expected Llama / Qwen2 module tree"
        )


class HFSegmentedCausalLM(nn.Module):
    """Expose parameter groups for a decoder with the Llama or Qwen2 layout."""

    def __init__(self, model: nn.Module, *, attn_granularity: str = "qkv") -> None:
        """Wrap the decoder with the requested attention partition."""
        super().__init__()
        _check_granularity(attn_granularity)

        # Traverse the concrete decoder tree to identify its architecture-specific groups.
        self._model: Any = model
        self._attn_granularity = attn_granularity

    def forward(self, input_ids: Tensor) -> Tensor:
        """Return per-token logits from the causal decoder."""
        return self._model(input_ids=input_ids).logits

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return embedding, per-layer and head groups in flat parameter order."""
        backbone = self._model.model
        groups: dict[str, list[nn.Parameter]] = {
            "embed": list(backbone.embed_tokens.parameters()),
        }

        for i, layer in enumerate(backbone.layers):
            attn = layer.self_attn
            projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
            mlp = list(layer.mlp.parameters())

            params = _layer_groups(
                f"L{i}", projections, mlp,
                attn_norm=layer.input_layernorm, mlp_norm=layer.post_attention_layernorm,
                attn_granularity=self._attn_granularity,
            )

            groups.update(params)

        groups["head"] = list(backbone.norm.parameters()) + list(
            self._model.lm_head.parameters()
        )

        deduped = _dedupe_groups(groups)
        _assert_partition_complete(deduped, self._model)

        return deduped


def _cached_decoder_source(model_id: str) -> str:
    """Resolve a local directory or a snapshot already present in the Hub cache."""
    if Path(model_id).is_dir():
        return model_id

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(model_id, local_files_only=True)
    except LocalEntryNotFoundError as exc:
        missing = f"Decoder {model_id!r} is not cached; provide a local directory"
        opt_in = "or set OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=1 to allow access to the Hub."

        raise FileNotFoundError(f"{missing} {opt_in}") from exc


def load_hf_segmented(
    model_id: str, *, dtype: str = "bfloat16", attn_granularity: str = "qkv"
) -> tuple[HFSegmentedCausalLM, Any]:
    """Load a pretrained decoder and its tokeniser using the ``llm`` extra.

    Use a local directory or an existing Hub snapshot by default. Set
    ``OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=1`` to enable downloads. Keep gradients
    enabled for second derivatives.
    """

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Pretrained decoder loading requires the optional llm extra.") from exc

    precision = resolve_dtype(dtype)
    local_only = not downloads_allowed()
    # A directory also avoids Hub metadata and weight-conversion lookups.
    source = _cached_decoder_source(model_id) if local_only else model_id

    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=precision, local_files_only=local_only
    )

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    model.requires_grad_(True)
    return HFSegmentedCausalLM(model, attn_granularity=attn_granularity), tokenizer


def random_token_batch(
    vocab_size: int, batch_size: int, seq_len: int,
    *, generator: torch.Generator | None = None,
) -> Tensor:
    """Draw a batch of random vocabulary IDs from the supplied generator."""
    shape = (batch_size, seq_len)

    return torch.randint(0, vocab_size, shape, generator=generator, dtype=torch.long)


def sample_token_batch(tokenizer: Any, batch_size: int, seq_len: int) -> Tensor:
    """Repeat and trim the built-in token stream to fill every batch position."""
    ids = tokenizer(" ".join(_SAMPLE_TEXT), return_tensors="pt").input_ids[0]
    need = batch_size * seq_len
    if ids.numel() < need:
        ids = ids.repeat((need // ids.numel()) + 1)

    return ids[:need].view(batch_size, seq_len)
