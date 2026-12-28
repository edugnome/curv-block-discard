"""Measure off-block Hessian mass in decoder-only transformers of different sizes.

Each model keeps its weights and token batch fixed across probe seeds. Attention
projections can be separate blocks, exposing coupling within a single layer.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, cast

import torch
from torch import Tensor

from off_block_hessian.hessian import ParamGroupedModel
from off_block_hessian.hessian.memory import run_peak_allocated

from . import llm
from .cli import Experiment, override
from .config import HF_BATCH_SIZES, HF_DEFAULT_BATCH_SIZE, Exp9Config
from .phi import measure_phi, profile_statistics

# isort: split

from .protocol import mean_std
from .provenance import META_KEY, provenance
from .utils import set_seed

logger = logging.getLogger(__name__)
_BUILD_SEED = 0


def _build_model(
    cfg: Exp9Config, model_id: str, device: torch.device, dtype: torch.dtype
) -> tuple[ParamGroupedModel, Any]:
    """Disable stochastic layers but retain gradients for the Hessian."""

    if cfg.backend == "toy":
        toy = llm.SegmentedTransformer.from_preset(
            model_id, attn_granularity=cfg.attn_granularity
        )
        return toy.to(device=device, dtype=dtype).eval(), None

    if cfg.backend == "hf":
        model, tokenizer = llm.load_hf_segmented(
            model_id, dtype=cfg.dtype, attn_granularity=cfg.attn_granularity
        )
        return model.to(device).eval(), tokenizer

    raise ValueError(f"unknown backend {cfg.backend!r}; expected 'toy' or 'hf'")


def _make_token_batch(
    cfg: Exp9Config, model: ParamGroupedModel, tokenizer: Any, device: torch.device,
    *, model_id: str | None = None,
) -> Tensor:
    """Use a uniform override or select the checkpoint's own sequence count."""
    size, length = cfg.hessian_batch_size, cfg.seq_len

    if size is None:
        if cfg.backend != "hf" or model_id is None:
            raise ValueError("A checkpoint is required for a model-specific batch size")
        size = HF_BATCH_SIZES.get(model_id, HF_DEFAULT_BATCH_SIZE)

    if size < 1 or length < 2:
        raise ValueError("Next-token loss needs at least one sequence of at least two tokens")

    if cfg.backend == "toy":
        gen = torch.Generator().manual_seed(_BUILD_SEED)

        vocab = cast(llm.SegmentedTransformer, model).vocab_size
        ids = llm.random_token_batch(vocab, size, length, generator=gen)
    else:
        ids = llm.sample_token_batch(tokenizer, size, length)

    return ids.to(device)


def _count_params(model: ParamGroupedModel) -> int:
    """Count the parameters included in the Hessian partition."""
    groups = model.get_param_groups().values()
    return sum(p.numel() for params in groups for p in params)


def _layer_key(name: str) -> str | None:
    """Extract the layer number prefix, excluding embeddings and the output head."""
    head = name.split(".", 1)[0]
    if head.startswith("L") and head[1:].isdigit():
        return head
    return None


def _coupling_pairs(names: list[str], band: int | None) -> list[tuple[str, str]] | None:
    """Keep pairs within the band and all pairs from the same decoder layer.

    Measure distance in blocks. With an unrestricted band, use all block pairs
    to reconstruct the squared norm from block probes.
    """
    if band is None:
        return None

    keys = [_layer_key(n) for n in names]
    pairs: list[tuple[str, str]] = []

    for i, v in enumerate(names):
        for j in range(i + 1, len(names)):
            same_layer = keys[i] is not None and keys[i] == keys[j]
            if same_layer or j - i <= band:
                pairs.append((v, names[j]))

    return pairs


def _measure_phi(
    model: ParamGroupedModel,
    input_ids: Tensor,

    loss_fn: torch.nn.Module,
    n_probes: int,
    coupling_band: int | None,
) -> dict[str, Any]:
    """Pass unshifted tokens as both arguments; the loss shifts the targets."""

    pairs = _coupling_pairs(list(model.get_param_groups()), coupling_band)
    return measure_phi(
        model, input_ids, input_ids, loss_fn, n_probes, coupling_pairs=pairs
    )


def _batch_budget(reports: list[dict[str, Any]]) -> dict[str, int]:
    """Report the common recorded batch shape, or omit it when all shapes are missing."""
    shape = reports[0].get("input_shape")
    if any(report.get("input_shape") != shape for report in reports[1:]):
        raise ValueError("Decoder probe seeds have different input shapes")

    if shape is None:
        return {}
    size, length = shape
    return {"hessian_batch_size": size, "seq_len": length}


def aggregate(
    raw: dict[str, dict[str, Any]], n_params: dict[str, int]
) -> dict[str, Any]:
    """Average over probe seeds within each model's own partition."""
    out: dict[str, Any] = {}

    for model_id, per_seed in raw.items():
        reports = list(per_seed.values())
        summary: dict[str, Any] = {"phi": mean_std([r["phi"] for r in reports])}
        summary.update(_batch_budget(reports))
        summary.update(profile_statistics(reports))

        summary.update(
            n_params=n_params[model_id], n_seeds=len(reports), seeds=per_seed
        )
        out[model_id] = summary

    return out


class Exp9Runner:
    """Compare curvature profiles across decoder sizes at fixed weights."""

    def __init__(self, config: Exp9Config, device: torch.device) -> None:
        """Choose the decoder family and measurement device."""
        self._config = config
        self._device = device

    def _measure_model(
        self, model_id: str, dtype: torch.dtype, loss_fn: torch.nn.Module
    ) -> tuple[int, dict[str, Any]]:
        """Build one decoder and reuse its token batch for every probe seed."""
        cfg = self._config
        set_seed(_BUILD_SEED)

        model, tokenizer = _build_model(cfg, model_id, self._device, dtype)
        ids = _make_token_batch(cfg, model, tokenizer, self._device, model_id=model_id)
        count = _count_params(model)
        per_seed = {}

        for seed in cfg.seeds:
            set_seed(seed)
            report = _measure_phi(model, ids, loss_fn, cfg.n_probes, cfg.coupling_band)

            report["input_shape"] = list(ids.shape)
            per_seed[f"seed_{seed}"] = report
            logger.info("  seed %d: phi=%.4f", seed, report["phi"])

        return count, per_seed

    def run(self) -> dict[str, Any]:
        """Return the model sizes, seed reports and their means and spreads."""
        cfg = self._config
        dtype = llm.resolve_dtype(cfg.dtype)
        loss_fn = llm.CausalLMCrossEntropy()

        raw: dict[str, dict[str, Any]] = {}
        n_params: dict[str, int] = {}

        for model_id in cfg.models:
            logger.info("Decoder %s (backend=%s)", model_id, cfg.backend)
            n_params[model_id], raw[model_id] = self._measure_model(
                model_id, dtype, loss_fn
            )

            if self._device.type == "cuda":
                allocated = run_peak_allocated(self._device) / 2**30
                reserved = torch.cuda.max_memory_reserved(self._device) / 2**30

                logger.info(
                    "Peak GPU memory: %.2f GiB allocated, %.2f GiB reserved",
                    allocated,
                    reserved,
                )

        meta = provenance(cfg, experiment="exp9")
        if cfg.hessian_batch_size is None:
            # Keep the entire policy identical even on single-checkpoint shards.
            meta["hessian_batch_sizes"] = dict(HF_BATCH_SIZES)
            meta["default_hessian_batch_size"] = HF_DEFAULT_BATCH_SIZE

        return {META_KEY: meta, **aggregate(raw, n_params)}


def build_config(args: argparse.Namespace) -> Exp9Config:
    """Apply explicit arguments to the selected decoder profile."""
    base = Exp9Config.a3_toy() if args.profile == "a3_toy" else Exp9Config.a3_llm()
    batch = ("models", "seq_len", "dtype")
    probes = ("n_probes", "seeds", "attn_granularity", "coupling_band")

    cfg = override(base, **{k: getattr(args, k) for k in batch + probes})
    if args.profile == "a3_llm" or args.hessian_batch_size is not None:
        cfg.hessian_batch_size = args.hessian_batch_size
    return cfg


SPEC = Experiment(
    name="exp9",

    build_config=build_config,
    run=Exp9Runner,
    default_output_dir=lambda args: f"results/exp9_{args.profile}",
)
