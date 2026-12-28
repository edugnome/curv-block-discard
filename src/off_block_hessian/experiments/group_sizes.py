"""Rebuild parameter-group sizes from model definitions and local decoder configs."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from off_block_hessian.experiments.config import Exp8Config, Exp9Config

if TYPE_CHECKING:
    import torch.nn as nn

log = logging.getLogger(__name__)

_EXP8_PROFILE = {
    "exp8": Exp8Config.a1_from_scratch,
    "exp8_a1_width": Exp8Config.a1_width,
    "exp8_a1_imagenet32": Exp8Config.a1_imagenet32,

    "exp8_a2": Exp8Config.a2_pretrained,
}


def _hf_group_sizes(hf_module: nn.Module, attn_granularity: str) -> list[int]:
    """Count parameters in each decoder group, including on the meta device."""
    from off_block_hessian.experiments.llm import HFSegmentedCausalLM
    from off_block_hessian.experiments.phi import group_sizes_of

    wrapped = HFSegmentedCausalLM(hf_module, attn_granularity=attn_granularity)
    return group_sizes_of(wrapped)


def _vision_group_sizes(
    experiment: str, model_key: str, num_classes: int | None
) -> list[int]:
    """Build the vision partition from the architecture and classifier width alone."""
    from off_block_hessian.experiments.block_profiles import _build_model
    from off_block_hessian.experiments.phi import group_sizes_of

    cfg = _EXP8_PROFILE[experiment]()
    if num_classes is not None:
        cfg = replace(cfg, num_classes=num_classes)

    model = _build_model(replace(cfg, pretrained=False), model_key)
    return group_sizes_of(model)


def _toy_group_sizes(model_key: str) -> list[int]:
    """Count groups in the toy decoder selected by the profile."""
    from off_block_hessian.experiments.llm import SegmentedTransformer
    from off_block_hessian.experiments.phi import group_sizes_of

    granularity = Exp9Config.a3_toy().attn_granularity
    toy = SegmentedTransformer.from_preset(model_key, attn_granularity=granularity)
    return group_sizes_of(toy)


def _cached_decoder_group_sizes(model_key: str) -> list[int]:
    """Build the decoder layout on the meta device from a local configuration."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_key, local_files_only=True)
    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(config)

    return _hf_group_sizes(hf_model, Exp9Config.a3_llm().attn_granularity)


def group_sizes_for(
    experiment: str, model_key: str, num_classes: int | None
) -> list[int] | None:
    """Return model group sizes in partition order, or ``None`` if unavailable.

    For classifiers, ``num_classes`` overrides the profile's default head size.
    For external decoders, only the cached model configuration is read.
    """

    try:
        if experiment in _EXP8_PROFILE:
            return _vision_group_sizes(experiment, model_key, num_classes)

        if experiment == "exp9":
            return _toy_group_sizes(model_key)

        if experiment == "exp9_a3_llm":
            return _cached_decoder_group_sizes(model_key)
    except (ValueError, ImportError, OSError):
        log.info("Could not recover group sizes for %r, %r", experiment, model_key)

    return None
