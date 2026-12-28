"""Change a residual network's parameter partition for curvature measurements.

The forward pass is unchanged. Use this adapter for measurement only; the
optimiser and preconditioner require coordinates from the original partition.
"""

from __future__ import annotations

from typing import Final, cast

import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter
from torchvision.models.resnet import BasicBlock, Bottleneck

from off_block_hessian.experiments.levels import LEVELS as LEVELS
from off_block_hessian.hessian import ParamGroupedModel

_REST = "rest"

_BLOCK_CLASSES: Final[tuple[type[nn.Module], ...]] = (BasicBlock, Bottleneck)

# Stem, head and unmatched normalisation layers should form a small remainder.
_MAX_REST_SHARE = 0.5


class Regrouped:
    """Present the same forward pass with a different measurement partition."""

    def __init__(self, model: ParamGroupedModel, level: str) -> None:
        """Build and validate the parameter groups for the chosen level."""
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r}; known levels: {list(LEVELS)}")
        groups = _param_groups(model, level)
        _check_partition(level, groups)

        self._model = model
        self._level = level
        self._groups = groups

    def __call__(self, x: Tensor) -> Tensor:
        """Delegate the forward pass to the original model unchanged."""
        return self._model(x)

    def get_param_groups(self) -> dict[str, list[Parameter]]:
        """Return groups in measurement order."""
        return self._groups


def _param_groups(model: ParamGroupedModel, level: str) -> dict[str, list[Parameter]]:
    """Use the original stages or collect residual blocks or individual layers."""
    if level == "stage":
        return model.get_param_groups()

    leaf_classes: tuple[type[nn.Module], ...] = (
        _BLOCK_CLASSES if level == "block" else (nn.Conv2d, nn.Linear)
    )
    return _leaf_module_groups(cast(nn.Module, model), leaf_classes)


def _check_partition(level: str, groups: dict[str, list[Parameter]]) -> None:
    """Require at least two groups and cap the share of unmatched parameters."""
    total = sum(p.numel() for ps in groups.values() for p in ps)
    rest = sum(p.numel() for p in groups.get(_REST, []))
    rest_share = rest / total if total else 0.0

    if len(groups) < 2 or rest_share > _MAX_REST_SHARE:
        raise ValueError(
            f"level {level!r} is not a partition of this model: {len(groups)} "
            f"group(s), {rest_share:.1%} of trainable parameters in {_REST!r}"
        )


def _leaf_module_groups(
    model: nn.Module, leaf_classes: tuple[type[nn.Module], ...]
) -> dict[str, list[Parameter]]:
    """Collect each matching subtree once, followed by any unclaimed weights."""
    groups: dict[str, list[Parameter]] = {}
    claimed: set[int] = set()

    # The traversal visits matching parents before their descendants.
    for name, module in model.named_modules():
        if not isinstance(module, leaf_classes):
            continue

        params = [
            p for p in module.parameters() if p.requires_grad and id(p) not in claimed
        ]
        if params:
            groups[name] = params

            claimed.update(id(p) for p in params)
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in claimed]
    if rest:
        groups[_REST] = rest
    return groups
