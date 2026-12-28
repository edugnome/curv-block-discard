"""Flat parameter operations in measurement group order."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter

from off_block_hessian.corrections.safeguard import LossAt
from off_block_hessian.hessian import ParamGroupedModel

# Step size for the damped-Newton family: a full damped-Newton step, the natural unit
# for d = -(H + lambda I)^{-1} g; the safeguard checks the proposed update.
SECOND_ORDER_LR = 1.0


def group_major_params(model: ParamGroupedModel) -> list[Parameter]:
    """Flatten parameter groups in the order used by HVPs and K-FAC."""
    return [p for params in model.get_param_groups().values() for p in params]


def apply_flat(params: list[Parameter], direction: Tensor, lr: float) -> None:
    """theta <- theta + lr * direction, unflattened group-major over ``params``."""
    with torch.no_grad():
        offset = 0
        for p in params:
            n = p.numel()

            p.add_(lr * direction[offset : offset + n].view_as(p))
            offset += n


def trial_forward(
    model: ParamGroupedModel, params: list[Parameter], lr: float
) -> Callable[[Tensor, Tensor], Tensor]:
    """Build a functional forward at a trial displacement, keeping the live model intact.

    Parameters are replaced functionally to preserve the live backward graph.
    Cloned buffers isolate the training trajectory from BatchNorm updates on trial forwards.
    """
    module = cast(nn.Module, model)
    name_of = {id(p): name for name, p in module.named_parameters()}

    names = [name_of[id(p)] for p in params]

    def forward(direction: Tensor, x: Tensor) -> Tensor:
        """Evaluate logits at the proposed direction in group-major order."""
        trial: dict[str, Tensor] = {}
        offset = 0
        for name, p in zip(names, params, strict=True):
            n = p.numel()

            step = direction[offset : offset + n].view_as(p)
            trial[name] = p.detach() + lr * step
            offset += n
        trial.update({name: b.clone() for name, b in module.named_buffers()})
        return torch.func.functional_call(module, trial, (x,))

    return forward


def trial_loss(
    model: ParamGroupedModel, loss_fn: nn.Module, params: list[Parameter], lr: float
) -> Callable[[Tensor, Tensor], LossAt]:
    """Bind a minibatch to a loss function for trial displacements with autograd disabled."""
    forward = trial_forward(model, params, lr)

    def loss_at(x: Tensor, y: Tensor) -> LossAt:
        """Bind the inputs and targets for the safeguard."""

        def evaluate(direction: Tensor) -> float:
            """Evaluate the fixed minibatch at one trial displacement."""
            with torch.no_grad():
                return float(loss_fn(forward(direction, x), y).item())

        return evaluate

    return loss_at
