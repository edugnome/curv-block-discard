"""Choose between a base step and its correction on the same batch.

An indefinite quadratic can favour arbitrarily long steps, so the norm limit
is separate from the model comparison. The damped model includes a penalty
absent from the loss. Only the optional loss test compares actual losses.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from torch import Tensor

from .types import HessianOracle

LossAt = Callable[[Tensor], float]


def model_value(grad: Tensor, d: Tensor, hd: Tensor, *, damping: float) -> float:
    """Evaluate gᵀ d + ½ dᵀ (H + λ I) d given the undamped product H d."""
    return (grad.dot(d) + 0.5 * d.dot(hd) + 0.5 * damping * d.dot(d)).item()


@dataclass(frozen=True)
class SafeguardDecision:
    """Chosen direction and the values used to compare both candidates.

    ``m1`` is NaN outside the trust region. Losses are NaN if the comparison
    was skipped. On rejection, ``rejected_by`` names the first failed test.
    """

    direction: Tensor
    accepted: bool
    m0: float
    m1: float

    norm_d0: float
    norm_d1: float
    loss_d0: float = math.nan
    loss_d1: float = math.nan
    rejected_by: str | None = None


@dataclass(frozen=True)
class _BaseStep:
    """Finite reference for a proposal evaluated on the same quadratic."""

    grad: Tensor
    d0: Tensor
    hd0: Tensor
    hvp: HessianOracle
    damping: float

    norm: float
    model: float
    tr_ratio: float


@dataclass(frozen=True)
class TrustRegionSafeguard:
    """Allow a model increase of at most ``tol`` inside the relative trust region."""

    tol: float = 0.0

    def __post_init__(self) -> None:
        """Keep the allowed change in the model finite."""
        if not math.isfinite(self.tol):
            raise ValueError("Model tolerance must be finite")

    def accept(
        self, grad: Tensor, d0: Tensor, d1: Tensor, hvp: HessianOracle,
        *, hd0: Tensor, tr_ratio: float, damping: float,
        loss_at: LossAt | None = None,
    ) -> SafeguardDecision:
        """Check the step length, damped model and optionally the minibatch loss.

        ``hd0`` is the product already used in the residual. Only a distinct
        proposal within ``tr_ratio`` times the base norm needs a second product.
        ``loss_at`` evaluates the loss at the proposed learning-rate-scaled step.
        A non-finite proposal fails the corresponding test. A non-finite base
        norm, model or evaluated loss makes the fallback unusable and raises
        FloatingPointError.
        """

        base = self.prepare(grad, d0, hvp, hd0=hd0, tr_ratio=tr_ratio, damping=damping)
        return self.compare(base, d1, loss_at=loss_at)

    def prepare(
        self, grad: Tensor, d0: Tensor, hvp: HessianOracle, *, tr_ratio: float,
        damping: float, hd0: Tensor | None = None,
    ) -> _BaseStep:
        """Validate the base before building a correction, reusing H d₀ if available."""

        if not math.isfinite(tr_ratio) or not math.isfinite(damping):
            raise ValueError("Trust ratio and damping must be finite")

        norm = d0.norm().item()
        if not math.isfinite(norm):
            raise FloatingPointError("Non-finite base step norm")

        if hd0 is None:
            hd0 = hvp(d0)
        m0 = model_value(grad, d0, hd0, damping=damping)
        if not math.isfinite(m0):
            raise FloatingPointError("Non-finite base model value")

        return _BaseStep(grad, d0, hd0, hvp, damping, norm, m0, tr_ratio)

    def compare(
        self, base: _BaseStep, d1: Tensor, *, loss_at: LossAt | None = None
    ) -> SafeguardDecision:
        """Stop at the first failed comparison against the validated base step."""

        d0, norm_d0, m0 = base.d0, base.norm, base.model
        if d1 is d0:
            return SafeguardDecision(d0, True, m0, m0, norm_d0, norm_d0)

        norm_d1 = d1.norm().item()
        if not math.isfinite(norm_d1) or norm_d1 > base.tr_ratio * norm_d0:
            return SafeguardDecision(
                d0, False, m0, math.nan, norm_d0, norm_d1, rejected_by="ratio"
            )

        m1 = model_value(base.grad, d1, base.hvp(d1), damping=base.damping)
        if not math.isfinite(m1) or m1 > m0 + self.tol:
            return SafeguardDecision(
                d0, False, m0, m1, norm_d0, norm_d1, rejected_by="model"
            )

        if loss_at is None:
            return SafeguardDecision(d1, True, m0, m1, norm_d0, norm_d1)

        loss_d0 = loss_at(d0)
        if not math.isfinite(loss_d0):
            raise FloatingPointError("Non-finite base trial loss")

        loss_d1 = loss_at(d1)
        if not math.isfinite(loss_d1) or loss_d1 > loss_d0:
            return SafeguardDecision(
                d0, False, m0, m1, norm_d0, norm_d1, loss_d0, loss_d1, "loss"
            )

        return SafeguardDecision(d1, True, m0, m1, norm_d0, norm_d1, loss_d0, loss_d1)
