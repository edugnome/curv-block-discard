"""Correct a preconditioned direction and check it against the current Hessian.

The joint basis and reduced Hessian can be reused between refreshes. The
residual and model comparison always use fresh Hessian products, even when
the correction uses a cached basis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import Parameter

from off_block_hessian.hessian.types import LayerID

from .overlay import CoupleFacOverlay, OverlaySubspace
from .safeguard import LossAt, SafeguardDecision, TrustRegionSafeguard
from .types import HessianOracle, Pair


class KFACProvider(Protocol):
    """Base preconditioner using the same flat parameter layout as the Hessian."""

    def base_direction(self, grad: Tensor) -> Tensor:
        """Return the negative preconditioned gradient before learning-rate scaling."""
        ...

    def block_ranges(self) -> dict[LayerID, slice]:
        """Locate each parameter group in the flat direction."""
        ...


@dataclass(frozen=True)
class StepReport:
    """Accepted and base directions, comparison details and size of the pair set."""

    direction: Tensor
    d0: Tensor
    decision: SafeguardDecision
    n_selected_pairs: int


@dataclass
class CoupleFacOptimizer:
    """Cache a joint correction subspace and apply safeguarded updates.

    The caller refreshes the provider separately and supplies the gradient,
    Hessian products and block couplings for the current batch.
    """

    provider: KFACProvider
    overlay: CoupleFacOverlay = field(default_factory=CoupleFacOverlay)
    safeguard: TrustRegionSafeguard = field(default_factory=TrustRegionSafeguard)
    tau: float = 0.1
    tr_ratio: float = 2.0

    params: list[Parameter] | None = None
    lr: float = 1.0
    _subspace: OverlaySubspace | None = field(default=None, init=False, repr=False)

    def compute_direction(
        self, grad: Tensor, hvp: HessianOracle, coupling: dict[Pair, float],
        *, refresh: bool, generator: torch.Generator | None = None,
        loss_at: LossAt | None = None,
    ) -> StepReport:
        """Return a step recommendation, leaving the model parameters at their current values.

        Only a refresh or an empty cache triggers pair selection. Reusing the
        basis costs one product for H d₀ and at most one for the proposal.
        """

        d0 = self.provider.base_direction(grad)
        damping = float(self.overlay.damping)
        base = self.safeguard.prepare(
            grad, d0, hvp, tr_ratio=self.tr_ratio, damping=damping
        )

        if refresh or self._subspace is None:
            selected = self.overlay.select(coupling, self.tau)
            self._subspace = self.overlay.build(
                d0, hvp, self.provider.block_ranges(), selected, generator=generator
            )

        subspace = self._subspace
        d1 = self.overlay.correct(grad, d0, base.hd0, subspace)
        decision = self.safeguard.compare(base, d1, loss_at=loss_at)

        pairs = len(subspace.pairs) if subspace is not None else 0
        return StepReport(decision.direction, d0, decision, pairs)

    def step(
        self, grad: Tensor, hvp: HessianOracle, coupling: dict[Pair, float],
        *, refresh: bool, generator: torch.Generator | None = None,
        loss_at: LossAt | None = None,
    ) -> StepReport:
        """Choose a direction, apply it in place and return the pre-update report."""

        report = self.compute_direction(
            grad, hvp, coupling, refresh=refresh, generator=generator, loss_at=loss_at
        )
        self.apply(report.direction)
        return report

    def apply(self, direction: Tensor) -> None:
        """Check the scaled displacement before updating any parameter in block order."""
        params = self.params
        if params is None:
            raise RuntimeError("A step requires parameters in block order")

        with torch.no_grad():
            if direction.numel():
                largest = torch.linalg.vector_norm(direction, ord=torch.inf)
                if not torch.isfinite(self.lr * largest):
                    raise FloatingPointError("Non-finite scaled parameter step")

            offset = 0
            for p in params:
                n = p.numel()
                p.add_(self.lr * direction[offset : offset + n].view_as(p))
                offset += n
