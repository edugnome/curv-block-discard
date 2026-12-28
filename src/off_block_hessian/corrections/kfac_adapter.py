"""K-FAC and EKFAC directions from curvlinops (Dangel et al.).

K-FAC uses Kronecker factors to approximate Fisher blocks; the correction
uses loss Hessian products. Linear and convolutional weights and biases enter
the Fisher approximation in group-major order. Other parameters, including
BatchNorm affine weights, receive the negative gradient even if they share a
group with a convolution.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import KW_ONLY, dataclass, field
from typing import Self, cast

import curvlinops
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter

from off_block_hessian.hessian.param_space import ParamGroupedModel
from off_block_hessian.hessian.types import LayerID

from .damping import Damping

logger = logging.getLogger(__name__)
_SUPPORTED = (nn.Linear, nn.Conv2d)


def _build_ranges(groups: dict[LayerID, list[Parameter]]) -> dict[LayerID, slice]:
    """Assign contiguous slices in the order used by the Hessian estimator."""
    ranges: dict[LayerID, slice] = {}
    offset = 0

    for name, params in groups.items():
        size = sum(p.numel() for p in params)
        ranges[name] = slice(offset, offset + size)
        offset += size
    return ranges


def _classify_supported(
    model: ParamGroupedModel, groups: dict[LayerID, list[Parameter]]
) -> tuple[list[Parameter], Tensor]:
    """Keep supported parameters in group order and mark their flat coordinates."""

    supported_ids: set[int] = set()
    for module in cast(nn.Module, model).modules():
        if isinstance(module, _SUPPORTED):
            supported_ids.update(id(p) for p in module.parameters(recurse=False))

    total = sum(p.numel() for params in groups.values() for p in params)
    sup_mask = torch.zeros(total, dtype=torch.bool)
    kfac_params: list[Parameter] = []
    offset = 0

    for params in groups.values():
        for p in params:
            n = p.numel()

            if id(p) in supported_ids:
                kfac_params.append(p)
                sup_mask[offset : offset + n] = True
            offset += n

    return kfac_params, sup_mask


@dataclass(eq=False, repr=False)
class _PeriodicRefresh(ABC):
    """Apply cached curvature to fresh gradients in the model's parameter layout."""

    model: ParamGroupedModel
    loss_fn: nn.Module

    _: KW_ONLY
    damping: float | Damping = 1e-2
    fisher_type: str = "type-2"
    refresh_period: int = 1

    def __post_init__(self) -> None:
        """Record the block layout before the first factor measurement."""
        groups = self.model.get_param_groups()
        self._ranges = _build_ranges(groups)
        self._kfac_params, self._sup_mask = _classify_supported(self.model, groups)

        self._inverse: curvlinops.KFACInverseLinearOperator | None = None
        self._ready = False
        self._calls = 0
        self._n_refreshes = 0
        self.refresh_period = max(1, self.refresh_period)

    @property
    def n_refreshes(self) -> int:
        """Number of successful curvature measurements."""
        return self._n_refreshes

    def block_ranges(self) -> dict[LayerID, slice]:
        """Locate every group, including groups with only unsupported parameters."""
        return self._ranges

    def update(self, x: Tensor, y: Tensor) -> Self:
        """Refresh on the first batch and every ``refresh_period`` batches thereafter."""
        due = self._calls % self.refresh_period == 0
        self._calls += 1
        if due and self._kfac_params:
            self._refresh(x, y)

        self._ready = True
        return self

    @abstractmethod
    def _refresh(self, x: Tensor, y: Tensor) -> None:
        """Measure curvature and replace the inverse on a successful refresh."""

    def base_direction(self, grad: Tensor) -> Tensor:
        """Apply the latest inverse on supported layers and the identity elsewhere."""
        if not self._ready:
            raise RuntimeError("call update(x, y) before base_direction(grad)")

        grad = grad.detach()
        d0 = -grad
        if self._inverse is None:
            return d0

        if self._sup_mask.device != grad.device:
            self._sup_mask = self._sup_mask.to(grad.device)
        mask = self._sup_mask
        d0[mask] = -(self._inverse @ grad[mask])
        return d0

    def _operator_args(
        self, x: Tensor, y: Tensor
    ) -> tuple[
        ParamGroupedModel, nn.Module, list[Parameter], list[tuple[Tensor, Tensor]]
    ]:
        """Use only the current batch in the group-major factor layout."""

        return self.model, self.loss_fn, self._kfac_params, [(x, y)]


@dataclass(eq=False, repr=False)
class CurvlinopsKFACProvider(_PeriodicRefresh):
    """Damp each Kronecker factor separately (Martens & Grosse, 2015).

    The caller chooses the model mode. The inverse uses the damping in force
    at the last refresh. Set ``fail_on_fallback`` to require a successful
    factor solve on every supported parameter.
    """

    fail_on_fallback: bool = field(default=False, kw_only=True)

    def base_direction(self, grad: Tensor) -> Tensor:
        """Fall back to the gradient step on a singular factor unless forbidden."""

        try:
            return super().base_direction(grad)
        except torch.linalg.LinAlgError:
            if self.fail_on_fallback:
                raise

            logger.warning(
                "K-FAC factor inversion failed; using the negative gradient."
            )
            return -grad.detach()

    def _refresh(self, x: Tensor, y: Tensor) -> None:
        """Collect factors before the Hessian graph holds the batch activations."""

        operator = curvlinops.KFACLinearOperator(
            *self._operator_args(x, y),
            fisher_type=self.fisher_type,
            check_deterministic=False,
        )

        operator.compute_kronecker_factors()

        self._inverse = curvlinops.KFACInverseLinearOperator(
            operator, damping=float(self.damping)
        )
        self._n_refreshes += 1


class _DoubleEigenbasisEKFAC(curvlinops.EKFACLinearOperator):
    """Diagonalise ill-conditioned Kronecker factors in double precision.

    The model, factor collection and eigenvalue correction stay in the model
    dtype. Only the eigensolve needs more precision for low-rank inputs.
    """

    def _compute_eigenvectors(self) -> None:
        """Replace each covariance with eigenvectors in the original dtype."""
        if not (self._input_covariances or self._gradient_covariances):
            self.compute_kronecker_factors()

        inputs = self._input_covariances, self._input_covariances_eigenvectors
        gradients = self._gradient_covariances, self._gradient_covariances_eigenvectors
        for mod_name in self._mapping:
            for source, destination in (inputs, gradients):
                factor = source.pop(mod_name, None)

                if factor is not None:
                    eigenvectors = torch.linalg.eigh(factor.double()).eigenvectors
                    destination[mod_name] = eigenvectors.to(factor.dtype)


@dataclass(eq=False, repr=False)
class CurvlinopsEKFACProvider(_PeriodicRefresh):
    """Damp the eigenvalue-corrected Fisher in the K-FAC basis (George et al., 2018).

    Collect in evaluation mode to leave BatchNorm running statistics intact.
    On an unsuccessful eigensolve use the last valid inverse. Until the first
    successful refresh the fallback is the negative gradient.
    """

    _n_refresh_failed: int = field(default=0, init=False)

    @property
    def n_refresh_failed(self) -> int:
        """Count failed eigensolves separately from completed refreshes."""
        return self._n_refresh_failed

    def _build_inverse(
        self, x: Tensor, y: Tensor
    ) -> curvlinops.KFACInverseLinearOperator:
        """Populate the correction cache so a bad eigensolve fails during refresh."""

        options = dict(fisher_type=self.fisher_type, check_deterministic=False)
        operator = _DoubleEigenbasisEKFAC(
            *self._operator_args(x, y), kfac_approx="reduce", **options
        )

        inverse = curvlinops.KFACInverseLinearOperator(
            operator, damping=float(self.damping), use_exact_damping=True
        )

        dim = sum(p.numel() for p in self._kfac_params)
        probe = self._kfac_params[0].new_zeros(dim)
        _ = inverse @ probe
        return inverse

    def _refresh(self, x: Tensor, y: Tensor) -> None:
        """Refresh the eigenbasis and restore each module's mode on success or failure."""
        started = time.perf_counter()
        module = cast(nn.Module, self.model)
        modes = [(part, part.training) for part in module.modules()]

        try:
            module.eval()
            inverse = self._build_inverse(x, y)

        except torch.linalg.LinAlgError:
            self._n_refresh_failed += 1
            logger.warning("EKFAC eigensolve failed; retaining the previous inverse.")
            return

        finally:
            # Recursive train() would also re-enable deliberately frozen children.
            for part, training in modes:
                part.training = training

        self._inverse = inverse
        self._n_refreshes += 1
        elapsed = time.perf_counter() - started
        logger.info("EKFAC refresh %d took %.1f s", self._n_refreshes, elapsed)
