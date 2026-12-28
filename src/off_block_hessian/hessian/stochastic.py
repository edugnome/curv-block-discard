"""Matrix-free norms of activation Hessian blocks.

Repeat the same vector over the batch and sum the product over samples.
For independent examples and a mean loss, take the norm after averaging the
Hessian across examples.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from ._estimators import HVPClosure, hutchinson_frob_sq, power_iteration_spectral_sq
from .exact import SegmentedModel, _forward_pair
from .metrics import coupling_from_norms
from .types import LayerID


class StochasticHessianEstimator:
    """Estimate Frobenius norms and stable ranks from Hessian products.

    The optional generator supplies both the signs for Hutchinson probes
    and the Gaussian direction for power iteration on the activation device.
    """

    def __init__(
        self, model: SegmentedModel, loss_fn: Callable[[Tensor, Tensor], Tensor],
        n_probes: int = 30, n_power_iter: int = 20, *,
        generator: torch.Generator | None = None,
    ) -> None:
        """Set the number of norm probes and power steps per block."""

        self._model = model
        self._loss_fn = loss_fn
        self._n_probes = n_probes
        self._n_power_iter = n_power_iter
        self._generator = generator

    def _setup_graph(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID,
        *,
        need_grad_fv: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Retain the gradient at the later activation for repeated products.

        The adjoint product also needs the earlier activation gradient.
        """

        names = self._model.get_layer_names()
        segments = self._model.get_segments()
        idx_v = names.index(layer_v)
        idx_w = names.index(layer_w)

        if idx_v > idx_w:
            idx_v, idx_w = idx_w, idx_v

        f_v, f_w_graph, logits = _forward_pair(x, segments, idx_v, idx_w)
        loss = self._loss_fn(logits, y)
        grad_fw = torch.autograd.grad(
            loss, f_w_graph, create_graph=True, retain_graph=True
        )[0]

        grad_fv: Tensor | None = None
        if need_grad_fv:
            grad_fv = torch.autograd.grad(
                loss, f_v, create_graph=True, retain_graph=True
            )[0]

        return f_v, f_w_graph, grad_fw, grad_fv

    def estimate_block_frob_norm(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Take the square root of the mean squared product norm."""

        f_v, f_w_graph, grad_fw, _ = self._setup_graph(x, y, layer_v, layer_w)

        device = f_v.device
        d_w = f_w_graph[0].numel()

        frob_sq = self._hutchinson_shared(f_v, f_w_graph, grad_fw, d_w, device)
        return frob_sq**0.5

    def estimate_stable_rank(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Estimate ||H||_F² / ||H||_2², returning NaN for negligible spectral norm.

        Estimate the spectral norm first and skip sign probes for a negligible block.
        """

        f_v, f_w_graph, grad_fw, grad_fv = self._setup_graph(
            x, y, layer_v, layer_w, need_grad_fv=True
        )

        device = f_v.device
        d_w = f_w_graph[0].numel()

        spectral_sq = self._power_iteration(
            f_v, f_w_graph, grad_fw, grad_fv, d_w, device
        )

        if spectral_sq < 1e-24:
            return math.nan
        frob_sq = self._hutchinson_shared(f_v, f_w_graph, grad_fw, d_w, device)

        return frob_sq / spectral_sq

    @staticmethod
    def _hvp_closure(grad_src: Tensor, src_graph: Tensor, target: Tensor) -> HVPClosure:
        """Build a product with the same sample reduction as the loss.

        At the separate graph boundaries from _forward_pair, swapping the
        two shifts gives the adjoint of the same mixed derivative.
        """

        def hvp(z: Tensor) -> Tensor:
            """Supply the shared direction as a fixed cotangent over the batch."""
            z_batch = z.reshape(1, *src_graph.shape[1:]).expand_as(src_graph)
            product = torch.autograd.grad(grad_src, target, z_batch, retain_graph=True)
            return product[0].sum(0)

        return hvp

    def _power_iteration(
        self, f_v: Tensor, f_w_graph: Tensor, grad_fw: Tensor,
        grad_fv: Tensor | None,
        d_w: int, device: torch.device,
    ) -> float:
        """Estimate the largest squared singular value by applying H and its adjoint."""

        assert grad_fv is not None

        hvp = self._hvp_closure(grad_fw, f_w_graph, f_v)
        hvp_adj = self._hvp_closure(grad_fv, f_v, f_w_graph)
        return power_iteration_spectral_sq(
            hvp, hvp_adj, d_w, self._n_power_iter, device, generator=self._generator
        )

    def _hutchinson_shared(
        self, f_v: Tensor, f_w_graph: Tensor, grad_fw: Tensor,
        d_w: int, device: torch.device,
    ) -> float:
        """Estimate the squared Frobenius norm with one shared vector per probe."""

        hvp = self._hvp_closure(grad_fw, f_w_graph, f_v)
        return hutchinson_frob_sq(
            hvp, d_w, self._n_probes, device, generator=self._generator
        )

    def estimate_frob_and_stable_rank(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> tuple[float, float]:
        """Return the norm and stable rank from one retained graph.

        Draw the norm probes before the power start and reuse the estimate
        of ||H||_F² for both results.
        """

        f_v, f_w_graph, grad_fw, grad_fv = self._setup_graph(
            x, y, layer_v, layer_w, need_grad_fv=True
        )

        device = f_v.device
        d_w = f_w_graph[0].numel()

        frob_sq = self._hutchinson_shared(f_v, f_w_graph, grad_fw, d_w, device)
        frob_norm = frob_sq**0.5

        spectral_sq = self._power_iteration(
            f_v, f_w_graph, grad_fw, grad_fv, d_w, device
        )
        stable_rank = frob_sq / spectral_sq if spectral_sq > 1e-24 else math.nan

        return frob_norm, stable_rank

    def estimate_resonance(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Measure activation resonance by the block Frobenius norm."""

        return self.estimate_block_frob_norm(x, y, layer_v, layer_w)

    def estimate_coupling(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Normalise the estimated cross-block norm by the two diagonal norms."""

        r_vw = self.estimate_block_frob_norm(x, y, layer_v, layer_w)
        r_vv = self.estimate_block_frob_norm(x, y, layer_v, layer_v)
        r_ww = self.estimate_block_frob_norm(x, y, layer_w, layer_w)
        return coupling_from_norms(r_vw, r_vv, r_ww)
