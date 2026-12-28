"""Generalised Gauss–Newton blocks for mean softmax cross-entropy.

With independent samples and logits Jacobians J_v and J_w, average
J_vᵀ (diag(p) − ppᵀ) J_w over the batch. The tensor remainder is the full
activation Hessian block minus this block. Measure its relative size using
the Gauss–Newton block norm as the denominator.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from ._estimators import rademacher_signs
from .exact import ExactBlockHessian, SegmentedModel, _forward_pair
from .types import GNGapResult, HessianBlock, LayerID

_EPS = 1e-12


def _assert_mean_reduction(loss_fn: Callable[[Tensor, Tensor], Tensor]) -> None:
    """Reject loss reductions incompatible with the explicit batch average."""
    reduction = getattr(loss_fn, "reduction", "mean")

    if reduction != "mean":
        raise ValueError(
            f"GN decomposition assumes reduction='mean', got reduction='{reduction}'"
        )


class ExactGNDecomposition:
    """Form the two logits Jacobians explicitly for vector activations."""

    def __init__(
        self, model: SegmentedModel, loss_fn: Callable[[Tensor, Tensor], Tensor]
    ) -> None:
        """Use the mean cross-entropy loss for the full Hessian block."""

        _assert_mean_reduction(loss_fn)
        self._model = model
        self._loss_fn = loss_fn

    def compute_gn_block(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> HessianBlock:
        """Average the logits-space loss Hessian projected by the two Jacobians.

        The logits-space loss Hessian depends on the softmax probabilities alone.
        """

        names = self._model.get_layer_names()
        segments = self._model.get_segments()
        idx_v = names.index(layer_v)
        idx_w = names.index(layer_w)

        swapped = idx_v > idx_w
        if swapped:
            idx_v, idx_w = idx_w, idx_v

        jac_v, jac_w, logits = self._compute_jacobians(x, segments, idx_v, idx_w)
        gn_matrix = self._assemble_gn(jac_v, jac_w, logits)

        if swapped:
            gn_matrix = gn_matrix.t()

        return HessianBlock(layer_v=layer_v, layer_w=layer_w, matrix=gn_matrix.detach())

    def compute_gn_gap(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID,
        full_block: HessianBlock | None = None,
    ) -> GNGapResult:
        """Compute the relative remainder, reusing a full block if supplied."""

        gn_block = self.compute_gn_block(x, y, layer_v, layer_w)

        if full_block is None:
            hess = ExactBlockHessian(self._model, self._loss_fn)
            full_block = hess.compute_block(x, y, layer_v, layer_w)

        h_t = full_block.matrix - gn_block.matrix
        frob_full = full_block.frobenius_norm
        frob_gn = gn_block.frobenius_norm
        frob_tensor = torch.linalg.norm(h_t, ord="fro").item()

        gap = frob_tensor / (frob_gn + _EPS)
        return GNGapResult(gap, frob_full, frob_gn, frob_tensor)

    def _compute_jacobians(
        self, x: Tensor, segments: list[Callable[[Tensor], Tensor]],
        idx_v: int, idx_w: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return both Jacobians and detached logits from one forward pass.

        Jacobian axes are sample, class and activation coordinate.
        """

        f_v, f_w, logits = _forward_pair(x, segments, idx_v, idx_w)
        B, d_out = logits.shape
        d_v = f_v.shape[1]

        jac_v = self._batch_jacobian(logits, f_v, B, d_out, d_v)

        if idx_v == idx_w:
            jac_w = jac_v
        else:
            d_w = f_w.shape[1]
            jac_w = self._batch_jacobian(logits, f_w, B, d_out, d_w)

        return jac_v, jac_w, logits.detach()

    @staticmethod
    def _batch_jacobian(
        logits: Tensor, f: Tensor, B: int, d_out: int, d_f: int
    ) -> Tensor:
        """Differentiate one class at a time, retaining the graph for the other layer."""
        jac = logits.new_empty((B, d_out, d_f))

        for k in range(d_out):
            grad_k = torch.autograd.grad(logits[:, k].sum(), f, retain_graph=True)[0]
            jac[:, k, :] = grad_k
        return jac

    @staticmethod
    def _assemble_gn(jac_v: Tensor, jac_w: Tensor, logits: Tensor) -> Tensor:
        """Project diag(p) − ppᵀ by applying its two terms directly to the Jacobian."""
        B = jac_v.shape[0]
        p = F.softmax(logits, dim=-1)

        pJ_w = p.unsqueeze(-1) * jac_w
        pTJ_w = torch.bmm(p.unsqueeze(1), jac_w)
        L2_Jw = pJ_w - p.unsqueeze(-1) * pTJ_w

        gn_per_sample = torch.bmm(jac_v.transpose(1, 2), L2_Jw)
        return gn_per_sample.sum(0) / B


class StochasticGNGapEstimator:
    """Probe the full block and Gauss–Newton block with the same sign vector.

    Subtract their products before squaring to estimate the remainder norm.
    """

    def __init__(
        self, model: SegmentedModel, loss_fn: Callable[[Tensor, Tensor], Tensor],
        n_probes: int = 30, *, generator: torch.Generator | None = None,
    ) -> None:
        """Use the specified generator for every shared probe on the activation device."""

        _assert_mean_reduction(loss_fn)
        self._model = model
        self._loss_fn = loss_fn
        self._n_probes = n_probes
        self._generator = generator

    def estimate_gn_gap(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> GNGapResult:
        """Estimate the ratio of the residual and Gauss–Newton Frobenius norms."""

        names = self._model.get_layer_names()
        segments = self._model.get_segments()
        idx_v = names.index(layer_v)
        idx_w = names.index(layer_w)

        if idx_v > idx_w:
            idx_v, idx_w = idx_w, idx_v

        f_v, f_w, logits = _forward_pair(x, segments, idx_v, idx_w)
        loss = self._loss_fn(logits, y)
        (grad_fw,) = torch.autograd.grad(
            loss, f_w, create_graph=True, retain_graph=True
        )

        B, d_out = logits.shape
        d_w = f_w[0].numel()
        jac_w = self._batch_jacobian_retained(logits, f_w, B, d_out, d_w)
        p = F.softmax(logits.detach(), dim=-1)
        device = jac_w.device

        sq_full, sq_gn, sq_tensor = 0.0, 0.0, 0.0
        for _ in range(self._n_probes):
            z_shared = rademacher_signs((d_w,), device, self._generator, jac_w.dtype)
            z_flat = z_shared.unsqueeze(0).expand(B, -1)
            z_shaped = z_shared.reshape(1, *f_w.shape[1:]).expand_as(f_w)

            dot = (grad_fw * z_shaped).sum()
            hvp_full = torch.autograd.grad(dot, f_v, retain_graph=True)[0]
            Hz_full = hvp_full.sum(0)

            gn_hvp = self._gn_hvp(logits, f_v, jac_w, p, z_flat, B)
            Hz_gn = gn_hvp.sum(0)

            Hz_tensor = Hz_full - Hz_gn

            sq_full += (Hz_full**2).sum().item()
            sq_gn += (Hz_gn**2).sum().item()
            sq_tensor += (Hz_tensor**2).sum().item()

        frob_full = (sq_full / self._n_probes) ** 0.5
        frob_gn = (sq_gn / self._n_probes) ** 0.5
        frob_tensor = (sq_tensor / self._n_probes) ** 0.5

        gap = frob_tensor / (frob_gn + _EPS)
        return GNGapResult(gap, frob_full, frob_gn, frob_tensor)

    @staticmethod
    def _batch_jacobian_retained(
        logits: Tensor, f: Tensor, B: int, d_out: int, d_f: int
    ) -> Tensor:
        """Flatten spatial axes of each sample while keeping the logits graph available."""
        jac = logits.new_empty((B, d_out, d_f))

        for k in range(d_out):
            grad_k = torch.autograd.grad(logits[:, k].sum(), f, retain_graph=True)[0]
            jac[:, k, :] = grad_k.reshape(B, -1)
        return jac.detach()

    @staticmethod
    def _gn_hvp(
        logits: Tensor, f_v: Tensor, jac_w: Tensor, p: Tensor, z: Tensor, B: int
    ) -> Tensor:
        """Apply J_vᵀ (diag(p) − ppᵀ) J_w to a shared probe, including the mean factor."""
        jw_z = torch.bmm(jac_w, z.unsqueeze(-1)).squeeze(-1)

        pT_jw_z = (p * jw_z).sum(-1, keepdim=True)
        u = p * jw_z - p * pT_jw_z

        # Only the logits are differentiated; u supplies the cotangent.
        u_detached = u.detach()
        scalar = (logits * u_detached).sum() / B
        gn_hvp = torch.autograd.grad(scalar, f_v, retain_graph=True)[0]

        return gn_hvp
