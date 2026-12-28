"""Dense loss Hessian blocks between two activations of a segmented network.

The first axis indexes samples. Summing both sample axes gives the mean
of the per-sample blocks when examples are independent and the loss uses
mean reduction. Layers that mix samples, such as BatchNorm in training
mode, can also contribute cross-sample terms.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor

from .types import BlockHessianResult, HessianBlock, LayerID


class SegmentedModel(Protocol):
    """A chain with one named activation between each pair of segments."""

    def get_layer_names(self) -> list[str]:
        """List activation names in forward order."""
        ...

    def get_segments(self) -> list[Callable[[Tensor], Tensor]]:
        """Return the input segment, intervening maps and output segment."""
        ...


def hessian_of_loss_wrt_tensor(loss: Tensor, fv: Tensor) -> Tensor:
    """Differentiate the scalar loss twice at one activation.

    Each row sums over samples because mean reduction already supplies 1/B.
    The output has one row and column per flattened feature and retains
    the activation's floating-point precision.
    """
    B = fv.shape[0]
    flat_dim = fv[0].numel()

    grad_fv = torch.autograd.grad(loss, fv, create_graph=True)[0]
    grad_flat = grad_fv.reshape(B, flat_dim)

    H = fv.new_empty((flat_dim, flat_dim))
    for j in range(flat_dim):
        col_sum = grad_flat[:, j].sum()
        row = torch.autograd.grad(col_sum, fv, retain_graph=True)[0]
        H[j, :] = row.reshape(B, flat_dim).sum(0)

    return H


def cross_hessian(loss: Tensor, fv: Tensor, fw: Tensor) -> Tensor:
    """Differentiate the gradient at fw with respect to the earlier activation fv.

    Return a d_v by d_w block in the dtype of fv. Summing over samples
    preserves the scaling of the supplied loss.
    """
    B = fv.shape[0]
    d_v = fv[0].numel()
    d_w = fw[0].numel()

    grad_fw = torch.autograd.grad(loss, fw, create_graph=True)[0]
    grad_fw_flat = grad_fw.reshape(B, d_w)

    H = fv.new_empty((d_v, d_w))
    for j in range(d_w):
        col_sum = grad_fw_flat[:, j].sum()
        row = torch.autograd.grad(col_sum, fv, retain_graph=True)[0]
        H[:, j] = row.reshape(B, d_v).sum(0)

    return H


class ExactBlockHessian:
    """Differentiate the loss one activation coordinate at a time."""

    def __init__(
        self, model: SegmentedModel, loss_fn: Callable[[Tensor, Tensor], Tensor]
    ) -> None:
        """Preserve the supplied model's train or eval mode and the loss function's reduction."""
        self._model = model
        self._loss_fn = loss_fn

    def compute_block(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> HessianBlock:
        """Compute the dense block, transposing for reverse layer order."""

        names = self._model.get_layer_names()
        segments = self._model.get_segments()
        idx_v = names.index(layer_v)
        idx_w = names.index(layer_w)

        swapped = idx_v > idx_w
        if swapped:
            idx_v, idx_w = idx_w, idx_v

        with torch.enable_grad():
            f_v, f_w, logits = _forward_pair(x, segments, idx_v, idx_w)
            loss = self._loss_fn(logits, y)

        if idx_v == idx_w:
            block_matrix = hessian_of_loss_wrt_tensor(loss, f_v)
        else:
            block_matrix = cross_hessian(loss, f_v, f_w)

        if swapped:
            block_matrix = block_matrix.t()

        return HessianBlock(layer_v, layer_w, block_matrix.detach())

    def compute_all_blocks(
        self, x: Tensor, y: Tensor, pairs: list[tuple[LayerID, LayerID]] | None = None
    ) -> BlockHessianResult:
        """Collect the requested ordered pairs, or every pair when none is specified."""
        names = self._model.get_layer_names()

        if pairs is None:
            pairs = [(v, w) for v in names for w in names]

        blocks: dict[tuple[LayerID, LayerID], HessianBlock] = {}
        for v, w in pairs:
            blocks[(v, w)] = self.compute_block(x, y, v, w)

        segments = self._model.get_segments()
        layer_dims: dict[LayerID, int] = {}
        h = x

        for i, seg in enumerate(segments):
            with torch.no_grad():
                h = seg(h)
            if i < len(names):
                layer_dims[names[i]] = h.numel() // h.shape[0]

        return BlockHessianResult(blocks=blocks, layer_dims=layer_dims)

    @staticmethod
    def _forward_no_grad(
        x: Tensor, segments: list[Callable[[Tensor], Tensor]], up_to: int
    ) -> Tensor:
        """Evaluate the model prefix with gradient tracking disabled."""
        h = x

        with torch.no_grad():
            for i in range(up_to + 1):
                h = segments[i](h)
        return h


def _forward_pair(
    x: Tensor, segments: list[Callable[[Tensor], Tensor]], idx_v: int, idx_w: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Start the graph at v and keep both activations on one path to the logits."""
    cached = ExactBlockHessian._forward_no_grad(x, segments, up_to=idx_v)
    f_v = cached.detach().requires_grad_(True)

    f_w = f_v
    for i in range(idx_v + 1, idx_w + 1):
        f_w = segments[i](f_w)

    if idx_v != idx_w:
        # Give w its own graph node, as for an additive shift after the segment.
        # Take the derivative at w with the upstream Jacobian fixed, even if it
        # uses a saved tanh or sigmoid output. The view keeps the path to v.
        f_w = f_w.view_as(f_w)

    logits = f_w
    for i in range(idx_w + 1, len(segments)):
        logits = segments[i](logits)
    return f_v, f_w, logits
