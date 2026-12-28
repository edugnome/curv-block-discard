"""Compare activation blocks with derivatives of independent additive shifts."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn
from torch.autograd.functional import hessian, jacobian

from off_block_hessian import hessian as curvature


class _Chain:
    """A rectangular non-linear map followed by an interacting pair of features."""

    def __init__(self, activation: Callable[[Tensor], Tensor] = torch.tanh) -> None:
        """Choose the activation function immediately before the second measurement."""
        self.activation = activation

    def hidden(self, x: Tensor) -> Tensor:
        """Mix all three input coordinates into the narrower layer."""
        weights = x.new_tensor([[0.3, -0.8], [0.9, 0.7], [-0.2, 0.6]])
        return self.activation(x @ weights)

    def logits(self, h: Tensor) -> Tensor:
        """Include a product so that the Gauss–Newton remainder is non-zero."""
        return torch.stack((h[:, 0], h[:, 1], h[:, 0] * h[:, 1]), dim=1)

    def get_layer_names(self) -> list[str]:
        """Identify the coordinates before and after the non-linear map."""
        return ["input", "hidden"]

    def get_segments(self) -> list[Callable[[Tensor], Tensor]]:
        """Expose the same transforms to the block estimators."""
        return [nn.Identity(), self.hidden, self.logits]


def _batch(dtype: torch.dtype = torch.float64) -> tuple[Tensor, Tensor]:
    """Use distinct examples so a second batch average would change the result."""
    x = torch.tensor([[-0.7, 0.3, 1.2], [1.5, -0.4, 0.15]], dtype=dtype)
    return x, torch.tensor([0, 1])


def _dense_blocks(model: _Chain, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Differentiate a shared shift at each layer and project the logits Hessian."""
    shift = x.new_zeros(5)

    def logits(delta: Tensor) -> Tensor:
        """Perturb both layers independently, using the same shifts for each sample."""
        return model.logits(model.hidden(x + delta[:3]) + delta[3:])

    def loss(scores: Tensor) -> Tensor:
        """Apply mean cross-entropy to the entire batch."""
        return nn.functional.cross_entropy(scores, y)

    full = hessian(lambda d: loss(logits(d)), shift)
    jac = jacobian(logits, shift).reshape(-1, shift.numel())
    logits_hessian = hessian(loss, logits(shift)).reshape(len(jac), len(jac))
    return full, jac.T @ logits_hessian @ jac


def _check_coordinates(
    compute: Callable[[Tensor, Tensor, str, str], curvature.HessianBlock],
    x: Tensor, y: Tensor, dense: Tensor,
) -> None:
    """Check both orders and the diagonal blocks against the joint coordinates."""

    spans = {"input": slice(3), "hidden": slice(3, None)}
    tolerance = 32 * torch.finfo(dense.dtype).eps

    for v, rows in spans.items():
        for w, columns in spans.items():
            block = compute(x, y, v, w)
            assert (block.layer_v, block.layer_w) == (v, w)

            torch.testing.assert_close(
                block.matrix, dense[rows, columns], rtol=tolerance, atol=tolerance
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_activation_block_coordinates(dtype: torch.dtype) -> None:
    """The row and column names, values and precision follow the requested pair."""
    model = _Chain()
    x, y = _batch(dtype)
    full, _ = _dense_blocks(model, x, y)

    exact = curvature.ExactBlockHessian(model, nn.CrossEntropyLoss())
    _check_coordinates(exact.compute_block, x, y, full)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gauss_newton_block_coordinates(dtype: torch.dtype) -> None:
    """Ordered Gauss–Newton blocks agree with the dense logits projection."""
    model = _Chain()
    x, y = _batch(dtype)
    _, gn = _dense_blocks(model, x, y)

    exact = curvature.ExactGNDecomposition(model, nn.CrossEntropyLoss())
    _check_coordinates(exact.compute_gn_block, x, y, gn)


def _probe_norms(block: Tensor) -> Tensor:
    """Enumerate all two-dimensional sign probes up to an overall sign."""
    signs = block.new_tensor([[1, 1], [1, -1]])
    return (block @ signs).norm(dim=0)


@pytest.mark.parametrize("activation", [torch.tanh, torch.sigmoid])
def test_nonlinear_cross_block_rank(activation: Callable[[Tensor], Tensor]) -> None:
    """Cancel the shared probe noise to check power iteration against the exact SVD."""
    model = _Chain(activation)
    x, y = _batch()
    full, _ = _dense_blocks(model, x, y)

    cross = full[:3, 3:]
    spectral = torch.linalg.matrix_norm(cross, ord=2).item()
    estimator = curvature.StochasticHessianEstimator(
        model, nn.CrossEntropyLoss(), n_probes=1, generator=torch.Generator().manual_seed(7)
    )

    norm, rank = estimator.estimate_frob_and_stable_rank(x, y, "input", "hidden")
    assert norm / math.sqrt(rank) == pytest.approx(spectral, rel=1e-11)

    ranks = (_probe_norms(cross) / spectral).square()
    separate = estimator.estimate_stable_rank(x, y, "hidden", "input")
    for value in (rank, separate):
        assert torch.isclose(ranks, ranks.new_tensor(value), rtol=1e-11, atol=1e-13).any()


def test_shared_double_precision_gap_probe() -> None:
    """A single sign vector explains all three norms, including the remainder."""
    model = _Chain()
    x, y = _batch()
    full, gn = _dense_blocks(model, x, y)

    estimator = curvature.StochasticGNGapEstimator(
        model, nn.CrossEntropyLoss(), n_probes=1, generator=torch.Generator().manual_seed(5)
    )
    result = estimator.estimate_gn_gap(x, y, "input", "hidden")
    actual = x.new_tensor([result.frob_full, result.frob_gn, result.frob_tensor])

    blocks = (full, gn, full - gn)
    expected = torch.stack([_probe_norms(block[:3, 3:]) for block in blocks])
    matches = torch.isclose(expected, actual[:, None], rtol=1e-11, atol=1e-13)
    assert matches.all(dim=0).any()
