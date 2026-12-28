"""Signed parameter products and streamed probes on analytical loss graphs."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn

from off_block_hessian.hessian._estimators import rademacher_signs
from off_block_hessian.hessian.param_space import ParamBlockEstimator, _LeanFullProbe

_ZERO = torch.tensor(0.0)


class _Pair(nn.Module):
    """Two independent parameters whose first derivatives can share an autograd node."""

    def __init__(self, objective: Callable[[Tensor, Tensor], Tensor]) -> None:
        """Use unequal coordinates to distinguish both signed components."""
        super().__init__()
        self.a = nn.Parameter(torch.tensor(2.0))
        self.b = nn.Parameter(torch.tensor(3.0))
        self.objective = objective

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the supplied scalar objective directly on the two parameters."""
        return self.objective(self.a, self.b)

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Treat each scalar as a separate block."""
        return {"a": [self.a], "b": [self.b]}


def test_signed_hvp_holds_the_direction_fixed() -> None:
    """Hold the direction fixed during differentiation even when it depends on parameters."""
    model = _Pair(lambda a, b: a.square() + a * b - b.square())
    estimator = ParamBlockEstimator(model, lambda out, y: out)
    matrix = torch.tensor([[2.0, 1.0], [1.0, -2.0]])
    direction = torch.stack((model.a, model.b))

    curvature = estimator.curvature(_ZERO, _ZERO)
    expected = matrix @ direction.detach()
    torch.testing.assert_close(curvature.flat_grad, expected)
    torch.testing.assert_close(curvature.hvp(direction), expected)
    torch.testing.assert_close(curvature.hvp(-direction), -expected)


def test_rectangular_signed_blocks_are_adjoints() -> None:
    """Act on independent signed vectors in the two different source spaces."""
    a = nn.Parameter(torch.tensor([2.0, -3.0]))
    b = nn.Parameter(torch.tensor([1.0, 4.0, -2.0]))
    block = torch.tensor([[1.0, 2.0, -3.0], [-4.0, 5.0, 6.0]])
    ga, gb = torch.autograd.grad(a @ block @ b, (a, b), create_graph=True)

    forward = ParamBlockEstimator._cross_block_hvp([a], [gb])
    adjoint = ParamBlockEstimator._cross_block_hvp([b], [ga])
    torch.testing.assert_close(forward(b), block @ b.detach())
    torch.testing.assert_close(adjoint(a), block.T @ a.detach())


@pytest.mark.parametrize("linear", [False, True])
def test_inactive_and_linear_coordinates_keep_their_places(linear: bool) -> None:
    """Keep zero Hessian columns and their coordinates for absent or constant derivatives."""
    model = _Pair(lambda a, b: a.square() + b if linear else a.square())
    estimator = ParamBlockEstimator(model, lambda out, y: out, n_probes=3)
    curvature = estimator.curvature(_ZERO, _ZERO)

    expected = torch.tensor([4.0, float(linear)])
    torch.testing.assert_close(curvature.flat_grad, expected)
    vector = torch.tensor([-3.0, 2.0])
    torch.testing.assert_close(curvature.hvp(vector), torch.tensor([-6.0, 0.0]))

    report = estimator.estimate_phi_report(_ZERO, _ZERO)
    assert report.diag_frob == {"a": 2.0, "b": 0.0}
    assert report.offdiag_sq == {("a", "b"): 0.0}
    assert estimator.estimate_block_frob_norm(_ZERO, _ZERO, "b", "a") == 0.0
    assert estimator.estimate_full_frob_sq(_ZERO, _ZERO) == 4.0


@pytest.mark.parametrize("constant", [False, True])
def test_affine_loss_has_zero_hessian(constant: bool) -> None:
    """Constant and affine losses give a zero Hessian even when the derivative graph ends early."""
    model = _Pair(lambda a, b: a.new_tensor(7.0) if constant else a - 2 * b)
    estimator = ParamBlockEstimator(model, lambda out, y: out, n_probes=3)
    curvature = estimator.curvature(_ZERO, _ZERO)

    expected = torch.zeros(2) if constant else torch.tensor([1.0, -2.0])
    torch.testing.assert_close(curvature.flat_grad, expected)
    torch.testing.assert_close(curvature.hvp(torch.ones(2)), torch.zeros(2))
    assert estimator.estimate_full_frob_sq(_ZERO, _ZERO) == 0.0
    assert math.isnan(estimator.estimate_phi_report(_ZERO, _ZERO).phi)


def test_disabled_recording_is_not_a_zero_hessian() -> None:
    """Measuring quadratic curvature or applying its Hessian requires gradient recording."""
    model = _Pair(lambda a, b: a.square() + b.square())
    estimator = ParamBlockEstimator(model, lambda out, y: out, n_probes=2)
    curvature = estimator.curvature(_ZERO, _ZERO)

    with torch.no_grad(), pytest.raises(RuntimeError):
        estimator.curvature(_ZERO, _ZERO)
    with torch.no_grad(), pytest.raises(RuntimeError):
        curvature.hvp(torch.ones(2))


@pytest.mark.parametrize("nested", [False, True])
def test_streamed_slices_add_at_shared_gradient_nodes(nested: bool) -> None:
    """Gradient roots can coincide or one root can feed another."""
    model = _Pair(lambda a, b: (a + b).square() / 2 + (b.square() / 2 if nested else 0))
    params = list(model.parameters())
    grads = torch.autograd.grad(model(_ZERO), params, create_graph=True)

    mat = torch.ones(2, 2)
    mat[1, 1] += int(nested)
    device = model.a.device

    with _LeanFullProbe(params, list(grads), device) as probe:
        for seeds in ([1, 1], [1, 0], [0, 1]):
            generators = [torch.Generator().manual_seed(s) for s in seeds]
            z = torch.stack([rademacher_signs((), device, gen) for gen in generators])
            torch.testing.assert_close(probe(seeds), (mat @ z).square().sum())


def test_shared_gradients_recover_off_block_share() -> None:
    """Two equal columns of the all-ones Hessian still need independent signs."""
    model = _Pair(lambda a, b: (a + b).square() / 2)
    rng = torch.Generator().manual_seed(23)
    estimator = ParamBlockEstimator(model, lambda out, y: out, 512, generator=rng)

    report = estimator.estimate_phi_report(_ZERO, _ZERO, coupling_pairs=[])
    assert report.phi == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("on_gradient", [False, True])
def test_partial_hook_registration_restores_backward(
    monkeypatch: pytest.MonkeyPatch, on_gradient: bool,
) -> None:
    """Failed entry must leave both the old buffers and the retained graph usable."""

    model = _Pair(lambda a, b: a.square() - b.square())
    params = list(model.parameters())
    grads = torch.autograd.grad(model(_ZERO), params, create_graph=True)
    prior = torch.tensor(7.0)
    model.a.grad = prior

    def fail_registration(*args: object) -> None:
        """Interrupt registration after at least one temporary hook was installed."""
        raise RuntimeError("hook registration interrupted")

    if on_gradient:
        monkeypatch.setattr(grads[1], "register_hook", fail_registration)
    else:
        monkeypatch.setattr(model.b, "register_post_accumulate_grad_hook", fail_registration)

    with pytest.raises(RuntimeError), _LeanFullProbe(params, list(grads), model.a.device):
        pytest.fail("hook registration unexpectedly succeeded")

    assert model.a.grad is prior and model.b.grad is None
    (grads[0] + grads[1]).backward()
    torch.testing.assert_close(model.a.grad, torch.tensor(9.0))
    torch.testing.assert_close(model.b.grad, torch.tensor(-2.0))
