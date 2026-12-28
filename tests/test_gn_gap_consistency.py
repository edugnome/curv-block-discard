"""Compare exact and sampled Gauss–Newton remainders for smooth and piecewise linear maps."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from off_block_hessian.experiments.models import PlainMLP
from off_block_hessian.hessian import (
    ExactGNDecomposition,
    StochasticGNGapEstimator,
)


def _make_data(*, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a small batch of labelled inputs on the model device."""
    x = torch.randn(4, 32, device=device)
    y = torch.randint(0, 10, (len(x),), device=device)
    return x, y


def test_exact_vs_stochastic_gelu() -> None:
    """Shared probes approximate both the relative gap and the Gauss–Newton norm."""
    device = torch.device("cpu")
    torch.manual_seed(0)

    model = PlainMLP(input_dim=32, width=8, depth=3, activation="gelu").to(device)
    model.eval()

    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v, w = names[0], names[1]

    exact = ExactGNDecomposition(model, loss_fn)
    gap_exact = exact.compute_gn_gap(x, y, v, w)

    stoch = StochasticGNGapEstimator(model, loss_fn, n_probes=500)
    gap_stoch = stoch.estimate_gn_gap(x, y, v, w)

    tol = 0.15
    diff = abs(gap_exact.gap - gap_stoch.gap)

    assert diff < tol, (
        f"Exact vs stochastic GN-Gap diverge: "
        f"exact={gap_exact.gap:.4f}, stochastic={gap_stoch.gap:.4f}, diff={diff:.4f}"
    )

    frob_diff = abs(gap_exact.frob_gn - gap_stoch.frob_gn) / (gap_exact.frob_gn + 1e-12)
    assert frob_diff < 0.2, (
        f"||H^GN|| diverges: exact={gap_exact.frob_gn:.4f}, "
        f"stochastic={gap_stoch.frob_gn:.4f}"
    )


def test_relu_gap_zero() -> None:
    """With layer normalisation off, ReLU logits are locally affine in activations between kinks."""
    device = torch.device("cpu")
    torch.manual_seed(0)

    model = PlainMLP(
        input_dim=32, width=8, depth=3, activation="relu", use_layernorm=False
    ).to(device)
    model.eval()

    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v, w = names[0], names[1]

    exact = ExactGNDecomposition(model, loss_fn)
    gap_exact = exact.compute_gn_gap(x, y, v, w)
    assert gap_exact.gap < 1e-6, f"ReLU exact gap should be ~0, got {gap_exact.gap:.6f}"

    stoch = StochasticGNGapEstimator(model, loss_fn, n_probes=200)
    gap_stoch = stoch.estimate_gn_gap(x, y, v, w)
    assert gap_stoch.gap < 1e-3, (
        f"ReLU stochastic gap should be ~0, got {gap_stoch.gap:.6f}"
    )


def test_requires_mean_loss() -> None:
    """Both estimators accept mean reduction and reject sum reduction."""
    model = PlainMLP(input_dim=32, width=8, depth=3)

    bad_loss = nn.CrossEntropyLoss(reduction="sum")
    with pytest.raises(ValueError):
        ExactGNDecomposition(model, bad_loss)
    with pytest.raises(ValueError):
        StochasticGNGapEstimator(model, bad_loss)

    good_loss = nn.CrossEntropyLoss()
    ExactGNDecomposition(model, good_loss)
    StochasticGNGapEstimator(model, good_loss)


def test_reproducible_gap() -> None:
    """The probe generator controls the gap estimate at fixed weights and inputs."""
    device = torch.device("cpu")

    model = PlainMLP(input_dim=32, width=8, depth=3, activation="gelu").to(device)
    model.eval()

    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v, w = names[0], names[1]

    def estimate(seed: int) -> float:
        """Seed a fresh probe generator for the same model and batch."""
        gen = torch.Generator(device=device).manual_seed(seed)
        est = StochasticGNGapEstimator(model, loss_fn, n_probes=16, generator=gen)
        return est.estimate_gn_gap(x, y, v, w).gap

    assert estimate(0) == estimate(0), (
        "identically seeded generators must agree exactly"
    )
    assert estimate(0) != estimate(1), "differently seeded generators must not agree"
