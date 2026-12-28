"""Compare matrix-free activation block estimates with dense derivatives."""

from __future__ import annotations

import torch
import torch.nn as nn

from off_block_hessian.experiments.models import PlainMLP
from off_block_hessian.hessian import (
    ExactBlockHessian,
    StochasticHessianEstimator,
)


def _make_model(device: torch.device) -> PlainMLP:
    """Use a small smooth network in evaluation mode."""
    model = PlainMLP(input_dim=32, width=8, depth=3, activation="gelu").to(device)
    model.eval()
    return model


def _make_data(*, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a synthetic classification batch on the model device."""
    x = torch.randn(8, 32, device=device)
    y = torch.randint(0, 10, (8,), device=device)
    return x, y


def test_frob_norm_vs_exact() -> None:
    """Shared sign probes estimate the norm of the batch-averaged cross block."""
    device = torch.device("cpu")
    torch.manual_seed(0)

    model = _make_model(device)
    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v, w = names[0], names[1]

    exact = ExactBlockHessian(model, loss_fn).compute_block(x, y, v, w)
    r_exact = exact.frobenius_norm

    est = StochasticHessianEstimator(model, loss_fn, n_probes=2000)
    r_approx = est.estimate_block_frob_norm(x, y, v, w)

    rel = abs(r_exact - r_approx) / (r_exact + 1e-12)
    assert rel < 0.1, (
        f"||H_{v},{w}||_F mismatch: exact={r_exact:.4f} "
        f"approx={r_approx:.4f} rel={rel:.3f}"
    )


def test_frob_and_stable_rank_vs_exact() -> None:
    """A shared graph gives both the norm and stable rank of a diagonal block."""
    device = torch.device("cpu")
    torch.manual_seed(0)

    model = _make_model(device)
    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v = names[0]

    exact = ExactBlockHessian(model, loss_fn).compute_block(x, y, v, v)
    r_exact = exact.frobenius_norm
    d_exact = exact.stable_rank

    est = StochasticHessianEstimator(model, loss_fn, n_probes=2000, n_power_iter=100)
    r_approx, d_approx = est.estimate_frob_and_stable_rank(x, y, v, v)

    rel_r = abs(r_exact - r_approx) / (r_exact + 1e-12)
    rel_d = abs(d_exact - d_approx) / (d_exact + 1e-12)

    assert rel_r < 0.1, f"frob mismatch exact={r_exact:.4f} approx={r_approx:.4f}"
    assert rel_d < 0.15, (
        f"stable-rank mismatch exact={d_exact:.4f} approx={d_approx:.4f} rel={rel_d:.3f}"
    )


def test_reproducible_block_norm() -> None:
    """The generator controls the norm estimate at fixed weights and inputs."""
    device = torch.device("cpu")

    model = _make_model(device)
    loss_fn = nn.CrossEntropyLoss()
    x, y = _make_data(device=device)

    names = model.get_layer_names()
    v, w = names[0], names[1]

    def estimate(seed: int) -> float:
        """Draw fresh signs from the supplied seed."""
        gen = torch.Generator(device=device).manual_seed(seed)
        est = StochasticHessianEstimator(model, loss_fn, n_probes=16, generator=gen)
        return est.estimate_block_frob_norm(x, y, v, w)

    assert estimate(0) == estimate(0), (
        "identically seeded generators must agree exactly"
    )
    assert estimate(0) != estimate(1), "differently seeded generators must not agree"
