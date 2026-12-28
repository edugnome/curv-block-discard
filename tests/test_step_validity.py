"""Loss predictions, Hessian spectra and activation changes along synthetic steps."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace

# isort: split

from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, TensorDataset

from off_block_hessian.experiments import arguments

# isort: split

from off_block_hessian.analysis.validity import _rel_err, validity_radius
from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider
from off_block_hessian.corrections.safeguard import model_value
from off_block_hessian.experiments import step_validity as study
from off_block_hessian.experiments.config import Exp7Config, Exp11Config

# isort: split

from off_block_hessian.experiments.models import SegmentedMLP, SegmentedResNet18
from off_block_hessian.experiments.param_ops import group_major_params, trial_forward
from off_block_hessian.experiments.provenance import environment_block
from off_block_hessian.experiments.training import StepCtx
from off_block_hessian.experiments.utils import set_seed

# isort: split

from off_block_hessian.experiments.training_comparison import (
    MethodTrace,
    build_couplefac_hook,
)
from off_block_hessian.hessian import ParamBlockEstimator

_DEVICE = torch.device("cpu")


def _quadratic(n: int = 12, seed: int = 0) -> tuple[Tensor, Tensor]:
    """(g, H) with H = Q diag(linspace(0.1, 3)) Q^T (SPD, a clear top eigenvalue)."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen))
    h = q @ torch.diag(torch.linspace(0.1, 3.0, n)) @ q.T
    return torch.randn(n, generator=gen), (h + h.T) / 2


def _quadratic_loss(g: Tensor, h: Tensor, loss_0: float):
    """L(theta + d) = loss_0 + g.d + 1/2 d.Hd - the loss whose undamped model is exact."""
    return lambda d: loss_0 + (g.dot(d) + 0.5 * d.dot(h @ d)).item()


def _tiny_synthetic_loaders() -> tuple[DataLoader, DataLoader]:
    """In-memory loaders shaped like the synthetic MLP task (64 inputs, 10 classes)."""
    gen = torch.Generator().manual_seed(0)

    x = torch.randn(64, 64, generator=gen)
    y = torch.randint(0, 10, (64,), generator=gen)
    train = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    val = DataLoader(TensorDataset(x[:32], y[:32]), batch_size=16, shuffle=False)
    return train, val


def _probe(step: int, norm_d0: float, t_star: float, flips: int) -> dict[str, Any]:
    """Build one observation with shared coordinates and seed-specific values."""
    record: dict[str, Any] = {"step": step, "decomposition": {"norm_d0": norm_d0}}
    record["curve_d0"] = [{"t": 0.01, "dL": -norm_d0, "rel_err": 0.0}]
    record["t_star"] = t_star

    record["kinks"] = {
        "n_relu": 10,
        "n_pool": 0,
        "rows": [{"t": 1.0, "relu_flips": flips}],
    }

    return record


def test_zero_loss_change() -> None:
    """An exact zero is valid, but any non-zero prediction has infinite relative error."""
    assert _rel_err(0.0, 0.0) == 0.0
    assert _rel_err(0.0, -1.0) == math.inf


def test_validity_radius_is_a_radius() -> None:
    """End the validity interval at the last grid point before the first failure."""

    points = [
        {"t": 0.01, "rel_err": 0.02},
        {"t": 0.1, "rel_err": 0.3},
        {"t": 1.0, "rel_err": 0.05},  # passes again, but the model already failed
    ]

    assert validity_radius(points, 0.1) == 0.01, "the scan ends at the first failure"
    assert validity_radius(points, 0.5) == 1.0
    assert math.isnan(validity_radius(points, 0.01)), "the smallest t fails: NaN"
    assert math.isnan(validity_radius([{"t": 0.01, "rel_err": math.nan}], 0.1))
    assert math.isnan(validity_radius([], 0.1))


def test_model_curve_exact_on_quadratic_and_damping_is_the_only_error() -> None:
    """Recover the exact quadratic secant and isolate the explicit penalty."""

    g, h = _quadratic()
    d = torch.randn(g.numel(), generator=torch.Generator().manual_seed(1))
    g_dot, dhd, norm_sq = g.dot(d).item(), d.dot(h @ d).item(), d.dot(d).item()
    loss_at = _quadratic_loss(g, h, loss_0=2.0)
    t_grid = [1.0, 0.1, 0.5]  # unsorted on purpose

    terms = {"g_dot": g_dot, "dhd": dhd, "norm_sq": norm_sq}
    points, t_star = study.model_curve(
        loss_at, d, 2.0, **terms, damping=0.0, t_grid=t_grid, tolerance=1e-4
    )

    assert [p["t"] for p in points] == sorted(t_grid)
    assert t_star == max(t_grid)
    for p in points:
        assert p["rel_err"] < 1e-4

        assert math.isclose(p["secant"], dhd, rel_tol=1e-3), "secant = d.Hd everywhere"
        assert math.isclose(
            p["dL"], p["t"] * g_dot + 0.5 * p["t"] ** 2 * dhd, rel_tol=1e-4
        )

    damping = 0.7

    norm_sq = g.dot(g).item()
    terms = {"g_dot": -norm_sq, "dhd": g.dot(h @ g).item(), "norm_sq": norm_sq}
    damped, radius = study.model_curve(
        loss_at, -g, 2.0, **terms, damping=damping, t_grid=t_grid, tolerance=0.1
    )

    expected = []
    for p in damped:
        err = 0.5 * p["t"] ** 2 * damping * g.dot(g).item() / abs(p["dL"])

        assert math.isclose(p["rel_err"], err, rel_tol=1e-3), (
            "the damping term is the error"
        )
        expected.append({"t": p["t"], "rel_err": err})

    assert min(t_grid) <= radius < max(t_grid)
    assert radius == validity_radius(expected, 0.1)


@pytest.mark.parametrize("damping", [0.0, 0.1])
def test_probe_model_validity_on_dense_quadratic(damping: float) -> None:
    """Check both curves and directional curvatures against explicit matrix products."""

    g, h = _quadratic()
    d0 = torch.linalg.solve(h + 0.1 * torch.eye(g.numel()), -g)
    loss_0 = 3.0
    grid = [0.25, 0.5, 1.0]

    options: dict[str, Any] = {"damping": damping, "t_grid": grid, "tolerance": 1e-3}
    options.update(n_lanczos_iter=300, generator=torch.Generator().manual_seed(0))
    loss = _quadratic_loss(g, h, loss_0)
    record = study.probe_model_validity(g, lambda z: h @ z, d0, loss, **options)

    dec = record["decomposition"]
    hd0 = h @ d0

    assert math.isclose(dec["g_dot_d0"], g.dot(d0).item(), rel_tol=1e-5)
    assert math.isclose(dec["d0_H_d0"], d0.dot(hd0).item(), rel_tol=1e-5)
    assert math.isclose(
        dec["lambda_norm_d0_sq"], damping * d0.dot(d0).item(), rel_tol=1e-5
    )

    assert math.isclose(
        dec["m_d0"], model_value(g, d0, hd0, damping=damping), rel_tol=1e-6
    )
    assert math.isclose(dec["eta_eff"], d0.norm().item() / g.norm().item())
    assert math.isclose(dec["eta_g"], -g.dot(d0).item() / g.dot(g).item(), rel_tol=1e-5)

    pay = record["payoff"]
    assert pay["m_kfac"] == dec["m_d0"] and pay["norm_d0"] == dec["norm_d0"]
    assert pay["loss_theta"] == loss_0
    assert math.isclose(pay["loss_d0"] - loss_0, record["curve_d0"][-1]["dL"])
    assert math.isclose(pay["rho"], (loss_0 - pay["loss_d0"]) / -pay["m_kfac"])

    sharp = record["sharpness"]
    lam_max = torch.linalg.eigvalsh(h.double()).max().item()
    for key in ("sigma", "lambda_max", "curv_vmax"):
        assert abs(sharp[key] - lam_max) <= 1e-3 * lam_max, (key, sharp[key], lam_max)

    assert sharp["g_dot_vmax"] <= 0.0 and abs(sharp["cos_d0_vmax"]) <= 1.0 + 1e-6
    g_hat = g / g.norm()
    assert math.isclose(
        sharp["curv_along_g"], g_hat.dot(h @ g_hat).item(), rel_tol=1e-4
    )

    assert math.isclose(sharp["curv_along_d0"], dec["d0_H_d0"] / dec["norm_d0"] ** 2)
    assert math.isclose(
        sharp["lambda_max_x_eta_eff"], sharp["lambda_max"] * dec["eta_eff"]
    )
    assert math.isclose(sharp["lambda_max_x_eta_g"], sharp["lambda_max"] * dec["eta_g"])

    assert [p["t"] for p in record["curve_vmax"]] == grid
    for p in record["curve_vmax"]:
        undamped = p["m"] - 0.5 * p["t"] ** 2 * damping * dec["norm_d0"] ** 2
        assert math.isclose(p["dL"], undamped, rel_tol=1e-3, abs_tol=1e-6)

    if damping == 0.0:
        assert record["t_star"] == record["t_star_vmax"] == max(grid)
        assert math.isclose(pay["rho"], 1.0, rel_tol=1e-4)


def test_count_kink_crossings_hand_built_bias_shift() -> None:
    """x = 0, pre-activations = biases [-1, -1, 1, 1]: shifting the biases by 2 t flips
    two units per example once t > 1/2 and none before."""
    torch.manual_seed(0)
    model = SegmentedMLP(in_dim=4, hidden=4, depth=1, num_classes=2).eval()
    fc0 = cast(nn.Linear, model.blocks[0])

    with torch.no_grad():
        fc0.bias.copy_(torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    params = group_major_params(model)

    bias = fc0.bias.detach().clone()
    parts = [
        torch.full_like(p, 2.0) if p is fc0.bias else torch.zeros_like(p)
        for p in params
    ]

    d0 = torch.cat([part.flatten() for part in parts])
    x = torch.zeros(3, 4)
    grid = [1.0, 0.0, 0.25]

    kinks = study.count_kink_crossings(
        model, trial_forward(model, params, 1.0), d0, x, grid
    )

    assert kinks["n_relu"] == x.shape[0] * bias.numel() and kinks["n_pool"] == 0
    rows = kinks["rows"]
    assert [r["t"] for r in rows] == sorted(grid)

    for row in rows:
        flips = ((bias > 0) != (bias + 2 * row["t"] > 0)).sum().item()
        assert row["relu_flips"] == x.shape[0] * flips
        assert row["relu_frac"] == flips / bias.numel()
        assert row["pool_changes"] == 0 and math.isnan(row["pool_frac"])

    assert torch.equal(fc0.bias, bias)


def test_count_kink_crossings_on_resnet18_counts_pool_windows() -> None:
    """Unchanged weights preserve all winners and a large displacement moves some."""
    torch.manual_seed(1)
    model = SegmentedResNet18(num_classes=10).eval()

    params = group_major_params(model)
    dim = sum(p.numel() for p in params)
    d0 = torch.randn(dim, generator=torch.Generator().manual_seed(2))
    d0 = 10.0 * d0 / d0.norm()
    x = torch.randn(2, 3, 32, 32)

    kinks = study.count_kink_crossings(
        model, trial_forward(model, params, 1.0), d0, x, [0.0, 1e-3, 1.0]
    )

    assert kinks["n_pool"] == 2 * 64 * 8 * 8, (
        "the stem max-pool: 64 x 8 x 8 windows per image"
    )
    assert kinks["n_relu"] > kinks["n_pool"]
    rows = kinks["rows"]

    assert rows[0]["relu_flips"] == 0 == rows[0]["pool_changes"], (
        "nothing moves at t = 0"
    )

    assert rows[-1]["relu_flips"] > 0
    assert 0.0 < rows[2]["relu_frac"] < 1.0 and 0.0 <= rows[2]["pool_frac"] <= 1.0
    assert rows[2]["pool_changes"] > 0, "a displacement of norm 10 moves some argmax"


def test_probing_does_not_change_the_kfac_step() -> None:
    """Compare a probed step with the uncorrected training step on identical weights."""
    protocol = replace(
        Exp7Config.b1_mlp(), measure_period=1, coupling_n_probes_online=1
    )

    cfg = Exp11Config(
        protocol=protocol, probe_steps=[0], n_lanczos_iter=2, t_grid=[0.1, 1.0]
    )

    def fresh() -> SegmentedMLP:
        """Reset initialisation before either update."""
        torch.manual_seed(0)
        return SegmentedMLP(in_dim=16, hidden=16, depth=2, num_classes=4)

    torch.manual_seed(3)
    x, y = torch.randn(32, 16), torch.randint(0, 4, (32,))

    reference_model, probed_model = fresh(), fresh()
    reference_trace = MethodTrace()

    run: dict[str, Any] = {"seed": 0, "device": _DEVICE}
    reference_hook = build_couplefac_hook(
        reference_model, protocol, tau=math.inf, trace=reference_trace, **run
    )

    reference_hook(StepCtx(model=reference_model, x=x, y=y, step=0, device=_DEVICE))

    probe_trace = study.ValidityTrace()
    probe_hook = study.build_validity_hook(probed_model, cfg, trace=probe_trace, **run)
    probe_hook(StepCtx(model=probed_model, x=x, y=y, step=0, device=_DEVICE))

    for a, b in zip(
        reference_model.parameters(), probed_model.parameters(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), "the same K-FAC step was applied"
    (reference_record,) = reference_trace.model_decrease

    (probe,) = probe_trace.probes
    for key in ("m_kfac", "loss_theta", "loss_d0", "norm_d0"):
        assert math.isclose(
            probe["payoff"][key], reference_record[key], rel_tol=1e-5
        ), key

    assert math.isclose(probe["payoff"]["rho"], reference_record["rho"], rel_tol=1e-4)
    assert len(probe_trace.losses) == 1
    assert math.isclose(
        probe_trace.losses[0], probe["payoff"]["loss_theta"], rel_tol=1e-5
    )

    # Unprobed updates still advance the trajectory.
    before = torch.cat(
        [p.detach().flatten() for p in probed_model.parameters()]
    ).clone()
    probe_hook(StepCtx(model=probed_model, x=x, y=y, step=1, device=_DEVICE))
    after = torch.cat([p.detach().flatten() for p in probed_model.parameters()])

    assert len(probe_trace.probes) == 1 and len(probe_trace.losses) == 2
    assert not torch.allclose(before, after)


def test_kfac_step_source_matches_the_provider_directly() -> None:
    """A direct K-FAC solve and the trajectory source give the same displacement."""
    torch.manual_seed(0)

    model = SegmentedMLP(in_dim=16, hidden=16, depth=2, num_classes=4)
    protocol = Exp7Config.b1_mlp()
    loss_fn = nn.CrossEntropyLoss()
    x, y = torch.randn(8, 16), torch.randint(0, 4, (8,))
    cur = ParamBlockEstimator(model, loss_fn).curvature(x, y)

    torch.manual_seed(123)
    d0 = study.STEP_SOURCES["kfac"](model, protocol).direction(cur, x, y)

    damping = protocol.damping

    fisher = protocol.fisher_type
    period = protocol.kfac_refresh_period
    provider = CurvlinopsKFACProvider(
        model, loss_fn, damping=damping, fisher_type=fisher, refresh_period=period
    )

    torch.manual_seed(123)
    provider.update(x, y)
    expected = provider.base_direction(cur.flat_grad)
    assert torch.equal(d0, expected)


def test_step_source_unknown_choice_is_rejected() -> None:
    """Reject an unknown optimiser at the command line."""
    parser = argparse.ArgumentParser()
    arguments.step_validity(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--step-source", "unknown"])


def test_sgd_step_source_is_minus_gradient() -> None:
    """Use the unscaled negative gradient as the SGD reference direction."""
    torch.manual_seed(0)

    model = SegmentedMLP(in_dim=8, hidden=8, depth=1, num_classes=3)
    loss_fn = nn.CrossEntropyLoss()
    x, y = torch.randn(4, 8), torch.randint(0, 3, (4,))
    cur = ParamBlockEstimator(model, loss_fn).curvature(x, y)

    d0 = study.STEP_SOURCES["sgd"](model, Exp7Config.b1_mlp()).direction(cur, x, y)
    assert torch.equal(d0, -cur.flat_grad)


def test_adam_step_source_accumulates_state_along_the_trajectory() -> None:
    """Check the accumulated moments against independent Adam updates."""
    torch.manual_seed(0)
    model = SegmentedMLP(in_dim=8, hidden=8, depth=1, num_classes=3)

    loss_fn = nn.CrossEntropyLoss()
    estimator = ParamBlockEstimator(model, loss_fn)
    protocol = Exp7Config.b1_mlp()
    x1, y1 = torch.randn(4, 8), torch.randint(0, 3, (4,))
    x2, y2 = torch.randn(4, 8), torch.randint(0, 3, (4,))

    source = study.STEP_SOURCES["adam"](model, protocol)
    reference = nn.Parameter(torch.zeros_like(estimator.curvature(x1, y1).flat_grad))
    adam = torch.optim.Adam([reference], lr=1e-3)

    for x, y in ((x1, y1), (x2, y2)):
        cur = estimator.curvature(x, y)
        before = reference.detach().clone()

        reference.grad = cur.flat_grad.clone()

        adam.step()
        actual = source.direction(cur, x, y)
        torch.testing.assert_close(
            actual, reference.detach() - before, atol=1e-8, rtol=1e-5
        )

    fresh = study.STEP_SOURCES["adam"](model, protocol)
    assert not torch.allclose(actual, fresh.direction(cur, x2, y2))


class _PerturbedTrainDataset(Dataset):
    """Perturb each image with both worker-local random number generators."""

    def __len__(self) -> int:
        """Provide two training batches."""
        return 8

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        """Encode both sample identity and random augmentation in the inputs."""
        x = torch.full((64,), float(idx)) + torch.rand(64) + random.random()
        return x, idx % 10


def _perturbed_loaders() -> tuple[DataLoader, DataLoader]:
    """Combine shuffled persistent workers with a fixed validation loader."""
    workers: dict[str, Any] = {"num_workers": 2, "persistent_workers": True}
    train = DataLoader(
        _PerturbedTrainDataset(), batch_size=4, shuffle=True, drop_last=True, **workers
    )

    val = DataLoader(
        TensorDataset(torch.zeros(4, 64), torch.zeros(4, dtype=torch.long)),
        batch_size=4,
    )
    return train, val


def test_reused_persistent_loader_leaks_rng_state_between_seeds() -> None:
    """Fresh workers reproduce an isolated draw; reused workers advance their RNG."""
    set_seed(44)
    solo = next(iter(_perturbed_loaders()[0]))

    set_seed(43)
    next(iter(_perturbed_loaders()[0]))
    set_seed(44)
    fresh = next(iter(_perturbed_loaders()[0]))
    torch.testing.assert_close(fresh, solo, atol=0, rtol=0)

    shared_loader, _ = _perturbed_loaders()
    set_seed(43)
    next(iter(shared_loader))
    set_seed(44)
    reused = next(iter(shared_loader))

    assert not torch.equal(solo[0], reused[0])


def _run_seeds_on_perturbed_loader(seeds: list[int]) -> dict[str, Any]:
    """Probe the first gradient from each independent training stream."""
    base = Exp11Config.b1_mlp()
    training = replace(base.protocol.training, seeds=seeds)
    protocol = replace(base.protocol, training=training)
    grids: dict[str, Any] = {"t_grid": [1.0], "kink_t_grid": [1.0]}

    cfg = Exp11Config(
        protocol=protocol, probe_steps=[0], step_source="sgd", n_lanczos_iter=2, **grids
    )
    return study.Exp11Runner(cfg, _DEVICE, loaders=_perturbed_loaders).run()


def test_first_batch_is_independent_of_previous_seeds() -> None:
    """Reordering trajectories preserves each seed's loss and gradient norm."""
    solo = _run_seeds_on_perturbed_loader([44])["seeds"]["seed_44"]
    shared = _run_seeds_on_perturbed_loader([43, 44])["seeds"]["seed_44"]

    assert solo["loss_trajectory"][0] == shared["loss_trajectory"][0]
    assert (
        solo["probes"][0]["decomposition"]["norm_d0"]
        == shared["probes"][0]["decomposition"]["norm_d0"]
    )


def _check_probe(probe: dict[str, Any], cfg: Exp11Config, loss: float) -> None:
    """Reconstruct the damped model and relative errors at the sampled displacements."""
    dec, pay = probe["decomposition"], probe["payoff"]
    assert pay["m_kfac"] == dec["m_d0"]
    expected = dec["g_dot_d0"] + 0.5 * (dec["d0_H_d0"] + dec["lambda_norm_d0_sq"])
    assert math.isclose(dec["m_d0"], expected, rel_tol=1e-6)

    change = pay["loss_d0"] - pay["loss_theta"]
    assert math.isclose(change, probe["curve_d0"][-1]["dL"], abs_tol=1e-9)
    assert math.isclose(pay["loss_theta"], loss, rel_tol=1e-5)
    assert probe["sharpness"]["lambda_max"] > 0

    for curve in (probe["curve_d0"], probe["curve_vmax"]):
        assert [p["t"] for p in curve] == sorted(cfg.t_grid)
        for p in curve:
            if p["dL"]:
                assert math.isclose(p["rel_err"], abs(p["dL"] - p["m"]) / abs(p["dL"]))

    assert math.isnan(probe["t_star"]) or probe["t_star"] in cfg.t_grid
    kinks = probe["kinks"]
    assert kinks["n_relu"] > 0 and kinks["n_pool"] == 0
    assert [r["t"] for r in kinks["rows"]] == sorted(cfg.kink_t_grid)

    assert all(0.0 <= r["relu_frac"] <= 1.0 for r in kinks["rows"])
    assert all(math.isnan(r["pool_frac"]) for r in kinks["rows"])


@pytest.mark.parametrize("source", ["kfac", "sgd", "adam"])
def test_trajectory_probes(source: str) -> None:
    """Follow each optimiser through the final requested pre-update measurement."""

    base = Exp11Config.b1_mlp()
    grids: dict[str, Any] = {"t_grid": [1.0, 1e-2, 0.1], "kink_t_grid": [1.0, 0.1]}
    cfg = replace(
        base, probe_steps=[2, 0], n_lanczos_iter=3, step_source=source, **grids
    )

    results = study.Exp11Runner(cfg, _DEVICE, loaders=_tiny_synthetic_loaders).run()
    json.dumps(results)
    meta = results["meta"]

    assert meta["step_source"] == source and meta["damping"] == cfg.protocol.damping
    assert meta["probe_steps"] == cfg.probe_steps and meta["t_grid"] == sorted(
        cfg.t_grid
    )

    assert meta["seeds"] == cfg.protocol.training.seeds
    assert meta["batch_size"] == cfg.protocol.training.batch_size
    (payload,) = results["seeds"].values()
    losses = payload["loss_trajectory"]
    assert payload["n_steps"] == len(losses) == max(cfg.probe_steps) + 1

    assert all(math.isfinite(loss) for loss in losses)
    assert len(payload["val_acc"]) == 1 and 0 <= payload["val_acc"][0] <= 1
    probes = payload["probes"]
    for probe, step in zip(probes, sorted(cfg.probe_steps), strict=True):
        assert probe["step"] == step

        _check_probe(probe, cfg, losses[step])

    agg = results["aggregate"]
    assert agg["n_seeds"] == len(results["seeds"])
    assert [p["step"] for p in agg["probes"]] == sorted(cfg.probe_steps)
    first, seed_first = agg["probes"][0], probes[0]

    maximum = seed_first["sharpness"]["lambda_max"]
    assert first["sharpness"]["lambda_max"] == {"mean": maximum, "std": 0.0}
    assert first["curve_d0"][0]["t"] == min(cfg.t_grid)
    assert first["kinks"]["n_relu"] == seed_first["kinks"]["n_relu"]


def test_trajectory_metadata() -> None:
    """Include the active environment and the chosen training protocol."""
    cfg = Exp11Config.b1_mlp()
    meta = study.Exp11Runner(cfg, _DEVICE)._meta()
    assert meta["model"] == cfg.protocol.model
    assert meta["step_source"] == cfg.step_source

    env = environment_block()
    assert env
    for key, value in env.items():
        assert meta[key] == value


def test_aggregate_over_two_seeds() -> None:
    """Average measurements on the shared grid and propagate missing radii."""
    seeds = {
        "seed_42": {"probes": [_probe(0, 1.0, 0.01, 4), _probe(20, 2.0, 0.1, 8)]},
        "seed_43": {"probes": [_probe(0, 3.0, math.nan, 6), _probe(20, 2.0, 0.1, 8)]},
    }

    agg = study._aggregate(seeds)
    assert agg["n_seeds"] == 2 and [p["step"] for p in agg["probes"]] == [0, 20]
    first = agg["probes"][0]
    assert first["decomposition"]["norm_d0"] == {"mean": 2.0, "std": 1.0}
    assert math.isnan(first["t_star"]["mean"]) and math.isnan(first["t_star"]["std"])

    (point,) = first["curve_d0"]
    assert point["t"] == seeds["seed_42"]["probes"][0]["curve_d0"][0]["t"]
    assert point["dL"] == {"mean": -2.0, "std": 1.0}
    assert point["rel_err"] == {"mean": 0.0, "std": 0.0}

    assert first["kinks"]["n_relu"] == 10 and first["kinks"]["n_pool"] == 0
    assert first["kinks"]["rows"] == [
        {"t": 1.0, "relu_flips": {"mean": 5.0, "std": 1.0}}
    ]
    assert agg["probes"][1]["t_star"] == {"mean": 0.1, "std": 0.0}


def test_profile_and_cli_overrides() -> None:
    """Select the synthetic protocol and override the batch and probe budgets."""
    parser = argparse.ArgumentParser()
    arguments.step_validity(parser)
    assert study.build_config(parser.parse_args([])) == Exp11Config.b1_cars()

    options = "--profile b1_mlp --batch-size 8 --probe-steps 0 20 --seeds 1 2"
    probes = "--damping 0.5 --tolerance 0.2 --n-lanczos-iter 5 --step-source adam"
    cfg = study.build_config(parser.parse_args(options.split() + probes.split()))
    assert cfg.protocol.model == "mlp" and cfg.protocol.dataset == "synthetic"

    training = cfg.protocol.training
    assert training.batch_size == 8 and training.seeds == [1, 2]
    assert cfg.protocol.damping == 0.5
    assert cfg.probe_steps == [0, 20] and cfg.tolerance == 0.2
    assert cfg.n_lanczos_iter == 5

    assert cfg.t_grid == Exp11Config.b1_mlp().t_grid
    assert cfg.step_source == "adam"
