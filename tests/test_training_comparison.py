"""Optimiser steps, damping, cross-block products and validation metrics."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import replace

# isort: split

from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from off_block_hessian import corrections as correction
from off_block_hessian.experiments import arguments

# isort: split

from off_block_hessian.corrections.damping import LM_RHO_HIGH, LM_RHO_LOW
from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider
from off_block_hessian.corrections.safeguard import model_value

# isort: split

from off_block_hessian.experiments import models
from off_block_hessian.experiments import training_comparison as study
from off_block_hessian.experiments.config import Exp7Config
from off_block_hessian.experiments.param_ops import group_major_params
from off_block_hessian.experiments.training import StepCtx

# isort: split

from off_block_hessian.hessian import ParamBlockEstimator, ParamGroupedModel
from tests import test_corrections as dense
from tests.test_block_profiles import classifier_logits, image_parameter_budget

_DEVICE = torch.device("cpu")


def _tiny_cfg() -> Exp7Config:
    """Use a single correction vector and measure every step."""
    cfg = Exp7Config(coupling_n_probes=1, overlay_rank=1, overlay_n_power_iter=1)
    return replace(cfg, measure_period=1, damping=1e-1)


def _resnet_batch(seed: int = 0) -> tuple[models.SegmentedResNet18, Tensor, Tensor]:
    """Use a convolutional network and a CIFAR-shaped synthetic minibatch."""
    torch.manual_seed(seed)
    model = models.SegmentedResNet18(num_classes=10)
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))

    return model, x, y


def _flat(model: ParamGroupedModel) -> Tensor:
    """Read the parameters in the order used for each update."""
    return torch.cat([p.detach().reshape(-1) for p in group_major_params(model)])


def _assert_hook_updates(
    model: ParamGroupedModel, ctx: StepCtx, hook: Callable[[StepCtx], None]
) -> None:
    """Require a finite, non-zero change to the live parameters."""

    before = _flat(model).clone()
    hook(ctx)
    after = _flat(model)
    assert torch.isfinite(after).all(), "update produced non-finite parameters"
    assert not torch.allclose(before, after), "hook did not change any parameter"


def _assert_payoff_recorded(trace: study.MethodTrace, model: ParamGroupedModel) -> None:
    """Check the measured directions and every ordered cross-block ratio."""
    n_blocks = len(model.get_param_groups())
    assert trace.n_hvp > 0, "every exact HVP must be counted"
    assert len(trace.model_decrease) == 1 and len(trace.cross_term) == 1
    entry = trace.model_decrease[0]

    assert entry["step"] == 0 and math.isfinite(entry["m_newton"])
    assert math.isfinite(entry["m_kfac"]) and math.isfinite(entry["m_overlay"])
    assert entry["m_overlay"] <= entry["m_kfac"] + 1e-6, "no-harm on the record"
    assert len(trace.cross_term[0]["pairs"]) == n_blocks * (n_blocks - 1)
    assert len(trace.cross_term[0]["denom"]) == n_blocks


def _mlp_batch(seed: int = 0) -> tuple[models.SegmentedMLP, Tensor, Tensor]:
    """Use a batch wider than the linear layers to exercise EKFAC."""
    torch.manual_seed(seed)
    model = models.SegmentedMLP(in_dim=16, hidden=16, depth=2, num_classes=4).to(
        _DEVICE
    )

    x = torch.randn(32, 16, device=_DEVICE)
    y = torch.randint(0, 4, (32,), device=_DEVICE)
    return model, x, y


def test_newton_cg_solves_damped_system() -> None:
    """Compare a positive definite solve with dense linear algebra."""
    torch.manual_seed(0)

    n = 12
    root = torch.randn(n, n)
    a = root @ root.t() + torch.eye(n)  # SPD
    damping = 0.1
    grad = torch.randn(n)

    solve = study._newton_cg(
        grad, lambda v: a @ v, damping=damping, max_iter=n + 10, tol=1e-12
    )
    expected = torch.linalg.solve(a + damping * torch.eye(n), -grad)

    assert torch.allclose(solve.direction, expected, atol=1e-4), (
        f"Newton-CG residual {(solve.direction - expected).norm().item():.2e}"
    )
    assert not solve.negative_curvature and 1 <= solve.n_iter <= n + 10


def test_newton_cg_reports_negative_curvature() -> None:
    """The conjugate gradient method stops at the first direction of negative curvature."""
    n = 6
    a = -torch.eye(n)  # The curvature remains negative after damping.
    grad = torch.ones(n)
    solve = study._newton_cg(grad, lambda v: a @ v, damping=0.1, max_iter=20)

    assert solve.negative_curvature and solve.n_iter == 1
    assert torch.equal(solve.direction, -grad), "first-step exit: steepest descent"


@pytest.mark.parametrize("kind", ["kfac", "ekfac"])
@pytest.mark.parametrize("corrected", [False, True])
def test_preconditioned_update(kind: str, corrected: bool) -> None:
    """Compare the pure and corrected updates for each factorisation."""

    model, x, y = _resnet_batch() if kind == "kfac" else _mlp_batch()
    cfg = _tiny_cfg()
    trace = study.MethodTrace()
    tau = cfg.tau if corrected else math.inf

    hook = study.build_couplefac_hook(
        model, cfg, tau=tau, kind=kind, seed=0, device=_DEVICE, trace=trace
    )
    ctx = StepCtx(model=model, x=x, y=y, step=0, device=_DEVICE)

    _assert_hook_updates(model, ctx, hook)
    _assert_payoff_recorded(trace, model)
    assert trace.n_refresh_failed == 0
    entry = trace.model_decrease[0]
    pairs = trace.cross_term[0]["pairs"].values()

    if not corrected:
        assert trace.n_proposed == trace.n_accepted == trace.n_reject == 0
        assert entry["accepted"] and entry["n_pairs"] == 0
        assert entry["m_overlay"] == entry["m_kfac"]
        assert all(math.isnan(pair["coupling"]) for pair in pairs)

    else:
        assert all(math.isfinite(pair["coupling"]) for pair in pairs)
        assert trace.n_accepted + trace.n_reject == trace.n_proposed

        if kind == "kfac":
            assert entry["n_pairs"] > 0 and trace.n_proposed == 1
            assert entry["accepted"] == (trace.n_accepted == 1)


def test_newton_cg_hook_updates() -> None:
    """Charge the solve and the extra model product to the same step."""
    model, x, y = _resnet_batch()
    trace = study.MethodTrace()
    hook = study.build_newton_cg_hook(model, _tiny_cfg(), device=_DEVICE, trace=trace)
    ctx = StepCtx(model=model, x=x, y=y, step=0, device=_DEVICE)

    _assert_hook_updates(model, ctx, hook)
    assert trace.n_hvp > 0 and trace.cross_term == []
    (entry,) = trace.model_decrease

    assert entry["step"] == 0 and math.isfinite(entry["m_newton"])
    assert 1 <= entry["n_hvp_newton"] <= trace.n_hvp - 1, "the solve, then m_newton"
    assert trace.n_newton_solves == 1
    assert trace.n_newton_negative_curvature == int(entry["newton_negative_curvature"])

    assert entry["damping"] == _tiny_cfg().damping, "taken with lambda_0"
    assert math.isclose(
        entry["rho"], (entry["loss_theta"] - entry["loss_newton"]) / -entry["m_newton"]
    ), "rho of the Newton step itself"
    assert trace.damping_trajectory[0][0] == 0, "one LM update, at the record"


def test_hvp_counter_matches_oracle_calls() -> None:
    """Match the Hessian-product count to oracle calls for corrected and base directions."""
    gen = torch.Generator().manual_seed(21)
    g, h, ranges = dense._build_quadratic([4, 4, 4], coupling_scale=0.7, gen=gen)
    calls: list[int] = []

    def oracle(u: Tensor) -> Tensor:
        """Track requests independently of the training trace."""
        calls.append(1)
        return h @ u

    opt = correction.CoupleFacOptimizer(
        provider=dense._ExactKFAC(h, ranges),
        overlay=correction.CoupleFacOverlay(rank=2, n_power_iter=4),
        tau=0.0,
    )

    trace = study.MethodTrace()

    coupling = dense._coupling(h, ranges)
    opt.compute_direction(
        g, trace.counting(oracle), coupling, refresh=True, generator=gen
    )

    assert trace.n_hvp == len(calls) > 2, f"counter {trace.n_hvp} vs {len(calls)}"

    # An empty selection uses a single Hessian product, H d₀.
    calls.clear()
    trace = study.MethodTrace()

    base = correction.CoupleFacOptimizer(
        provider=dense._ExactKFAC(h, ranges), tau=math.inf
    )

    report = base.compute_direction(
        g, trace.counting(oracle), coupling, refresh=True, generator=gen
    )

    assert trace.n_hvp == len(calls) == 1
    assert report.decision.accepted and report.n_selected_pairs == 0


def test_cross_term_ratios_match_dense() -> None:
    """eps(v, w) = ||H[s_v, s_w] d0[s_w]|| / ||H[s_v, s_v] d0[s_v]|| on the explicit H."""
    gen = torch.Generator().manual_seed(22)
    g, h, ranges = dense._build_quadratic([4, 4, 4], coupling_scale=0.5, gen=gen)
    d0 = dense._ExactKFAC(h, ranges).base_direction(g)
    ratios, denoms = study._cross_term_ratios(dense._hvp_of(h), d0, ranges)

    names = list(ranges)
    assert set(ratios) == {(v, w) for v in names for w in names if v != w}
    assert set(denoms) == set(names)

    for (v, w), eps in ratios.items():
        sv, sw = ranges[v], ranges[w]
        expected = (h[sv, sw] @ d0[sw]).norm().item() / (
            h[sv, sv] @ d0[sv]
        ).norm().item()

        assert abs(eps - expected) < 1e-6, f"eps({v},{w}) = {eps} != {expected}"
    for v, denom in denoms.items():
        sv = ranges[v]
        expected = (h[sv, sv] @ d0[sv]).norm().item()
        assert abs(denom - expected) < 1e-6, f"denom({v}) = {denom} != {expected}"

    zero = torch.zeros_like(d0)  # A zero diagonal action leaves the ratio undefined.
    zero_ratios, zero_denoms = study._cross_term_ratios(dense._hvp_of(h), zero, ranges)
    assert all(math.isnan(eps) for eps in zero_ratios.values())
    assert all(denom == 0.0 for denom in zero_denoms.values())


def _short_comparison(methods: list[str], **options: Any) -> Exp7Config:
    """Use a short synthetic trajectory with several complete refresh periods."""

    base = Exp7Config.b1_mlp()
    training = replace(base.training, epochs=1, max_steps=25, seeds=[42])
    config = replace(
        base, training=training, methods=methods, measure_period=5, hessian_batch_size=8
    )

    settings: dict[str, Any] = {
        "coupling_n_probes": 1,
        "overlay_rank": 1,
        "overlay_n_power_iter": 1,
    }

    return replace(config, **(settings | options))


def _compare(cfg: Exp7Config) -> dict[str, Any]:
    """Read one trajectory for each method after checking JSON serialisation."""
    results = study.Exp7Runner(cfg, _DEVICE).run()
    json.dumps(results)
    (seed,) = cfg.training.seeds
    return {m: results[m]["seeds"][f"seed_{seed}"] for m in cfg.methods}


def _check_epoch(payload: dict[str, Any], cfg: Exp7Config) -> None:
    """Check the one-epoch midpoint, elapsed time and correction counts."""
    assert payload["n_steps"] == cfg.training.max_steps
    assert payload["hessian_batch_size"] == cfg.hessian_batch_size
    assert len(payload["val_acc"]) == len(payload["wall_sec_per_epoch"]) == 1
    assert payload["wall_sec_per_epoch"][0] > 0

    assert payload["phi"]["init"] == payload["phi"]["mid"]
    for key in ("init", "final"):
        report = payload["phi"][key]
        assert len(report["diag_frob"]) == len(report["group_sizes"])
        assert math.isfinite(report["phi"]) and report["coupling"]

    guard = payload["safeguard"]
    assert guard["n_proposed"] >= guard["n_reject"]
    assert sum(guard["n_reject_by"].values()) == guard["n_reject"]


def test_training_comparison_on_synthetic_data() -> None:
    """Only second-order methods record products; only the overlay proposes steps."""
    cfg = _short_comparison(["kfac", "kfac+overlay", "newton_cg", "sgd"])
    results = _compare(cfg)
    for payload in results.values():
        _check_epoch(payload, cfg)

    overlay = results["kfac+overlay"]
    steps = list(range(0, overlay["n_steps"], cfg.measure_period))
    assert [e["step"] for e in overlay["model_decrease"]] == steps
    assert [e["step"] for e in overlay["cross_term"]] == steps
    n_blocks = len(study.build_model(cfg).get_param_groups())

    for record in overlay["cross_term"]:
        assert len(record["pairs"]) == n_blocks * (n_blocks - 1)
        assert len(record["denom"]) == n_blocks
    assert overlay["hvp_per_epoch"][0] > 0

    guard = overlay["safeguard"]
    refreshes = sum(e["n_pairs"] > 0 for e in overlay["model_decrease"])
    assert guard["n_proposed"] == cfg.measure_period * refreshes > 0
    acceptance = 1 - guard["n_reject"] / guard["n_proposed"]
    assert guard["accept_rate_per_epoch"][0] == pytest.approx(acceptance)

    kfac = results["kfac"]
    assert [e["step"] for e in kfac["model_decrease"]] == steps
    assert kfac["safeguard"]["n_proposed"] == 0
    assert math.isnan(kfac["safeguard"]["accept_rate_per_epoch"][0])

    newton = results["newton_cg"]
    assert newton["cross_term"] == []
    assert newton["newton_cg"]["n_solves"] == newton["n_steps"]
    assert 0 <= newton["newton_cg"]["n_negative_curvature"] <= newton["n_steps"]
    assert [e["step"] for e in newton["model_decrease"]] == steps

    sgd = results["sgd"]
    assert sgd["model_decrease"] == [] and sgd["cross_term"] == []

    assert sgd["damping_trajectory"] == [], "no damping in a first-order method"
    assert sgd["hvp_per_epoch"] == [0]
    assert math.isnan(sgd["safeguard"]["accept_rate_per_epoch"][0])
    assert sgd["safeguard"]["n_proposed"] == 0 == sgd["safeguard"]["n_reject"]
    assert sgd["safeguard"]["n_refresh_failed"] == 0


def _tiny_synthetic_pair() -> tuple[DataLoader, DataLoader]:
    """Build a fresh synthetic dataset and loader pair."""
    x, y = torch.randn(8, 64), torch.randint(0, 10, (8,))

    return (
        DataLoader(TensorDataset(x, y), batch_size=4, shuffle=True, drop_last=True),
        DataLoader(TensorDataset(x, y), batch_size=4),
    )


def test_independent_training_loaders() -> None:
    """Build a fresh training loader for each independent seed."""
    calls: list[tuple[DataLoader, DataLoader]] = []

    def fake_build_loaders(cfg: Exp7Config) -> tuple[DataLoader, DataLoader]:
        """Keep the streams alive to check their identities after training."""
        pair = _tiny_synthetic_pair()
        calls.append(pair)
        return pair

    with patch.object(study, "build_loaders", fake_build_loaders):
        base = _short_comparison(["sgd"])
        training = replace(base.training, epochs=1, max_steps=1, seeds=[43, 44])

        cfg = replace(base, training=training, hessian_batch_size=4)

        study.Exp7Runner(cfg, _DEVICE).run()

    streams = [train for train, _ in calls[1:]]
    assert len({id(loader) for loader in streams}) == len(training.seeds)


def _check_safeguard(entry: dict[str, Any], cfg: Exp7Config) -> None:
    """Check every accepted step against the model, norm and measured trial loss."""
    for key in ("m_kfac", "m_overlay", "m_newton", "norm_d0", "norm_d1"):
        assert math.isfinite(entry[key]), (entry["step"], key)
    assert entry["m_overlay"] <= entry["m_kfac"] + 1e-6

    if entry["accepted"]:
        assert entry["norm_d1"] <= cfg.tr_ratio * entry["norm_d0"] + 1e-9
        assert entry["rejected_by"] is None

        if entry["n_pairs"] > 0:
            assert entry["loss_d1"] <= entry["loss_d0"]
    else:
        assert entry["rejected_by"] in {"ratio", "model", "loss"}


def test_overlay_stability_across_epochs() -> None:
    """Keep accepted updates inside the trust region over repeated refreshes."""

    overlay = {
        "coupling_n_probes_online": 2,
        "overlay_rank": 2,
        "overlay_n_power_iter": 2,
    }

    base = _short_comparison(["kfac", "kfac+overlay"], **overlay)
    training = replace(base.training, epochs=2, max_steps=60)

    cfg = replace(base, training=training, measure_period=10)

    results = _compare(cfg)

    for payload in results.values():
        assert payload["n_steps"] == training.max_steps
        assert len(payload["val_loss"]) == training.epochs
        assert all(math.isfinite(loss) for loss in payload["val_loss"])

        steps = range(0, payload["n_steps"], cfg.measure_period)
        for entry, step in zip(payload["model_decrease"], steps, strict=True):
            assert entry["step"] == step
            _check_safeguard(entry, cfg)

    overlay = results["kfac+overlay"]
    assert overlay["safeguard"]["n_proposed"] == overlay["n_steps"]
    assert all(e["n_pairs"] > 0 for e in overlay["model_decrease"])


def test_damping_shared_by_provider_overlay_and_oracle() -> None:
    """Each refresh must read the same damping in all three solves and the model."""
    model, x, y = _mlp_batch()
    loss_fn = nn.CrossEntropyLoss()

    damping = correction.Damping.fixed(0.1)
    provider = CurvlinopsKFACProvider(model, loss_fn, damping=damping, refresh_period=1)
    overlay = correction.CoupleFacOverlay(rank=1, n_power_iter=1, damping=damping)

    optimizer = correction.CoupleFacOptimizer(
        provider=provider, overlay=overlay, tau=0.0, params=group_major_params(model)
    )
    estimator = ParamBlockEstimator(model, loss_fn, n_probes=1)
    trace = study.MethodTrace()

    gen = torch.Generator().manual_seed(0)
    lambdas = (0.1, 0.4, 0.05)
    for step, lam in enumerate(lambdas):
        damping.value = lam
        provider.update(x, y)

        cur = estimator.curvature(x, y)
        g = cur.flat_grad
        report = optimizer.compute_direction(
            g, cur.hvp, cur.coupling(), refresh=True, generator=gen
        )

        fresh = CurvlinopsKFACProvider(model, loss_fn, damping=lam).update(x, y)
        assert torch.allclose(report.d0, fresh.base_direction(g)), (
            f"provider at lambda = {lam}"
        )

        hd0 = cur.hvp(report.d0)
        subspace = optimizer._subspace
        assert subspace is not None and report.n_selected_pairs > 0

        d1 = overlay.correct(g, report.d0, hd0, subspace)
        d1_float = correction.CoupleFacOverlay(
            rank=1, n_power_iter=1, damping=lam
        ).correct(g, report.d0, hd0, subspace)
        assert torch.equal(d1, d1_float), f"overlay at lambda = {lam}"

        assert math.isclose(
            report.decision.m0,
            model_value(g, report.d0, hd0, damping=lam),
            rel_tol=1e-6,
        ), f"safeguard at lambda = {lam}"

        problem = g, cur.hvp, report, provider.block_ranges()
        study._record_payoff(
            trace, step, *problem, {}, damping=damping, loss_at=lambda direction: 0.0
        )

        entry = trace.model_decrease[-1]
        assert entry["damping"] == lam
        d_newton = study._newton_cg(g, cur.hvp, damping=lam, max_iter=20).direction

        assert math.isclose(
            entry["m_newton"],
            model_value(g, d_newton, cur.hvp(d_newton), damping=lam),
            rel_tol=1e-6,
        ), f"oracle at lambda = {lam}"

        del cur
    assert [lam for _, lam in trace.damping_trajectory] == list(lambdas)


def test_adaptive_damping_on_synthetic_data() -> None:
    """The observed reduction sets the next record's damping, within bounds."""
    cfg = _short_comparison(["kfac+overlay", "newton_cg"], damping_adapt=True)
    results = _compare(cfg)
    low, high = cfg.damping_bounds

    for method, payload in results.items():
        records = payload["model_decrease"]
        trajectory = payload["damping_trajectory"]

        assert [step for step, _ in trajectory] == [e["step"] for e in records]
        steps = range(0, payload["n_steps"], cfg.measure_period)
        assert [e["step"] for e in records] == list(steps)
        assert records[0]["damping"] == cfg.damping, "the first record: lambda_0"

        newton = method == "newton_cg"
        m0_key, after_key = (
            ("m_newton", "loss_newton") if newton else ("m_kfac", "loss_d0")
        )

        for entry, (_, after) in zip(records, trajectory, strict=True):
            lam, rho, m0 = entry["damping"], entry["rho"], entry[m0_key]
            assert math.isclose(
                rho, (entry["loss_theta"] - entry[after_key]) / -m0, rel_tol=1e-9
            ), "rho is the recorded actual over the recorded predicted reduction"

            if m0 >= 0.0 or math.isnan(rho) or rho < LM_RHO_LOW:
                expected = min(lam * cfg.damping_factor, high)
            elif rho > LM_RHO_HIGH:
                expected = max(lam / cfg.damping_factor, low)

            else:
                expected = lam
            assert math.isclose(after, expected), (
                f"{method} step {entry['step']}: {lam} -> {after} at rho = {rho}"
            )

        for (_, previous), entry in zip(trajectory[:-1], records[1:], strict=True):
            assert entry["damping"] == previous, "set at a record, in force at the next"
        assert len({e["damping"] for e in records}) > 1, (
            f"{method}: the rule never moved lambda"
        )


def test_fixed_damping_still_records_reduction() -> None:
    """Record the reduction ratio while holding the damping coefficient fixed."""
    cfg = _short_comparison(["kfac"], damping_adapt=False)
    cfg = replace(cfg, training=replace(cfg.training, max_steps=15))
    payload = _compare(cfg)["kfac"]

    steps = range(0, payload["n_steps"], cfg.measure_period)
    assert all(e["damping"] == cfg.damping for e in payload["model_decrease"])
    assert payload["damping_trajectory"] == [(s, cfg.damping) for s in steps]
    assert all(math.isfinite(e["rho"]) for e in payload["model_decrease"])


def test_damping_adapt_flag_turns_the_rule_on() -> None:
    """``--damping`` sets lambda_0, fixed by default; ``--damping-adapt`` opts in."""
    parser = argparse.ArgumentParser()
    arguments.training_comparison(parser)

    frozen = study.build_config(
        parser.parse_args(["--profile", "b1_mlp", "--damping", "0.5"])
    )
    assert frozen.damping == 0.5 and not frozen.damping_adapt
    assert study._damping_of(frozen) == correction.Damping.fixed(0.5)

    adaptive = study.build_config(
        parser.parse_args(
            ["--profile", "b1_mlp", "--damping", "0.5", "--damping-adapt"]
        )
    )

    assert adaptive.damping == 0.5 and adaptive.damping_adapt
    assert study._damping_of(adaptive) == correction.Damping(0.5)


def test_group_major_params_is_group_major() -> None:
    """The flat layout must contain every model parameter in declared group order."""
    model = models.SegmentedResNet18(num_classes=10)
    expected = [p for params in model.get_param_groups().values() for p in params]
    flat = group_major_params(model)

    assert len(flat) == len(expected) and all(
        a is b for a, b in zip(flat, expected, strict=True)
    ), "params must follow get_param_groups (group-major) order"
    assert sum(p.numel() for p in flat) == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("name", ["resnet18", "resnet50"])
def test_image_profile_matches_the_requested_parameter_budget(name: str) -> None:
    """Check classifier output width and preserve the expected backbone parameter count."""
    cfg = Exp7Config(model=name, num_classes=7, pretrained=False)
    budget = image_parameter_budget(name, cfg.num_classes)

    model = study.build_model(cfg)
    classifier_logits(model, torch.randn(2, 3, 32, 32), cfg.num_classes)
    assert sum(p.numel() for p in model.parameters()) == budget


def test_mlp_profile_classifies_synthetic_feature_vectors() -> None:
    """Partition the tabular classifier and honour the requested output width."""
    cfg = replace(Exp7Config.b1_mlp(), num_classes=7)
    classifier_logits(study.build_model(cfg), torch.randn(3, 64), cfg.num_classes)


def test_unknown_training_backbone_is_rejected() -> None:
    """Reject an unsupported architecture with an explicit error."""
    with pytest.raises(ValueError):
        study.build_model(Exp7Config(model="vit"))


def test_epochs_to_target_and_aggregate() -> None:
    """Average final accuracy over all seeds and time to target over seeds that reach it."""
    assert study._epochs_to_target([0.1, 0.5, 0.9, 0.95], 0.9) == 3, (
        "first crossing at epoch 3"
    )

    assert study._epochs_to_target([0.1, 0.2], 0.9) is None, (
        "never reaching target -> None"
    )

    per_seed = {
        "seed_1": {"final_acc": 0.8, "epochs_to_target": 3},
        "seed_2": {"final_acc": 0.9, "epochs_to_target": None},
    }
    agg = study.aggregate_method(per_seed, target=0.9)

    assert abs(agg["final_acc_mean"] - 0.85) < 1e-9, "final-acc mean"
    assert agg["n_reached_target"] == 1, "one seed reached target"
    assert agg["epochs_to_target_mean"] == 3.0, "mean over reached seeds only"
    assert agg["n_seeds"] == 2
