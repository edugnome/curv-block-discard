"""Synthetic checks of K-FAC capture, curvature replay and endpoint comparisons."""

from __future__ import annotations

import gc
import json
import random
import weakref

# isort: split

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.safeguard import (
    TrustRegionSafeguard,
    model_value,
)

# isort: split

from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import pilot
from off_block_hessian.experiments.config import Exp7Config
from off_block_hessian.experiments.param_ops import group_major_params, trial_forward
from off_block_hessian.experiments.training import StepCtx

# isort: split

from off_block_hessian.records.factors import to_space


class TinyModel(nn.Module):
    """A smooth two-group classifier with mutable BatchNorm statistics."""

    def __init__(self):
        """Use double precision to resolve changes in the replayed derivatives."""
        super().__init__()
        self.first = nn.Linear(2, 3)
        self.bn = nn.BatchNorm1d(3)

        self.act = nn.Tanh()
        self.last = nn.Linear(3, 2)
        self.double()

    def forward(self, x):
        """Classify a batch after normalising the hidden features."""
        return self.last(self.act(self.bn(self.first(x))))

    def get_param_groups(self):
        """Assign normalisation parameters to the input block."""
        return {
            "first": [*self.first.parameters(), *self.bn.parameters()],
            "last": list(self.last.parameters()),
        }


class TinyBranchModel(nn.Module):
    """A small convolutional classifier with repeated and spatial branch choices."""

    def __init__(self):
        """Combine a reused in-place ReLU with max pooling."""
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 1)
        self.bn = nn.BatchNorm2d(2)

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Linear(2, 2)
        self.double()

    def forward(self, x):
        """Use the same rectifier at two different preactivations."""
        value = self.relu(self.bn(self.conv(x)))
        value = self.relu(value + 0.1)
        return self.head(self.pool(value).mean((2, 3)))

    def get_param_groups(self):
        """Separate the convolution and normalisation from the classifier."""
        return {
            "first": [*self.conv.parameters(), *self.bn.parameters()],
            "last": list(self.head.parameters()),
        }


class TinyProvider:
    """A deterministic direction with a refresh that updates buffers and RNGs."""

    def __init__(self, model):
        """Keep the training model so its running statistics can change."""
        self.model = model

    def update(self, x, y):
        """Consume all three CPU random streams after a training forward pass."""
        with torch.no_grad():
            self.model(x)

        random.random()
        np.random.rand()
        torch.rand(())

    def base_direction(self, grad):
        """Take a small step by scaling the negative gradient directly."""
        return -0.02 * grad


def sample():
    """Construct a labelled batch with variation in both input coordinates."""
    x = torch.tensor(
        [[0.4, -1.0], [1.1, 0.2], [-0.7, 0.5], [0.9, 1.3]], dtype=torch.float64
    )
    return x, torch.tensor([0, 1, 0, 1])


def config():
    """Select the single available block pair of the synthetic classifier."""
    base = Exp7Config.b1_cars()
    base = replace(base, model="tiny", pretrained=False, coupling_n_probes_online=2)

    return replace(
        base, overlay_rank=1, overlay_n_power_iter=1, overlay_max_pairs=1, tau=-1.0
    )


def captured(branches=False):
    """Save the first pre-update state of a smooth or branched model."""
    torch.manual_seed(63)
    model = (TinyBranchModel() if branches else TinyModel()).train()
    saved: list[dict[str, Any]] = []

    provider = TinyProvider(model)
    hook = cd.build_capture_hook(
        model, config(), seed=42, steps=[0], sink=saved.append, provider=provider
    )

    x, y = sample()
    if branches:
        x = torch.linspace(-1, 1, 64, dtype=torch.float64).reshape(4, 1, 4, 4)
    hook(StepCtx(model, x, y, 0, torch.device("cpu")))
    return saved[0]


def test_capture_on_off_preserves_trajectory_rng_and_pre_gradient_buffers():
    """Check that capture preserves forward counts and all subsequent random streams."""

    selected = [0, 1]

    def run(enabled):
        """Run the same seeded trajectory with capture enabled or disabled."""
        random.seed(4)
        np.random.seed(4)
        torch.manual_seed(4)

        model = TinyModel().train()
        records: list[dict[str, Any]] = []
        steps = selected if enabled else []
        provider = TinyProvider(model)

        options: dict[str, Any] = dict(
            seed=42, steps=steps, sink=records.append, provider=provider
        )
        hook = cd.build_capture_hook(model, config(), **options)

        x, y = sample()
        for step in selected:
            hook(StepCtx(model, x, y, step, torch.device("cpu")))
        return model, records, cd.execution_state()

    plain, _, plain_rng = run(False)
    model, records, rng = run(True)
    for key, tensor in plain.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[key]), key

    assert torch.equal(rng["torch_cpu"], plain_rng["torch_cpu"])
    assert rng["python"] == plain_rng["python"]
    assert rng["numpy"] == plain_rng["numpy"]

    for step, record in zip(selected, records, strict=True):
        # Each step has two forward passes. The capture follows the first, which refreshes the factors.
        assert record["state_dict"]["bn.num_batches_tracked"].item() == 2 * step + 1
        assert record["step"] == step
        assert record["modes"]["bn"]
        assert torch.equal(record["x"], sample()[0])


def test_capture_roundtrip_weights_only_replay_and_no_live_buffer_updates(tmp_path):
    """Replay the saved batch to reproduce the gradient and preserve live buffers."""
    payload = captured()
    destination = tmp_path / "state"
    cd.write_capture(destination, payload, provenance={"test": True})

    loaded, manifest = cd.load_capture(destination)
    assert manifest["sha256"] == cd.file_sha256(destination / "state.pt")
    safe = torch.load(destination / "state.pt", weights_only=True)
    assert safe["step"] == payload["step"]

    model = TinyModel()
    cd.restore_model(model, loaded)
    before = {key: value.clone() for key, value in model.state_dict().items()}

    generator = torch.Generator().manual_seed(1)
    tolerances = cd.Tolerances(grad_rtol=1e-10, hvp_rtol=1e-9, atol=1e-12)
    cur, checks = cd.replay_curvature(
        model, loaded, n_probes=2, generator=generator, tolerances=tolerances
    )

    assert checks["loss"]["passed"] and checks["gradient"]["passed"]
    assert torch.allclose(cur.flat_grad, payload["g0"], atol=1e-12, rtol=1e-10)
    assert torch.isfinite(cur.hvp(payload["d0"])).all()
    for key, tensor in before.items():
        assert torch.equal(tensor, model.state_dict()[key]), key

    with pytest.raises(FileExistsError):
        cd.write_capture(destination, payload, provenance={})
    assert cd.load_capture(destination)[1]["sha256"] == manifest["sha256"]


def test_capture_corruption_is_not_silently_replayed(tmp_path):
    """Detect appended bytes before attempting to load the tensor payload."""
    folder = tmp_path / "state"
    cd.write_capture(folder, captured(), provenance={})
    with (folder / "state.pt").open("ab") as stream:
        stream.write(b"bad")

    with pytest.raises(ValueError):
        cd.load_capture(folder)


@pytest.mark.parametrize("field", ["state_hashes", "seed", "step"])
def test_capture_manifest_must_match_tensor_payload(tmp_path, field):
    """Reject a manifest for a different state even if the file digest agrees."""
    folder = tmp_path / "capture"
    cd.write_capture(folder, captured(), provenance={})

    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())

    if field == "state_hashes":
        manifest[field].popitem()
    else:
        manifest[field] += 1

    cd.write_json(path, manifest)
    with pytest.raises(cd.InvalidProbe):
        cd.load_capture(folder)


def test_execution_context_restores_rng_backend_and_failure():
    """Restore RNGs and backend flags even if a measurement raises."""
    before = cd.execution_state()

    with pytest.raises(RuntimeError):
        with cd.isolated_execution(before):
            random.random()
            np.random.rand()
            torch.rand(3)

            torch.use_deterministic_algorithms(not before["backend"]["deterministic"])
            raise RuntimeError("injected")

    after = cd.execution_state()
    assert torch.equal(before["torch_cpu"], after["torch_cpu"])
    assert before["python"] == after["python"]
    assert before["numpy"] == after["numpy"]
    assert before["backend"] == after["backend"]


@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_execution_restores_matmul_precision(precision: str) -> None:
    """Replay the saved arithmetic and leave the caller's precision readable."""
    previous = torch.get_float32_matmul_precision()

    try:
        torch.set_float32_matmul_precision(precision)
        captured = cd.execution_state()
        torch.set_float32_matmul_precision("highest" if precision == "medium" else "medium")
        caller = cd.execution_state()

        with cd.isolated_execution(captured):
            assert cd.execution_state()["backend"] == captured["backend"]
        assert cd.execution_state()["backend"] == caller["backend"]
    finally:
        torch.set_float32_matmul_precision(previous)


def test_execution_rejects_inconsistent_tf32_flag() -> None:
    """Reject a TF32 flag that conflicts with the saved arithmetic precision."""
    captured = cd.execution_state()
    backend = captured["backend"]
    backend["matmul_tf32"] = not backend["matmul_tf32"]

    with pytest.raises(cd.InvalidProbe), cd.isolated_execution(captured):
        pytest.fail("Entered a measurement with inconsistent arithmetic settings")


def quadratic_bundle(dtype=torch.float64):
    """Return an indefinite quadratic with a full-rank identity basis."""
    h = torch.tensor([[1.5, 0.7], [0.7, -0.4]], dtype=torch.float64)
    g = torch.tensor([0.3, -0.2], dtype=torch.float64)
    d0 = torch.tensor([-0.4, 0.2], dtype=torch.float64)

    h, g, d0 = h.to(dtype), g.to(dtype), d0.to(dtype)
    vals, vecs = torch.linalg.eigh(h)
    eye = torch.eye(2, dtype=dtype)
    u = OverlaySubspace((("a", "b"),), ((slice(0, 2), eye),), eye, 2, vals, vecs)
    return h, g, d0, u


def quadratic_decision(h, g, d0, correction):
    """Evaluate the production safeguard on a dense quadratic and constant loss."""
    options: dict[str, Any] = dict(tr_ratio=2.0, damping=1.0, loss_at=lambda _: 1.0)
    return TrustRegionSafeguard().accept(
        g, d0, d0 + correction, lambda d: h @ d, hd0=h @ d0, **options
    )


def test_reduced_original_model_matches_independent_dense_values_without_basis(
    monkeypatch,
):
    """Compare the reduced form with a direct calculation in parameter space."""
    h, g, d0, u = quadratic_bundle()

    monkeypatch.setattr(
        OverlaySubspace, "basis", property(lambda _: pytest.fail("dense U forbidden"))
    )
    reduced = cd.reduce_original(g, d0, h @ d0, u, damping=0.8)

    for c in [torch.zeros_like(g), torch.tensor([0.1, -0.3], dtype=g.dtype)]:
        d = d0 + u.lift(c)
        values = cd.original_model_values(reduced, c, norm_sq=d.dot(d).item())
        undamped = (g.dot(d) + 0.5 * d.dot(h @ d)).item()

        assert values["undamped"] == pytest.approx(undamped, abs=1e-13)
        assert values["damped"] == pytest.approx(
            undamped + 0.4 * d.dot(d).item(), abs=1e-13
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("empty", [False, True])
def test_exact_noop_model_is_anchored_to_production_without_slack(dtype, empty):
    """A zero correction is an exact tie even when the subspace has rank zero."""
    h, g, d0, subspace = quadratic_bundle(dtype)
    d0 = 0.5 * d0

    if empty:
        subspace = cd._empty_subspace(d0)
    c = d0.new_zeros(subspace.transform.shape[1])
    reduced = cd.reduce_original(g, d0, h @ d0, subspace, damping=1.0)

    options: dict[str, Any] = dict(tr_ratio=2.0, gain_floor=1e-4)
    row = cd.measure_candidates(
        d0, subspace, {"original": c}, reduced, {}, lambda _: 1.0, **options
    )["original"]

    decision = quadratic_decision(h, g, d0, subspace.lift(c))
    assert decision.accepted
    assert row["model"]["damped"] == decision.m0 == decision.m1
    assert row["model"]["damped"] - reduced["m0"] == 0.0

    gates = row["original_gates"]
    assert all(gates[key] for key in ("ratio", "model", "loss", "accepted"))
    assert gates["rejected_by"] is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonzero_near_tie_gates_use_full_original_model_not_reduced_sign(dtype):
    """Near a tie, the full model decides acceptance in the working precision."""
    h, g, d0, subspace = quadratic_bundle(dtype)
    d0 = 0.5 * d0

    candidates = {
        str(alpha): torch.tensor([alpha, -alpha], dtype=dtype)
        for alpha in (-1e-5, -1e-8, 0.0, 1e-8, 1e-5)
    }

    exact = {
        name: model_value(g, d0 + c, h @ (d0 + c), damping=1.0)
        for name, c in candidates.items()
    }
    reduced = cd.reduce_original(g, d0, h @ d0, subspace, damping=1.0)

    options: dict[str, Any] = dict(tr_ratio=2.0, gain_floor=1e-4)
    options.update(original_models=exact, original_model_baseline=reduced["m0"])
    rows = cd.measure_candidates(
        d0, subspace, candidates, reduced, {}, lambda _: 1.0, **options
    )

    for name, c in candidates.items():
        row = rows[name]
        decision = quadratic_decision(h, g, d0, c)

        assert row["model"]["damped"] == decision.m1
        assert row["original_gates"]["accepted"] == decision.accepted

        model = row["model"]
        difference = model["damped"] - (model["undamped"] + model["damping"])
        assert model["full_minus_reduced"] == pytest.approx(difference, abs=0.0)
        assert row["preference"] == "tie"

    if dtype == torch.float32:
        # At float32 precision a reduced prediction can have the opposite sign.
        changed = [
            name for name, c in candidates.items() if not torch.equal(d0 + c, d0)
        ]

        assert any(exact[name] > reduced["m0"] for name in changed)
        assert any(exact[name] < reduced["m0"] for name in changed)


def replay_model_case(monkeypatch, *, dtype=torch.float64, drift=1e-5):
    """Perturb the replay gradient and Hessian while keeping the saved reference fixed."""
    h, g, d0, subspace = quadratic_bundle(dtype)
    d0 = 0.5 * d0
    eye = torch.eye(2, dtype=dtype)

    candidates = {
        "original": torch.tensor([0.03, -0.01], dtype=dtype),
        "noop": torch.zeros(2, dtype=dtype),
    }

    candidates["near_down"] = torch.tensor([-1e-7, 0.0], dtype=dtype)
    candidates["near_up"] = -candidates["near_down"]

    reduced = cd.reduce_original(g, d0, h @ d0, subspace, damping=1.0)
    decision = quadratic_decision(h, g, d0, candidates["original"])
    geometry = dict(d0=d0, subspace=subspace, reduced=reduced, seeds={"coupling": 1})
    geometry["reference"] = dict(loss=1.0, gradient=g, hvps={"d0": h @ d0})
    geometry["production_decision"] = dict(m0=decision.m0, m1=decision.m1)

    replay_g, replay_h = g + 0.1 * drift, h + drift * eye
    cur = cd.ParamCurvature(1.0, replay_g, lambda d: replay_h @ d, lambda: {})
    monkeypatch.setattr(cd, "replay_curvature", lambda *args, **kwargs: (cur, {}))
    return nn.Linear(2, 2), geometry, candidates, cur


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_H0_replay_drift_uses_same_pass_baseline_and_strict_near_ties(
    monkeypatch, dtype
):
    """Apply the original model inequality exactly, using the baseline from the same replay pass."""
    model, geometry, candidates, cur = replay_model_case(monkeypatch, dtype=dtype)

    models, baseline, checks = cd._original_candidate_models(
        model, {}, geometry, candidates, cd.Tolerances()
    )

    initial = geometry["reduced"]["m0"]
    assert baseline != initial
    assert checks["passed"]

    assert checks["m0"]["initial"] == initial
    assert checks["m0"]["replayed"] == baseline
    assert checks["m0"]["difference"] == baseline - initial
    assert checks["m1"]["difference"] != 0.0

    assert checks["gradient"]["rtol"] == cd.Tolerances().grad_rtol
    assert checks["hvp_d0"]["rtol"] == cd.Tolerances().hvp_rtol
    assert geometry["reduced"]["m0"] == initial  # The initial pass keeps its original baseline.

    d0, space, reduced = geometry["d0"], geometry["subspace"], geometry["reduced"]
    options: dict[str, Any] = dict(tr_ratio=2.0, gain_floor=1e-4)
    options.update(original_models=models, original_model_baseline=baseline)

    rows = cd.measure_candidates(
        d0, space, candidates, reduced, {}, lambda _: 1.0, **options
    )

    assert rows["noop"]["model_evaluation"]["model_delta"] == 0.0
    assert rows["noop"]["original_gates"]["model"]

    for name, c in candidates.items():
        direction = geometry["d0"] + c
        expected = model_value(
            cur.flat_grad, direction, cur.hvp(direction), damping=1.0
        )

        assert models[name] == expected
        assert rows[name]["original_gates"]["model"] == (expected <= baseline)
        assert rows[name]["model_evaluation"]["baseline"] == baseline
        assert rows[name]["model_evaluation"]["model_delta"] == expected - baseline

    assert 0.0 < models["near_down"] - baseline < cd.Tolerances().atol
    assert not rows["near_down"]["original_gates"]["model"]
    assert rows["near_up"]["original_gates"]["model"]


@pytest.mark.parametrize("quantity", ["operator", "m0", "m1"])
def test_large_H0_replay_drift_is_rejected_with_numerical_evidence(
    monkeypatch, quantity
):
    """Reject a changed operator or inconsistent stored quadratic value."""

    model, geometry, candidates, _ = replay_model_case(
        monkeypatch, drift=0.1 if quantity == "operator" else 1e-5
    )

    if quantity == "m0":
        geometry["reduced"]["m0"] += 1.0
    elif quantity == "m1":
        geometry["production_decision"]["m1"] += 1.0

    with pytest.raises(cd.InvalidProbe):
        cd._original_candidate_models(model, {}, geometry, candidates, cd.Tolerances())


def test_full_models_require_an_explicit_matching_baseline():
    """Require an explicit replay baseline whenever replayed candidate scores are supplied."""
    h, g, d0, subspace = quadratic_bundle()
    reduced = cd.reduce_original(g, d0, h @ d0, subspace, damping=1.0)
    candidates = {"original": torch.zeros_like(d0)}

    options: dict[str, Any] = dict(
        tr_ratio=2.0, gain_floor=1e-4, original_models={"original": reduced["m0"]}
    )

    with pytest.raises(ValueError):
        cd.measure_candidates(
            d0, subspace, candidates, reduced, {}, lambda _: 1.0, **options
        )


def test_refresh_solves_keep_lambda_d0_and_fixed_subspace():
    """All four solves must use the same basis and retain the damping residual."""
    h, g, d0, u = quadratic_bundle()
    damping = 0.8
    reduced = cd.reduce_original(g, d0, h @ d0, u, damping=damping)

    endpoint_g = torch.tensor([-0.2, 0.6], dtype=g.dtype)
    endpoint_h = torch.tensor([[0.3, -0.2], [-0.2, 0.9]], dtype=g.dtype)
    coordinates, systems = cd.refresh_coordinates(
        reduced, u.project(endpoint_g), endpoint_h
    )

    old = g + h @ d0 + damping * d0
    new = endpoint_g + damping * d0

    original = [("original", h, old), ("gradient_refresh", h, new)]
    refreshed = [
        ("curvature_refresh", endpoint_h, old),
        ("both_refresh", endpoint_h, new),
    ]

    for name, matrix, residual in original + refreshed:
        vals, vecs = torch.linalg.eigh(matrix)
        expected = -vecs @ ((vecs.T @ residual) / (vals.abs() + damping))
        assert torch.allclose(coordinates[name], expected, atol=1e-13, rtol=1e-12)
        assert torch.allclose(systems[name]["residual"], residual)

    assert not torch.allclose(
        coordinates["gradient_refresh"],
        -torch.linalg.solve(h.abs() + damping * torch.eye(2), endpoint_g),
    )


def test_all_candidate_gates_and_actual_loss_are_measured_after_norm_rejection():
    """Record the model check and finite loss even when the norm gate rejects the candidate."""
    h, g, d0, u = quadratic_bundle()
    reduced = cd.reduce_original(g, d0, h @ d0, u, damping=0.8)
    c = torch.tensor([2.0, -3.0], dtype=g.dtype)
    calls = []

    def loss_at(d):
        """Record each direction and favour longer steps."""
        calls.append(d.clone())
        return -d.norm().item()

    rows = cd.measure_candidates(
        d0, u, {"large": c}, reduced, {}, loss_at, tr_ratio=1.0, gain_floor=1e-4
    )
    row = rows["large"]
    assert len(calls) == 2

    assert row["original_gates"]["ratio"] is False
    assert isinstance(row["original_gates"]["model"], bool)
    assert row["original_gates"]["loss"] is True
    assert row["original_gates"]["accepted"] is False

    assert row["loss"] == pytest.approx(-float((d0 + c).norm()))
    assert row["correction_norm"] == pytest.approx(float(c.norm()))


def test_scale_and_norm_matched_controls_never_enlarge_corrections():
    """Match pairs in parameter space and verify every scale control."""
    h, g, d0, u = quadratic_bundle()
    base = torch.tensor([1.0, 0.0], dtype=g.dtype)
    refreshed = torch.tensor([0.0, 0.1], dtype=g.dtype)
    coordinates = {"original": base, "gradient_refresh": refreshed}

    candidates, pairs = cd.add_controls(coordinates, u)
    for i, alpha in enumerate(cd.SCALE_GRID):
        control = candidates[f"scale_{i}"]
        torch.testing.assert_close(control, alpha * base)
        assert u.lift(control).norm() <= u.lift(base).norm()

    pair = pairs["gradient_refresh"]
    left, right = (
        u.lift(candidates[pair[key]]).norm().item() for key in ("original", "refreshed")
    )

    expected = min(float(u.lift(v).norm()) for v in coordinates.values())
    assert left == pytest.approx(expected)
    assert right == pytest.approx(expected)
    assert torch.equal(candidates["original"], base)


def test_comparison_decomposition_on_smooth_cubic():
    """Check the transport and remainder identities for a known cubic loss."""
    h, g, d0, u = quadratic_bundle()
    c = torch.tensor([0.2, -0.1], dtype=g.dtype)
    delta = u.lift(c)
    beta = 0.7

    def f(d):
        """Perturb the quadratic in one coordinate only."""
        return g.dot(d) + 0.5 * d.dot(h @ d) + beta * d[0] ** 3

    endpoint_g = g + h @ d0 + torch.tensor([3 * beta * d0[0] ** 2, 0.0], dtype=g.dtype)
    reduced = cd.reduce_original(g, d0, h @ d0, u, damping=0.8)
    losses = dict(loss_d0=f(d0).item(), loss_d1=f(d0 + delta).item())
    slope = endpoint_g.dot(delta).item()

    record = cd.comparison_decomposition(
        reduced, c, d0, delta, endpoint_slope=slope, gain_floor=1e-4, **losses
    )

    actual = (f(d0 + delta) - f(d0)).item()
    assert record["actual_gain"] == pytest.approx(-actual)
    assert record["undamped_gain"] + record["damping_gain"] == pytest.approx(
        record["damped_gain"]
    )

    assert record["transport_error"] + record["finite_step_remainder"] == pytest.approx(
        record["actual_minus_undamped_model"]
    )
    assert record["endpoint_slope"] == pytest.approx(endpoint_g.dot(delta).item())


def test_displacement_curvature_differentiates_flat_offset_not_live_parameters():
    """Compare the displacement Hessian product with central differences."""
    torch.manual_seed(23)
    model = TinyModel().train()
    x, y = sample()
    params = group_major_params(model)

    forward = trial_forward(model, params, 1.0)
    d = torch.zeros(sum(p.numel() for p in params), dtype=x.dtype)
    loss, grad, hvp = cd.displacement_curvature(forward, nn.CrossEntropyLoss(), x, y, d)
    assert loss > 0 and grad.norm() > 0

    v = torch.linspace(-0.1, 0.1, d.numel(), dtype=d.dtype)
    eps = 1e-5
    _, plus, _ = cd.displacement_curvature(
        forward, nn.CrossEntropyLoss(), x, y, d + eps * v
    )

    _, minus, _ = cd.displacement_curvature(
        forward, nn.CrossEntropyLoss(), x, y, d - eps * v
    )
    assert torch.allclose(hvp(v), (plus - minus) / (2 * eps), atol=1e-8, rtol=1e-6)

    assert all(p.grad is None for p in params)
    assert model.bn.num_batches_tracked is not None
    assert model.bn.num_batches_tracked.item() == 0


def test_artifact_errors_budget_and_no_overwrite(tmp_path):
    """Distinguish budget exhaustion from stage failure and preserve existing artefacts."""
    folder = tmp_path / "failed"

    with pytest.raises(RuntimeError):
        with cd.ArtifactDirectory(folder, kind="probe") as run:
            with run.stage("first"):
                raise RuntimeError("injected")

    status = json.loads((folder / "status.json").read_text())
    assert status["status"] == "technical_failure"
    assert status["error"]["type"] == "RuntimeError"
    assert status["stage"] == "first"

    with pytest.raises(FileExistsError):
        with cd.ArtifactDirectory(folder, kind="probe"):
            pass

    budget = tmp_path / "budget"
    with pytest.raises(cd.BudgetExceeded):
        with cd.ArtifactDirectory(budget, kind="probe", max_minutes=1e-20) as run:
            with run.stage("never_started"):
                pytest.fail("budget boundary ignored")

    assert (
        json.loads((budget / "status.json").read_text())["status"] == "budget_exhausted"
    )


def test_summary_includes_failed_missing_and_unprobed_states(tmp_path):
    """Count technical failures separately from captures awaiting a probe."""
    root = tmp_path / "input"
    cd.write_capture(
        root / "captures" / "seed_42" / "step_000000", captured(), provenance={}
    )

    with pytest.raises(ValueError):
        with cd.ArtifactDirectory(root / "probes" / "bad", kind="probe"):
            raise ValueError("invalid jet")

    result = cd.summarize(root)
    assert result["counts"]["captured"] == 1
    assert result["counts"]["complete_probes"] == 0
    assert result["counts"]["technical_failure"] == 1

    assert result["captures"][0]["probe_status"] == "not_run"
    assert result["scientific_conclusion"] == "undetermined"


@pytest.mark.parametrize("branches", [False, True])
def test_probe_full_bundle_safe_serialization_fixed_candidates_and_jets(
    tmp_path, monkeypatch, branches
):
    """Check replay, intervention derivatives and the saved decision evidence."""

    folder = tmp_path / "capture"
    cd.write_capture(folder, captured(branches=branches), provenance={})
    output = tmp_path / "probe"

    monkeypatch.setattr(
        OverlaySubspace, "basis", property(lambda _: pytest.fail("dense U forbidden"))
    )

    model = TinyBranchModel if branches else TinyModel
    options: dict[str, Any] = dict(
        device=torch.device("cpu"), max_minutes=2, model_factory=lambda _: model()
    )

    tolerances = cd.Tolerances(grad_rtol=1e-10, hvp_rtol=1e-8, atol=1e-11)
    result = cd.probe_capture(folder, output, tolerances=tolerances, **options)

    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    assert result["replay"]["gradient"]["passed"]
    assert result["sham_finite_losses"]["passed"]
    assert set(result["interventions"]) == {"sham", "relu", "pool", "both"}
    assert all(value["jet"]["passed"] for value in result["interventions"].values())

    assert len(result["native"]["rays"]["d0"]) == len(cd.RAY_GRID)
    assert len(result["native"]["rays"]["d1"]) == len(cd.RAY_GRID)
    assert [point["alpha"] for point in result["native"]["scale_control"]] == list(
        cd.SCALE_GRID
    )

    decision = torch.load(output / "decision_bundle.pt", weights_only=True)
    assert "raw_d1" in decision and "subspace" in decision
    assert "original" in decision["coordinates"]
    assert decision["subspace"]["dim"] == decision["d0"].numel()

    systems = {"original", "gradient_refresh", "curvature_refresh", "both_refresh"}
    assert set(decision["systems"]) == systems

    assert result["capture_sha256"] == cd.file_sha256(folder / "state.pt")
    assert result["tests"]["architecture_intervention"] == "complete"
    with pytest.raises(FileExistsError):
        cd.probe_capture(folder, output, **options)


def test_probe_saves_initial_and_replayed_models_without_mixing_baselines(
    tmp_path, monkeypatch
):
    """Replaying a slightly different gradient must preserve the initial model."""

    payload = captured()
    payload["config"]["tau"] = 1e20  # An unchanged step exposes a gate using the stale baseline.
    folder, output = tmp_path / "capture", tmp_path / "probe"
    cd.write_capture(folder, payload, provenance={})

    original = cd.replay_curvature
    calls = 0

    def drifting_replay(*args, **kwargs):
        """Change only the second evaluation of the initial Hessian."""
        nonlocal calls
        cur, checks = original(*args, **kwargs)
        calls += 1

        if calls == 2:
            cur = replace(cur, flat_grad=(1.0 - 1e-5) * cur.flat_grad)
        return cur, checks

    monkeypatch.setattr(cd, "replay_curvature", drifting_replay)
    result = cd.probe_capture(
        folder, output, device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )

    replay = result["original_model_replay"]
    assert replay["passed"] and replay["m0"]["difference"] > 0.0
    assert replay["m0"]["initial"] == result["production_decision"]["m0"]
    assert replay["m1"]["initial"] == result["production_decision"]["m1"]

    row = result["native"]["candidates"]["original"]
    assert row["model"]["damped"] == replay["m0"]["replayed"]
    assert row["model"]["damped"] > result["production_decision"]["m0"]
    assert row["model_evaluation"]["model_delta"] == 0.0
    assert row["original_gates"]["accepted"]

    assert result["native"]["comparison"]["gate_damped_gain"] == 0.0
    assert result["production_acceptance_check"]["passed"]

    bundle = torch.load(output / "decision_bundle.pt", weights_only=True)
    assert bundle["original_model_baseline"] == replay["m0"]["replayed"]
    assert bundle["original_model_replay"] == replay
    assert bundle["reduced"]["m0"] == result["production_decision"]["m0"]

    assert (
        json.loads((output / "results.json").read_text())["original_model_replay"]
        == replay
    )


def test_probe_acceptance_flip_is_saved_and_rejected(tmp_path, monkeypatch):
    """A disagreement on a strict test must survive in the partial record."""
    folder, output = tmp_path / "capture", tmp_path / "probe"
    cd.write_capture(folder, captured(), provenance={})
    original = cd._measure

    def flipped_measurement(*args, **kwargs):
        """Flip only the acceptance flag from the independent measurement."""
        measured = original(*args, **kwargs)
        gates = measured["candidates"]["original"]["original_gates"]
        gates["accepted"] = not gates["accepted"]
        return measured

    monkeypatch.setattr(cd, "_measure", flipped_measurement)
    options: dict[str, Any] = dict(
        device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )

    with pytest.raises(cd.InvalidProbe):
        cd.probe_capture(folder, output, **options)

    partial = json.loads((output / "results.json").read_text())
    check = partial["production_acceptance_check"]
    assert check["passed"] is False
    assert check["initial_accepted"] == partial["production_decision"]["accepted"]
    assert check["replayed_accepted"] != check["initial_accepted"]

    assert "native" in partial and "original_model_replay" in partial
    assert (
        json.loads((output / "status.json").read_text())["status"]
        == "technical_failure"
    )


def test_probe_failure_status_and_partial_identity(tmp_path):
    """Record the capture identity before constructing the diagnostic model."""
    folder = tmp_path / "capture"
    cd.write_capture(folder, captured(), provenance={})
    output = tmp_path / "bad_probe"

    def bad_factory(_):
        """Fail after the capture has passed its integrity checks."""
        raise RuntimeError("factory failed")

    with pytest.raises(RuntimeError):
        cd.probe_capture(
            folder, output, device=torch.device("cpu"), model_factory=bad_factory
        )

    assert (
        json.loads((output / "status.json").read_text())["status"]
        == "technical_failure"
    )

    partial = json.loads((output / "results.json").read_text())
    assert partial["capture_sha256"] == cd.file_sha256(folder / "state.pt")
    assert partial["tests"]["architecture_intervention"] == "not_run"


def test_probe_rejects_changed_source_before_interpreting_results(tmp_path):
    """A changed source fingerprint prevents a full diagnostic replay."""
    folder = tmp_path / "capture"
    cd.write_capture(folder, captured(), provenance={"source": {"sha256": "wrong"}})

    def forbidden(_):
        """The source check must precede model construction."""
        pytest.fail("model built for a capture from different sources")

    output = tmp_path / "probe"
    with pytest.raises(cd.InvalidProbe):
        cd.probe_capture(
            folder, output, device=torch.device("cpu"), model_factory=forbidden
        )


def test_scalar_agreement_does_not_round_float64_losses_to_float32():
    """Preserve a loss difference smaller than one float32 unit at one."""
    check = cd.agreement(1.0 + 1e-9, 1.0, rtol=0.0, atol=1e-12)
    assert check["passed"] is False
    assert check["error_norm"] == pytest.approx(1e-9, abs=1e-15)


def test_summary_preserves_selected_but_uncaptured_states(tmp_path):
    """List every registered seed and step pair and mark missing captures as unrun."""
    root = tmp_path / "pilot"
    seeds, steps = [42, 43], [20, 60]
    selected = {(seed, step) for seed in seeds for step in steps}

    payload = captured()
    payload["step"] = steps[0]

    with cd.ArtifactDirectory(root / "captures", kind="capture") as run:
        registration = dict(seeds=seeds, steps=steps)
        cd.write_json(run.path / "provenance.json", registration)
        folder = run.path / f"seed_{payload['seed']}" / f"step_{payload['step']:06d}"
        cd.write_capture(folder, payload, provenance={})

    summary = cd.summarize(root)
    states = summary["expected_states"]
    missing = {
        (s["seed"], s["step"]) for s in states if s["capture_status"] == "not_run"
    }

    assert missing == selected - {(payload["seed"], payload["step"])}
    assert summary["counts"]["captured"] == 1


@pytest.mark.parametrize("seed", [0, 1, 5, 6])
@pytest.mark.parametrize("empty", [False, True])
def test_float32_probe_exact_H0_gates_and_sequential_graphs(
    tmp_path, monkeypatch, seed, empty
):
    """Check candidate decisions directly and track curvature graph lifetimes."""

    torch.manual_seed(seed)
    model = TinyModel().float().train()
    protocol = replace(config(), tau=1e20 if empty else -1.0)
    records: list[dict[str, Any]] = []

    provider = TinyProvider(model)
    hook = cd.build_capture_hook(
        model, protocol, seed=seed, steps=[0], sink=records.append, provider=provider
    )

    x, y = sample()
    hook(StepCtx(model, x.float(), y, 0, torch.device("cpu")))
    payload = records[0]
    folder, output = tmp_path / "capture", tmp_path / "probe"
    cd.write_capture(folder, payload, provenance={})

    closures: list[weakref.ReferenceType[Any]] = []
    original_curvature = cd.ParamBlockEstimator.curvature
    original_displacement = cd.displacement_curvature

    def check_graphs_released():
        """Verify release of the preceding Hessian closures before constructing another graph."""
        gc.collect()
        assert all(ref() is None for ref in closures), "curvature graphs overlap"

    def tracked_curvature(self, *args, **kwargs):
        """Track both closures that retain the parameter graph."""
        check_graphs_released()
        cur = original_curvature(self, *args, **kwargs)
        closures.extend([weakref.ref(cur.hvp), weakref.ref(cur.coupling)])
        return cur

    def tracked_displacement(*args, **kwargs):
        """Track the graph of a forward pass at displaced weights until its product is released."""
        check_graphs_released()
        result = original_displacement(*args, **kwargs)
        closures.append(weakref.ref(result[2]))
        return result

    monkeypatch.setattr(cd.ParamBlockEstimator, "curvature", tracked_curvature)
    monkeypatch.setattr(cd, "displacement_curvature", tracked_displacement)
    monkeypatch.setattr(
        OverlaySubspace, "basis", property(lambda _: pytest.fail("dense U forbidden"))
    )

    result = cd.probe_capture(
        folder, output, device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )

    check_graphs_released()
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    assert bool(result["selected_pairs"]) is not empty
    rows = result["native"]["candidates"]

    assert (
        rows["original"]["original_gates"]["accepted"]
        == result["production_decision"]["accepted"]
    )

    controls = result["native"]["scale_control"]
    zero = next(row["candidate"] for row in controls if row["alpha"] == 0)
    assert rows[zero]["original_gates"]["accepted"]
    assert rows[zero]["model"]["damped"] == result["production_decision"]["m0"]

    bundle = torch.load(output / "decision_bundle.pt", weights_only=True)
    saved = bundle["subspace"]
    subspace = to_space(saved)

    d0 = bundle["d0"]
    assert torch.equal(
        d0 + subspace.lift(bundle["candidates"]["original"]), bundle["raw_d1"]
    )

    diagnostic = TinyModel().float()
    cd.restore_model(diagnostic, payload)
    cur, _ = cd.replay_curvature(
        diagnostic, payload, n_probes=1, generator=torch.Generator().manual_seed(9)
    )

    m0 = model_value(cur.flat_grad, d0, cur.hvp(d0), damping=protocol.damping)
    if not empty:
        assert (bundle["endpoint"]["h"] - bundle["reduced"]["h"]).norm() > 1e-8

    for name, c in bundle["candidates"].items():
        direction = d0 + subspace.lift(c)
        expected = model_value(
            cur.flat_grad, direction, cur.hvp(direction), damping=protocol.damping
        )

        assert rows[name]["model"]["damped"] == expected
        assert rows[name]["original_gates"]["model"] == (expected <= m0)
        assert rows[name]["original_gates"]["ratio"] == (
            float(direction.norm()) <= protocol.tr_ratio * float(d0.norm())
        )

        for mode in result["interventions"].values():
            assert (
                mode["measurements"]["candidates"][name]["model"] == rows[name]["model"]
            )


def test_probe_no_pairs_is_a_near_zero_control_not_a_substantive_success(tmp_path):
    """Classify an empty selection as a tie and mark every refresh comparison as non-substantive."""
    payload = captured()
    payload["config"]["tau"] = 1e20
    folder = tmp_path / "capture"
    cd.write_capture(folder, payload, provenance={})

    output = tmp_path / "probe"
    result = cd.probe_capture(
        folder, output, device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )

    assert result["selected_pairs"] == []
    for name in ("original", "gradient_refresh", "curvature_refresh", "both_refresh"):
        row = result["native"]["candidates"][name]
        assert row["near_zero_correction"]
        assert row["preference"] == "tie"

    assert not any(
        value["substantive"]
        for value in result["native"]["primary_refresh_comparison"].values()
    )


def test_raw_proposal_survives_production_fallback_and_all_gates_are_saved(tmp_path):
    """A safeguard fallback must retain the rejected direction and its loss."""
    payload = captured()
    payload["config"]["tr_ratio"] = 1e-4
    folder = tmp_path / "capture"
    cd.write_capture(folder, payload, provenance={})

    output = tmp_path / "probe"
    result = cd.probe_capture(
        folder, output, device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )

    assert result["production_decision"]["applied_candidate"] == "d0"
    assert result["production_decision"]["rejected_by"] == "ratio"
    row = result["native"]["candidates"]["original"]
    assert isinstance(row["loss"], float)
    assert isinstance(row["original_gates"]["loss"], bool)

    decision = torch.load(output / "decision_bundle.pt", weights_only=True)
    assert not torch.equal(decision["raw_d1"], decision["d0"])


def test_registered_thresholds_are_not_recalibrated_after_effects(tmp_path):
    """Reject repeatability error above the registered gain floor and keep the floor fixed."""
    _, g, d0, _ = quadratic_bundle()
    geometry = {"d0": d0, "raw_d1": d0 + g}
    tolerances = cd.Tolerances()
    values = iter([0.0, 2 * tolerances.gain_floor, 0.0] * 3)

    path = tmp_path / "thresholds.json"
    cd.write_json(
        path, dict(tolerances=asdict(tolerances), gain_floor=tolerances.gain_floor)
    )

    with pytest.raises(cd.InvalidProbe):
        cd._calibrate(lambda _: next(values), geometry, tolerances, "test", path)


def test_real_kfac_provider_capture_replays_without_recreating_optimizer():
    """Replay the saved gradient independently of the original K-FAC provider."""
    torch.manual_seed(13)
    model = TinyModel().train()
    records: list[dict[str, Any]] = []

    hook = cd.build_capture_hook(
        model, config(), seed=42, steps=[0], sink=records.append
    )
    x, y = sample()
    hook(StepCtx(model, x, y, 0, torch.device("cpu")))

    diagnostic = TinyModel()
    cd.restore_model(diagnostic, records[0])
    cur, checks = cd.replay_curvature(
        diagnostic, records[0], n_probes=1, generator=torch.Generator().manual_seed(31)
    )

    assert checks["gradient"]["passed"]
    assert cur.loss == pytest.approx(records[0]["loss0"])
    assert torch.isfinite(records[0]["d0"]).all()


def test_cli_has_required_capture_probe_and_summary_controls(tmp_path, monkeypatch):
    """Pass user-selected controls to the pilot and write an exclusive summary."""
    seen: dict[str, Any] = {}

    def capture(output, **options):
        """Record the requested capture arguments in a stub."""
        seen.update(output=output, **options)

    def probe(folder, output, **options):
        """Observe the probe budget and its input state."""
        seen.update(folder=folder, output=output, **options)

    monkeypatch.setattr(cd, "capture_pilot", capture)
    monkeypatch.setattr(cd, "probe_capture", probe)
    root = str(tmp_path / "pilot")
    output = str(tmp_path / "data")
    inputs = ["--cars-root", root, "--torch-home", root]

    args = ["capture", "--output", output, "--seeds", "5", "11", "--steps", "1", "3"]
    args.extend(["--device", "cpu", "--num-workers", "0"])
    assert pilot.main([*args, *inputs]) == 0
    assert seen["steps"] == [1, 3] and seen["seeds"] == [5, 11]
    assert seen["num_workers"] == 0 and seen["device"] == torch.device("cpu")

    args = ["probe", "--capture", root, "--output", output, "--device", "cpu"]
    assert pilot.main([*args, "--max-minutes", "2.5"]) == 0
    assert seen["max_minutes"] == 2.5 and seen["folder"] == Path(root)

    summary = tmp_path / "summary.json"
    args = ["summarize", "--input-root", root, "--output", str(summary)]
    assert pilot.main(args) == 0
    before = summary.read_bytes()
    assert json.loads(before)["captures"] == []

    assert pilot.main(args) != 0
    assert summary.read_bytes() == before


def test_missing_cached_inputs_preserve_registration_and_failure_in_summary(tmp_path):
    """A failed input check must leave every requested state in the summary."""
    root = tmp_path / "pilot"

    options: dict[str, Any] = dict(seeds=[3], steps=[1, 4], device=torch.device("cpu"))
    options.update(num_workers=0, cars_root=tmp_path / "missing_data")
    options["torch_home"] = tmp_path / "missing_weights"

    with pytest.raises(FileNotFoundError):
        cd.capture_pilot(root / "captures", **options)
    summary = cd.summarize(root)
    assert summary["counts"]["technical_failure"] == 1
    assert len(summary["expected_states"]) == len(options["steps"])

    assert all(
        state["capture_status"] == "not_run" for state in summary["expected_states"]
    )
    assert summary["capture_runs"][0]["status"] == "technical_failure"


def test_primary_success_requires_absolute_gain_above_frozen_floor_too():
    """Require both absolute gain and gain over the best scale control to exceed the frozen floor."""
    floor = 1e-4
    rows: dict[str, Any] = {
        f"scale_{i}": {"actual_gain": -0.1 * floor} for i, _ in enumerate(cd.SCALE_GRID)
    }

    for name in ("gradient_refresh", "curvature_refresh", "both_refresh"):
        rows[name] = dict(actual_gain=0.95 * floor, near_zero_correction=False)
    measured = cd._controls(rows, {}, floor)
    primary = measured["primary_refresh_comparison"]["gradient_refresh"]
    assert primary["gain_over_best_scale_control"] > floor

    assert rows["gradient_refresh"]["actual_gain"] < floor
    assert not primary["substantive"]


def test_factored_subspace_offload_preserves_coordinates_without_dense_basis(
    monkeypatch,
):
    """Move only the factors and preserve projection and lifting."""
    _, _, _, subspace = quadratic_bundle()

    monkeypatch.setattr(
        OverlaySubspace, "basis", property(lambda _: pytest.fail("dense U forbidden"))
    )

    offloaded = cd._subspace_to(subspace, torch.device("cpu"))
    vector = torch.tensor([0.4, -0.7], dtype=torch.float64)
    assert torch.equal(offloaded.project(vector), subspace.project(vector))
    assert torch.equal(offloaded.lift(vector), subspace.lift(vector))

    assert offloaded.transform.device.type == "cpu"
    assert all(values.device.type == "cpu" for _, values in offloaded.columns)


def test_probe_reads_rng_only_for_requested_working_device(tmp_path, monkeypatch):
    """Restrict CPU-probe RNG reads to CPU streams even when CUDA is already initialised."""
    folder = tmp_path / "capture"
    cd.write_capture(folder, captured(), provenance={})

    def forbidden(*args, **kwargs):
        """Reject access to any CUDA generator, even if a GPU is already active."""
        pytest.fail("CPU probe read a CUDA generator")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", forbidden)

    output = tmp_path / "probe"
    result = cd.probe_capture(
        folder, output, device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )
    assert result["replay"]["gradient"]["passed"]


def test_reference_only_replay_labels_changed_source_and_preserves_probe_guard(
    tmp_path, monkeypatch
):
    """Only a loss and gradient check may use a different source fingerprint."""
    capture = tmp_path / "capture"
    cd.write_capture(capture, captured(), provenance={"source": {"sha256": "old"}})

    monkeypatch.setattr(cd, "source_hashes", lambda: {"sha256": "current"})
    before = cd.execution_state()

    options: dict[str, Any] = dict(
        device=torch.device("cpu"), model_factory=lambda _: TinyModel()
    )
    result = cd.reference_capture(capture, tmp_path / "reference", **options)

    assert result["source_fingerprint_match"] is False
    assert result["historical_probe_replay"] is False
    assert result["d0_recomputed"] is False
    assert all(check["passed"] for check in result["checks"].values())
    assert torch.equal(before["torch_cpu"], cd.execution_state()["torch_cpu"])

    assert (
        json.loads((tmp_path / "reference/status.json").read_text())["status"]
        == "complete"
    )

    with pytest.raises(cd.InvalidProbe):
        cd.probe_capture(capture, tmp_path / "full-probe", device=torch.device("cpu"))

    with pytest.raises(FileExistsError):
        cd.reference_capture(capture, tmp_path / "reference", **options)


def test_reference_only_replay_rejects_changed_reference(tmp_path):
    """A changed stored gradient invalidates even the reference-only check."""
    payload = captured()
    payload["g0"] += 1.0
    capture = tmp_path / "capture"
    cd.write_capture(capture, payload, provenance={})

    with pytest.raises(cd.InvalidProbe):
        options: dict[str, Any] = dict(
            device=torch.device("cpu"), model_factory=lambda _: TinyModel()
        )
        cd.reference_capture(capture, tmp_path / "reference", **options)

    assert (
        json.loads((tmp_path / "reference/status.json").read_text())["status"]
        == "technical_failure"
    )
