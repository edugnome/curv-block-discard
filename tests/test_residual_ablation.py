"""Check residual identities on small matrices and saved steps on a CPU model."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path

# isort: split

from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from off_block_hessian.corrections import residual
from off_block_hessian.corrections.overlay import CoupleFacOverlay, OverlaySubspace

# isort: split

from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import residual_ablation as ra
from off_block_hessian.experiments.config import Exp7Config
from off_block_hessian.experiments.pilot import main
from off_block_hessian.experiments.training import StepCtx


def six_group_oracle(block_diagonal: bool = False):
    """Use scalar blocks and optionally couple two disjoint pairs."""
    h = torch.diag(torch.tensor([2.0, -0.5, 1.0, 0.7, 3.0, 1.5]))

    if not block_diagonal:
        h[0, 4] = h[4, 0] = 0.6
        h[1, 5] = h[5, 1] = -0.4
    ranges = {name: slice(i, i + 1) for i, name in enumerate(ra.GROUPS)}
    return h, ranges


def factored_identity(h: torch.Tensor) -> OverlaySubspace:
    """Represent the full eigensystem in the coordinate basis."""
    dim = h.shape[0]
    eye = torch.eye(dim)
    values, vectors = torch.linalg.eigh(h)
    return OverlaySubspace((), ((slice(0, dim), eye),), eye, dim, values, vectors)


def test_unequal_blocks_match_dense_residual_and_projected_solve():
    """The off-block action excludes every entry of each diagonal block."""
    rng = torch.Generator().manual_seed(7)
    ranges = {"a": slice(0, 2), "b": slice(2, 5), "c": slice(5, 6)}
    matrix = torch.randn(6, 6, dtype=torch.float64, generator=rng)
    h = matrix + matrix.T

    diagonal = torch.block_diag(*(h[s, s] for s in ranges.values()))
    d0, g = torch.randn(2, len(h), dtype=h.dtype, generator=rng)
    damping = 0.3
    split = residual.split_residual(g, d0, h @ d0, h.mv, ranges, damping)

    torch.testing.assert_close(split["off"], (h - diagonal) @ d0)
    torch.testing.assert_close(split["rest"], g + diagonal @ d0 + damping * d0)
    torch.testing.assert_close(split["full"], split["off"] + split["rest"])

    overlay = CoupleFacOverlay(rank=1, damping=damping)
    pairs = [("a", "b"), ("b", "c")]
    space = overlay.build(d0, h.mv, ranges, pairs, generator=rng)
    assert space is not None

    u = space.basis
    eigenvalues, vectors = torch.linalg.eigh(u.T @ h @ u)
    absolute = (vectors * eigenvalues.abs()) @ vectors.T
    shifted = absolute + damping * torch.eye(len(absolute), dtype=h.dtype)

    solved = residual.corrections(split, space, overlay, d0, h @ d0, g)
    for arm in residual.ARMS:
        expected = -u @ torch.linalg.solve(shifted, u.T @ split[arm])
        torch.testing.assert_close(solved[arm]["delta"], expected)

    with pytest.raises(cd.InvalidProbe):
        ra.split_residual(g, d0, h @ d0, h.mv, ranges, damping)


def test_split_rejects_incomplete_partition_and_inconsistent_product():
    """A gap in the partition or a mismatched full product invalidates the split."""
    d0 = torch.ones(3)
    ranges = {"a": slice(0, 1), "b": slice(2, 3)}
    with pytest.raises(ValueError):
        residual.split_residual(d0, d0, d0, torch.clone, ranges, 1.0)

    ranges["a"] = slice(0, 2)
    with pytest.raises(ValueError):
        residual.split_residual(d0, d0, -d0, torch.clone, ranges, 1.0)


def test_six_masked_sources_split_and_native_float32_full():
    """The native step agrees with an independent absolute-Hessian solve."""
    h, ranges = six_group_oracle()
    d0 = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5, 0.6])
    g = -h @ d0 - d0
    split = ra.split_residual(g, d0, h @ d0, h.mv, ranges, 1.0)

    assert [row["group"] for row in split["source_checks"]] == list(ranges)
    assert torch.allclose(split["off"], (h - torch.diag(h.diagonal())) @ d0)
    assert torch.allclose(split["full"], split["off"] + split["rest"], atol=1e-6)
    assert torch.equal(split["full"], g + h @ d0 + d0)
    assert split["checks"]["passed"]

    u = factored_identity(h)
    overlay = CoupleFacOverlay(damping=1.0)
    corrections = ra.corrections(split, u, overlay, d0, h @ d0, g)

    assert torch.equal(
        corrections["full"]["direction"], overlay.correct(g, d0, h @ d0, u)
    )
    assert corrections["additivity"]["passed"]

    values, vectors = torch.linalg.eigh(h)
    matrix_absolute = (vectors * values.abs()) @ vectors.T

    assert torch.allclose(
        corrections["off"]["delta"],
        -torch.linalg.solve(matrix_absolute + torch.eye(6), split["off"]),
        atol=1e-6,
    )

    assert torch.allclose(
        corrections["full"]["delta"],
        corrections["off"]["delta"] + corrections["rest"]["delta"],
        atol=1e-6,
    )


def test_native_direction_survives_rounded_correction_recovery():
    """Subtraction after rounding may lose a valid float32 correction."""
    _, ranges = six_group_oracle()
    h = 2 * torch.eye(len(ranges))
    d0 = torch.full((len(ranges),), 256.0)
    hd0 = h @ d0

    # One representable increment leaves a small residual at a large base step.
    g = torch.nextafter(-hd0 - d0, torch.zeros_like(d0))
    split = ra.split_residual(g, d0, hd0, h.mv, ranges, 1.0)
    overlay = CoupleFacOverlay(damping=1.0)
    subspace = factored_identity(h)
    delta = -split["full"] / (h.diagonal() + float(overlay.damping))

    native_direction = overlay.correct(g, d0, hd0, subspace)

    assert torch.equal(native_direction, d0 + delta)
    recovery_error = ((native_direction - d0) - delta).double().norm()
    scale = (native_direction - d0).double().norm() + delta.double().norm()
    assert recovery_error > ra.TOLERANCES.atol + ra.TOLERANCES.grad_rtol * scale

    solved = ra.corrections(split, subspace, overlay, d0, hd0, g)
    assert torch.equal(solved["full"]["direction"], native_direction)
    assert solved["additivity"]["passed"]
    native_check = solved["additivity"]["native_full_check"]

    assert native_check["passed"] and native_check["bitwise_equal"]
    assert native_check["absolute_error"] == 0
    assert not solved["additivity"]["recovered_correction_check"]["passed"]
    assert solved["additivity"]["recovered_correction_check"]["diagnostic_only"]


def test_zero_off_and_zero_rest_baselines():
    """A block-diagonal Hessian gives a zero off-block action and undefined coverage."""
    h, ranges = six_group_oracle(block_diagonal=True)
    d0 = torch.arange(1, 7, dtype=torch.float32) / 10
    g = -(h @ d0 + d0)
    split = ra.split_residual(g, d0, h @ d0, h.mv, ranges, 1.0)

    assert torch.equal(split["off"], torch.zeros_like(d0))

    assert torch.allclose(split["rest"], torch.zeros_like(d0), atol=1e-6)
    assert (
        ra.action_coverage(None, split["off"], resolution=1e-6)["status"]
        == "zero_denominator"
    )


def test_action_coverage_empty_unresolved_and_factored():
    """Distinguish a missing basis from an unresolved action."""
    h, _ = six_group_oracle()
    v = torch.ones(6)

    assert ra.action_coverage(None, v, resolution=1e-6)["eta_action"] == 0.0
    assert ra.action_coverage(factored_identity(h), v, resolution=1e-6)[
        "eta_action"
    ] == pytest.approx(1.0, abs=1e-5)
    unresolved = ra.action_coverage(None, v * 1e-8, resolution=1e-6)

    assert unresolved["eta_action"] is None
    assert unresolved["status"] == "unresolved_denominator"


def test_nonorthogonal_action_coverage_retains_raw_double_dot_energy():
    """Retain raw coordinate energy when a non-orthogonal basis leaves coverage undefined."""
    off = torch.ones(6, dtype=torch.float32)

    eye = torch.eye(len(off))
    subspace = replace(factored_identity(eye), transform=2 * eye)
    coordinates = subspace.project(off).double()
    numerator = float(coordinates.dot(coordinates))
    denominator = float(off.double().dot(off.double()))

    coverage = ra.action_coverage(subspace, off, resolution=1e-6)

    assert coverage["numerator"] == numerator
    assert coverage["denominator"] == denominator
    assert coverage["eta_action"] is None
    assert coverage["status"] == "nonorthogonal_basis"
    assert coverage["orthonormality_error"] > ra.TOLERANCES.grad_rtol


def test_model_harm_allowed_for_component_and_raw_gates_preserved():
    """Retain the raw trial loss when the safeguard rejects a correction."""
    h, ranges = six_group_oracle()
    d0 = torch.ones(6) / 10
    g = -h @ d0 - d0

    split = ra.split_residual(g, d0, h @ d0, h.mv, ranges, 1.0)
    subspace = factored_identity(h)
    correction = ra.corrections(
        split, subspace, CoupleFacOverlay(damping=1), d0, h @ d0, g
    )

    def loss(d):
        """Evaluate the undamped loss quadratic."""
        return float(5.0 + g @ d + 0.5 * d @ h @ d)

    measured = ra.measure_candidates(
        d0, g, h @ d0, h.mv, correction, loss, floor=1e-4, norm_ratio=0.5
    )
    rows = measured["arms"]
    counts = measured["applied_counts"]["off"]

    assert counts["unresolved"] == counts["valid"] == len(rows["off"])

    grid = {
        arm: {row["alpha"]: row for row in entries.values() if row["alpha"] is not None}
        for arm, entries in rows.items()
    }

    full = grid["full"][1.0]
    assert full["status"] == "finite" and full["raw_delta_loss"] is not None
    assert full["gates"]["ratio"] is False
    assert full["applied_gain"] == 0 and full["applied_direction"] == "d0"

    assert full["applied_strict_sign"] == "exact_tie"
    assert full["applied_interpretation"] == "unresolved_preference"
    assert grid["full"][0.0]["raw_delta_loss"] == 0
    assert grid["full"][0.0]["strict_sign"] == "exact_tie"
    assert grid["full"][0.0]["interpretation"] == "unresolved_preference"

    assert grid["off"][1.0]["model"]["damped"] > grid["off"][0.0]["model"]["damped"]
    assert {row["alpha"] for row in rows["rest"].values()} == {*ra.SCALE_GRID, None}


def test_no_selected_pairs_give_exact_base_across_grid():
    """An empty selection leaves the base step unchanged at every scale."""
    h, ranges = six_group_oracle()
    d0 = torch.ones(6) / 10
    g = torch.ones(6) / 5
    split = ra.split_residual(g, d0, h @ d0, h.mv, ranges, 1.0)

    solved = ra.corrections(split, None, CoupleFacOverlay(damping=1), d0, h @ d0, g)
    assert solved["additivity"]["passed"]
    assert all(
        torch.equal(solved[name]["direction"], d0) for name in ("full", "off", "rest")
    )

    measured = ra.measure_candidates(
        d0, g, h @ d0, h.mv, solved, lambda _: 2.0, floor=1e-4
    )

    for arm in measured["arms"].values():
        assert all(row["strict_sign"] == "exact_tie" for row in arm.values())
        assert all(row["raw_delta_loss"] == 0 for row in arm.values())


def test_pairwise_norm_matching_only_shrinks():
    """Match each pair at the smaller of its two original correction norms."""

    corrections = {
        "full": torch.tensor([4.0, 0.0]),
        "off": torch.tensor([0.0, 2.0]),
        "rest": torch.zeros(2),
    }

    matched = ra.norm_matched(corrections)

    for key, pair in matched.items():
        left, right = key.split("__")
        assert pair[left].norm() <= corrections[left].norm()
        assert pair[right].norm() <= corrections[right].norm()
        assert pair[left].norm() == pytest.approx(pair[right].norm(), abs=1e-6)


def test_execution_isolation_on_failure():
    """A failed trial must return all random streams to their previous state."""
    before = cd.execution_state()

    with pytest.raises(RuntimeError):
        with cd.isolated_execution(before):
            random.random()
            np.random.random()
            torch.rand(1)

            raise RuntimeError("injected")
    after = cd.execution_state()
    assert before["python"] == after["python"]
    assert before["numpy"] == after["numpy"]
    assert torch.equal(before["torch_cpu"], after["torch_cpu"])


def test_capture_registration_inventory_never_deserializes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Check capture integrity from file hashes alone and detect later changes."""
    root = tmp_path / "retained"

    for seed in ra.SEEDS:
        for step in ra.STEPS:
            folder = root / f"seed_{seed}" / f"step_{step:06d}"

            folder.mkdir(parents=True)
            state = folder / "state.pt"
            state.write_bytes(f"static synthetic bytes {seed} {step}".encode())

            manifest: dict[str, Any] = dict(
                schema=cd.SCHEMA, phase=cd.PHASE, seed=seed, step=step
            )
            manifest["sha256"] = cd.file_sha256(state)
            manifest["provenance"] = {"source": {"sha256": "historical"}}

            (folder / "manifest.json").write_text(json.dumps(manifest))
            (folder / "status.json").write_text(
                json.dumps({"kind": "frozen_state", "status": "complete"})
            )

    monkeypatch.setattr(
        torch, "load", lambda *a, **k: pytest.fail("inventory loaded a tensor")
    )
    entries = ra.inventory(root, ra.registration_template("new"))

    assert (
        entries["valid_bytes"] == entries["expected"] == len(ra.SEEDS) * len(ra.STEPS)
    )
    registration = ra.registration_template("new", entries["entries"])
    assert ra.validate_registration(registration, "new")

    assert not ra.validate_registration(registration, "changed")
    assert ra.inventory(root, registration)["tensor_deserialized"] is False
    Path(entries["entries"][0]["capture_path"], "state.pt").write_bytes(b"corrupt")
    with pytest.raises(cd.InvalidProbe):
        ra.inventory(root, registration)


def test_failed_candidate_is_technical_not_scientific_negative():
    """Record a failed loss evaluation as a technical failure, with gain and gates unset."""
    h, ranges = six_group_oracle()
    d0 = torch.ones(6) / 10

    g = -(h @ d0 + d0)
    split = ra.split_residual(g, d0, h @ d0, h.mv, ranges, 1.0)
    solved = ra.corrections(
        split, factored_identity(h), CoupleFacOverlay(damping=1), d0, h @ d0, g
    )

    def fail_nonzero(direction):
        """Allow both baselines but reject any actual correction."""

        if not torch.equal(direction, d0) and not torch.equal(
            direction, torch.zeros_like(d0)
        ):
            raise ValueError("synthetic forward failed")
        return 1.0

    results = ra.measure_candidates(
        d0, g, h @ d0, h.mv, solved, fail_nonzero, floor=1e-4
    )
    off = results["arms"]["off"].values()
    failed = next(row for row in off if row["alpha"] == 1.0)

    assert failed["status"] == "technical_failure"
    assert "gates" not in failed
    assert failed["raw_delta_loss"] is None
    assert failed["raw_status"] == "technical_failure"
    assert results["counts"]["off"]["technical_failure"] >= 1

    counts = results["counts"]["off"]
    assert counts["valid"] + counts["technical_failure"] == counts["expected"]


class SixGroupModel(nn.Module):
    """Six coupled linear maps with running statistics to test buffer isolation."""

    def __init__(self):
        """Use a separate weight matrix for each registered group."""
        super().__init__()
        layers = {name: nn.Linear(2, 2, bias=False) for name in ra.GROUPS}
        self.groups = nn.ModuleDict(layers)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, x):
        """Mix the six outputs before normalisation."""
        return self.bn(sum(layer(x) for layer in self.groups.values()))

    def get_param_groups(self):
        """Keep the weight matrices in saved layout order."""
        return {name: list(self.groups[name].parameters()) for name in ra.GROUPS}


class SyntheticProvider:
    """Generate a reproducible trial step by scaling the gradient directly."""

    def update(self, x, y):
        """Leave the provider stateless across batches."""
        return None

    def base_direction(self, grad):
        """Propose a small descent step."""
        return -0.05 * grad


def _factory(protocol):
    """Require random initialisation for the diagnostic model."""
    assert protocol.pretrained is False
    return SixGroupModel()


def _no_gradient(*args, **kwargs):
    """Fail the test if CPU loading preflight requests a gradient."""
    pytest.fail("CPU loading preflight attempted a gradient/HVP")


@dataclass(frozen=True)
class _Captures:
    """Synthetic inputs and the registration identifying each saved step."""

    root: Path
    registration: Path
    calibration: Path

    def smoke(self, output: Path):
        """Measure the designated calibration capture using the small CPU model."""

        options: dict[str, Any] = dict(
            device=torch.device("cpu"), model_factory=_factory
        )

        return ra.measure_capture(
            self.calibration, output, self.registration, phase="smoke", **options
        )

    def final(self, output: Path, frozen: Path, thresholds: Path):
        """Measure the calibration state again under the frozen protocol."""

        options: dict[str, Any] = dict(
            device=torch.device("cpu"), model_factory=_factory
        )

        options["thresholds"] = thresholds
        return ra.measure_capture(
            self.calibration, output, frozen, phase="final", **options
        )


def _register(root: Path, output: Path) -> None:
    """Run the same byte inventory as the registration command."""
    args = ["residual-ablation", "register", "--capture-root", str(root)]
    assert main([*args, "--output", str(output)]) == 0


@pytest.fixture
def captures(tmp_path: Path) -> _Captures:
    """Save one synthetic batch under the seed and step identities of the protocol."""
    torch.manual_seed(11)
    model = SixGroupModel().train()
    protocol = replace(Exp7Config.b1_cars(), pretrained=False, num_classes=2)

    seed, step = ra.SMOKE_STATE
    records: list[dict[str, Any]] = []

    provider = SyntheticProvider()
    hook = cd.build_capture_hook(
        model, protocol, seed=seed, steps=[step], sink=records.append, provider=provider
    )

    x = torch.tensor([[1.0, 0.3], [0.2, 0.4], [-0.3, 0.7], [-0.8, 1.4]])
    y = torch.tensor([0, 1, 0, 1])
    hook(StepCtx(model, x, y, step, torch.device("cpu")))

    root = tmp_path / "captures"
    calibration = root / f"seed_{seed}" / f"step_{step:06d}"

    for seed, step in ra.STATES:
        payload = {**records[0], "seed": seed, "step": step}
        path = root / f"seed_{seed}" / f"step_{step:06d}"
        cd.write_capture(path, payload, provenance={"source": {"sha256": "synthetic"}})

    registration = tmp_path / "registration.json"
    _register(root, registration)
    return _Captures(root, registration, calibration)


def test_inventory_and_preflight(captures, tmp_path, monkeypatch):
    """Check that CPU preflight validates each inventoried state with gradient-free load checks."""
    args = ["residual-ablation", "inventory", "--capture-root", str(captures.root)]
    args.extend(["--registration", str(captures.registration)])
    inventory = tmp_path / "inventory.json"
    assert main([*args, "--output", str(inventory)]) == 0

    monkeypatch.setattr(torch.autograd, "grad", _no_gradient)
    loading = ra.load_preflight(captures.registration, model_factory=_factory)
    assert loading["status"] == "complete"
    assert loading["valid"] == loading["attempted"] == loading["expected"]
    assert loading["capture_roster"] == json.loads(inventory.read_text())["entries"]


def test_register_refuses_existing_output(captures):
    """Refuse an occupied registration path and preserve its stale contents."""
    captures.registration.write_text("original")
    args = ["residual-ablation", "register", "--capture-root", str(captures.root)]
    assert main([*args, "--output", str(captures.registration)]) != 0
    assert captures.registration.read_text() == "original"


def _check_draws(root: Path, result: dict[str, Any]) -> None:
    """Check every recorded basis against its own factors, state and draw."""
    assert set(result["drawsets"]) == set(ra.DRAWSETS)
    for name, draw in result["drawsets"].items():
        assert draw["split_checks"]["passed"]
        assert all(check["passed"] for check in draw["independent_flat_ad"].values())

        measurements = draw["measurements"]
        for arm, rows in measurements["arms"].items():
            counts = measurements["counts"][arm]
            assert counts["valid"] == counts["expected"] == len(rows)
            assert all(row["status"] == "finite" for row in rows.values())

        artifact = draw["factored_geometry"]
        path = root / artifact["filename"]
        assert artifact["sha256"] == cd.file_sha256(path)
        factors = torch.load(path, weights_only=True)
        assert factors["drawset"] == artifact["drawset"] == name

        for key in ("capture_sha256", "current_source_sha256", "seed", "step"):
            assert factors[key] == artifact[key] == result[key]
        assert factors["registration_sha256"] == result["registration"]["sha256"]
        assert factors["registration_sha256"] == artifact["registration_sha256"]
        assert factors["seeds"] == draw["seeds"]

        space = factors["subspace"]
        assert [list(pair) for pair in space["pairs"]] == draw["selected_pairs"]
        assert space["transform"].shape[1] == space["eigenvalues"].numel()


def _freeze(captures: _Captures, thresholds: Path, frozen: Path) -> None:
    """Bind the completed smoke evidence through the command-line interface."""

    args = ["residual-ablation", "freeze"]
    args.extend(["--smoke-registration", str(captures.registration)])

    args.extend(["--thresholds", str(thresholds), "--output", str(frozen)])
    assert main(args) == 0


def test_synthetic_saved_state_smoke_and_separate_final(captures, tmp_path):
    """Final measurement uses a new output and the calibration's frozen thresholds."""

    before = cd.execution_state()
    smoke = captures.smoke(tmp_path / "smoke")
    thresholds = tmp_path / "smoke" / "thresholds.json"
    frozen = tmp_path / "final-registration.json"
    _freeze(captures, thresholds, frozen)

    final = captures.final(tmp_path / "final", frozen, thresholds)
    assert smoke["phase"] == "smoke" and final["phase"] == "final"
    assert smoke["thresholds"] == final["thresholds"]
    assert smoke["historical_source_sha256"] != smoke["current_source_sha256"]
    assert smoke["registration"]["sha256"] != final["registration"]["sha256"]

    for result in (smoke, final):
        _check_draws(tmp_path / result["phase"], result)
    assert before["python"] == cd.execution_state()["python"]
    assert torch.equal(before["torch_cpu"], cd.execution_state()["torch_cpu"])

    with pytest.raises(FileExistsError):
        captures.final(tmp_path / "final", frozen, thresholds)

    summary = tmp_path / "pilot-summary.json"
    args = ["summarize", "--input-root", str(tmp_path / "smoke")]
    assert main([*args, "--output", str(summary)]) != 0
    assert not summary.exists()


def test_altered_calibration_blocks_freeze_and_final(captures, tmp_path, monkeypatch):
    """Reject a substituted capture or threshold before loading the requested state."""
    smoke = captures.smoke(tmp_path / "smoke")
    path = tmp_path / "smoke" / "thresholds.json"
    frozen = tmp_path / "frozen.json"
    _freeze(captures, path, frozen)

    def forbidden_loading(_):
        """Fail the test if a calibration mismatch reaches capture loading."""
        pytest.fail("mismatched calibration reached capture loading")

    monkeypatch.setattr(ra, "_capture_manifest", forbidden_loading)

    changes: dict[str, Any] = dict(capture_sha256="another-capture", role="unrelated")
    changes["gain_floor"] = 2 * smoke["thresholds"]["gain_floor"]
    changes["same_candidate_repeatability_spread"] = float("nan")

    for field, value in changes.items():
        altered = {**smoke["thresholds"], field: value}
        path.write_text(json.dumps(altered))
        invalid = tmp_path / f"invalid-freeze-{field}.json"
        blocked = tmp_path / f"blocked-final-{field}"

        with pytest.raises(cd.InvalidProbe):
            ra.freeze_final_registration(captures.registration, path, invalid)
        with pytest.raises(cd.InvalidProbe):
            captures.final(blocked, frozen, path)
        assert not invalid.exists() and not blocked.exists()


def test_failed_geometry_keeps_unattempted_draws(captures, tmp_path, monkeypatch):
    """Count only the failed draw as attempted and leave every candidate pending."""

    def broken_primary(*args, **kwargs):
        """Fail before the first loss comparison."""
        raise cd.InvalidProbe("injected primary geometry failure")

    monkeypatch.setattr(ra, "_geometry", broken_primary)
    output = tmp_path / "failed"
    with pytest.raises(cd.InvalidProbe):
        captures.smoke(output)

    partial = json.loads((output / "results.json").read_text())
    counts = partial["drawset_counts"]
    assert counts["attempted"] == counts["technical_failure"] == 1
    assert counts["not_attempted"] == counts["expected"] - counts["attempted"]

    draws = iter(partial["drawsets"][key] for key in ra.DRAWSETS)
    assert next(draws)["status"] == "technical_failure"
    assert all(draw["status"] == "not_attempted" for draw in draws)
    for arm in partial["counts"].values():
        assert arm["not_attempted"] == arm["expected"]


def test_incompatible_targets_block_smoke_before_gradients(
    captures, tmp_path, monkeypatch
):
    """A byte-valid capture with an invalid class index fails the all-state check."""
    roster = json.loads(captures.registration.read_text())["capture_roster"]

    other = next(
        Path(r["capture_path"])
        for r in roster
        if Path(r["capture_path"]) != captures.calibration
    )

    state = other / "state.pt"
    payload = torch.load(state, weights_only=True)

    payload["y"] = torch.full_like(payload["y"], payload["config"]["num_classes"])
    torch.save(payload, state)

    manifest_path = other / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"] = cd.file_sha256(state)
    manifest["batch_hashes"]["y"] = cd.tensor_sha256(payload["y"])
    manifest_path.write_text(json.dumps(manifest))

    changed = replace(captures, registration=tmp_path / "incompatible.json")
    _register(changed.root, changed.registration)
    monkeypatch.setattr(torch.autograd, "grad", _no_gradient)
    before = cd.execution_state()
    output = tmp_path / "blocked"

    with pytest.raises(cd.InvalidProbe):
        changed.smoke(output)
    blocked = json.loads((output / "results.json").read_text())
    report = blocked["loading_preflight"]

    assert report["valid"] == len(roster) - 1
    assert report["technical_failure"] == 1

    assert blocked["drawset_counts"]["attempted"] == 0
    assert before["python"] == cd.execution_state()["python"]
    assert torch.equal(before["torch_cpu"], cd.execution_state()["torch_cpu"])


def test_environment_identity_keeps_prefix_and_package_builds():
    """A registration identifies the interpreter and its numerical runtime."""
    identity = ra.registration_template("source")["environment_identity"]
    assert identity["sys_prefix"] == sys.prefix
    assert identity["python_executable"] == sys.executable
    assert all(identity[key] for key in ("python", "torch", "numpy", "torchvision"))


def test_overflow_baseline_keeps_rows_and_strict_json():
    """Preserve finite observed loss changes and valid JSON on model overflow."""
    d0 = torch.full((6,), 1e20)

    zero = torch.zeros_like(d0)
    solved = {name: {"delta": zero, "direction": d0} for name in ra.ARMS}
    result = ra.measure_candidates(
        d0, zero, zero, lambda _: zero, solved, lambda _: 1.0, floor=1e-4
    )

    json.dumps(result, allow_nan=False)
    assert result["baselines"]["model_d0"] is None
    assert result["baselines"]["status"] == "technical_failure"

    for name, arm in result["arms"].items():
        assert result["counts"][name]["technical_failure"] == len(arm)

        for row in arm.values():
            assert row["status"] == "technical_failure"
            assert row["raw_delta_loss"] == 0.0
            assert row["applied_gain"] is None
            assert row["numerical_failures"]


def test_failure_record_predeclares_both_drawsets(captures, tmp_path, monkeypatch):
    """A load failure leaves the state identity and all pending comparisons on disk."""

    def corrupt(_):
        """Fail after registration but before loading any captured tensors."""
        raise cd.InvalidProbe("synthetic corruption before loading")

    monkeypatch.setattr(ra, "_capture_manifest", corrupt)
    output = tmp_path / "new-smoke"
    with pytest.raises(cd.InvalidProbe):
        captures.smoke(output)

    result = json.loads((output / "results.json").read_text())
    assert result["requested_capture"] == str(captures.calibration)
    assert (result["seed"], result["step"]) == ra.SMOKE_STATE
    assert result["registration"]["sha256"] == cd.file_sha256(captures.registration)
    assert result["status"] == "technical_failure"

    assert set(result["drawsets"]) == set(ra.DRAWSETS)
    for draw in result["drawsets"].values():
        assert draw["status"] == "not_attempted"
        for counts in draw["measurements"]["counts"].values():
            assert counts["not_attempted"] == counts["expected"]
