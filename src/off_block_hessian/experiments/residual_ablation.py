"""Compare three residual inputs at saved K-FAC steps.

Each state supplies the step and batch. The full, off-block and remaining
residuals share a basis and a reduced Hessian. A separate calibration run
checks every capture and sets the loss resolution before final measurements.
"""

from __future__ import annotations

import json
import math
import resource
import sys
import time

# isort: split

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path

# isort: split

from typing import Any

import torch
from torch import Tensor, nn

from off_block_hessian.corrections import overlay as ov
from off_block_hessian.corrections import residual
from off_block_hessian.corrections.safeguard import LossAt, model_value
from off_block_hessian.corrections.types import HessianOracle, Pair

# isort: split

from off_block_hessian.hessian.param_space import BlockDraws, ParamCurvature
from off_block_hessian.hessian.phi_baselines import phi_sep

from . import capture as saved
from . import causal_diagnostics as cd
from .config import Exp7Config
from .param_ops import group_major_params, trial_forward, trial_loss
from .provenance import environment_block

Record = dict[str, Any]
Fields = Mapping[str, Any]
ModelFactory = saved.ModelFactory
CandidateScales = dict[str, dict[str, float | None]]

SCHEMA = 2
GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")
SCALE_GRID = cd.SCALE_GRID
DRAWSETS = {"primary": (100_003, 200_003), "sensitivity": (300_003, 400_003)}
TOLERANCES = cd.Tolerances()

SEEDS = (42, 43, 44)
STEPS = (20, 60, 200)
STATES = tuple(product(SEEDS, STEPS))
SMOKE_STATE = (42, 60)

ARMS = residual.ARMS
PAIRS = residual.PAIRS
_check = residual._check
action_coverage = residual.action_coverage
norm_matched = residual.norm_matched

# The fields in the saved training configuration and the registration differ.
_OVERLAY = ov.CoupleFacOverlay(rank=4, n_power_iter=8, damping=1.0, max_pairs=3)
_PROTOCOL: Record = dict(damping=_OVERLAY.damping, tau=0.1, coupling_n_probes_online=10)
_PROTOCOL.update(overlay_rank=_OVERLAY.rank, overlay_n_power_iter=_OVERLAY.n_power_iter)
_PROTOCOL.update(overlay_max_pairs=_OVERLAY.max_pairs, tr_ratio=2.0)


def environment_identity() -> Record:
    """Record the interpreter, virtual environment and numerical package builds."""

    identity: Record = dict(
        python=sys.version.split()[0], python_executable=sys.executable
    )

    identity.update(sys_prefix=sys.prefix, torch=str(torch.__version__))
    identity["torch_cuda_build"] = torch.version.cuda
    identity.update(numpy=version("numpy"), torchvision=version("torchvision"))
    return identity


def guard_output(
    output: Path, inputs: list[Path], *, protected_root: Path | None = None
) -> None:
    """Reject overlap in either direction, including through symbolic links."""
    target = output.resolve()
    protected = inputs if protected_root is None else [*inputs, protected_root]

    for path in protected:
        root = path.resolve()
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError(f"output/input overlap: {target} and {root}")


def registration_template(
    source_sha256: str, capture_roster: list[Record] | None = None
) -> Record:
    """Bind the measurement settings to the installed source and saved states."""

    registration: Record = dict(measurement_schema=SCHEMA, registration_phase="smoke")
    registration["capture_roster"] = (
        capture_roster if capture_roster is not None else []
    )

    registration["current_source_sha256"] = source_sha256
    registration["installed_source_root"] = str(Path(__file__).resolve().parents[1])
    registration["environment_identity"] = environment_identity()

    registration.update(historical_probe_replay=False, d0_recomputed=False)
    registration.update(partition=list(GROUPS), seeds=list(SEEDS), steps=list(STEPS))
    registration["drawsets"] = {key: list(v) for key, v in DRAWSETS.items()}
    registration["alpha_grid"] = list(SCALE_GRID)

    registration["lambda"] = _OVERLAY.damping

    registration.update(
        coupling_probes=_PROTOCOL["coupling_n_probes_online"],
        rank=_OVERLAY.rank,
        power_iterations=_OVERLAY.n_power_iter,
    )

    registration.update(tau=_PROTOCOL["tau"], max_pairs=_OVERLAY.max_pairs)
    registration.update(norm_ratio=_PROTOCOL["tr_ratio"], tolerances=asdict(TOLERANCES))
    registration["precision"] = "saved_runtime_float32_no_autocast_change"

    registration["cohorts"] = (
        "smoke_and_final_separate;final_remeasures_all_nine_states"
    )
    return registration


def _valid_roster(roster: Any) -> bool:
    """Require one byte-checked capture per state in the registered order."""
    if not isinstance(roster, list) or len(roster) != len(STATES):
        return False
    paths = set()

    for row, state in zip(roster, STATES, strict=True):
        if not isinstance(row, dict) or (row.get("seed"), row.get("step")) != state:
            return False
        if row.get("status") != "bytes_checked_not_loaded":
            return False

        path = row.get("capture_path")
        if not isinstance(path, str) or not Path(path).is_absolute():
            return False
        paths.add(path)

        for key in ("capture_sha256", "historical_source_sha256"):
            if not isinstance(row.get(key), str):
                return False

    return len(paths) == len(roster)


def _valid_calibration(binding: Any) -> bool:
    """Require a path and digest for each of the four calibration files."""
    keys = {"thresholds", "smoke_registration", "smoke_results", "smoke_status"}
    if not isinstance(binding, dict) or set(binding) != keys:
        return False

    for entry in binding.values():
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            return False
        if not all(isinstance(value, str) for value in entry.values()):
            return False

    return True


def validate_registration(registration: Fields, current_sha: str) -> bool:
    """Check all registered settings, including source and runtime identity."""
    roster = registration.get("capture_roster", [])
    if not _valid_roster(roster):
        return False

    expected = registration_template(current_sha, roster)
    if registration.get("registration_phase") == "final":
        binding = registration.get("smoke_calibration")
        if not _valid_calibration(binding):
            return False

        expected.update(registration_phase="final", smoke_calibration=binding)
    return dict(registration) == expected


def _registered_capture(registration: Fields, seed: int, step: int) -> Record:
    """Find the capture used at this pre-update step."""

    return next(
        row
        for row in registration["capture_roster"]
        if (row["seed"], row["step"]) == (seed, step)
    )


def _artifact(path: Path) -> dict[str, str]:
    """Bind a file to its resolved path and current contents."""
    return {"path": str(path.resolve()), "sha256": cd.file_sha256(path)}


def _calibration_identity(registration: Fields, registration_sha: str) -> Record:
    """Identify the calibration source, registered state and numerical settings."""

    identity: Record = dict(
        measurement_schema=SCHEMA, role="technical_smoke_only_not_final_data"
    )
    identity["source_sha256"] = registration["current_source_sha256"]
    identity["smoke_registration_sha256"] = registration_sha

    identity.update(capture_seed=SMOKE_STATE[0], capture_step=SMOKE_STATE[1])
    identity.update(
        tolerances=asdict(TOLERANCES),
        environment_identity=registration["environment_identity"],
    )

    return identity


def _validate_thresholds(
    fixed: Fields, registration: Fields, registration_sha: str
) -> None:
    """Check the calibration state, technical role and repeatability formula."""
    calibration = _registered_capture(registration, *SMOKE_STATE)

    if fixed.get("capture_sha256") != calibration["capture_sha256"]:
        raise cd.InvalidProbe(
            "thresholds do not match the registered calibration capture"
        )

    expected = _calibration_identity(registration, registration_sha)

    if any(fixed.get(key) != value for key, value in expected.items()):
        raise cd.InvalidProbe(
            "thresholds role/source/registration/environment differs from smoke"
        )

    spread = fixed.get("same_candidate_repeatability_spread")
    floor = fixed.get("gain_floor")

    if isinstance(spread, bool) or not isinstance(spread, (float, int)):
        raise cd.InvalidProbe("repeatability must be a number")
    if isinstance(floor, bool) or not isinstance(floor, (float, int)):
        raise cd.InvalidProbe("gain floor must be a number")

    finite = math.isfinite(spread) and math.isfinite(floor)
    if not finite or spread < 0 or floor != max(1e-4, 10 * spread):
        raise cd.InvalidProbe("gain floor does not match finite smoke repeatability")


def _check_smoke_result(
    smoke: Fields, fixed: Fields, results: Fields, status: Fields, registration_sha: str
) -> None:
    """Verify that all states loaded and both calibration draws finished."""

    if (
        status.get("status") != "complete"
        or status.get("kind") != f"residual_ablation_v{SCHEMA}_smoke"
    ):
        raise cd.InvalidProbe("incomplete residual calibration run")

    preflight = results.get("loading_preflight", {})

    required: Record = dict(status="complete", registration_sha256=registration_sha)
    required.update(capture_roster=smoke["capture_roster"], valid=len(STATES))

    if any(preflight.get(key) != value for key, value in required.items()):
        raise cd.InvalidProbe("freeze requires a completed all-state load preflight")
    for key in ("current_source_sha256", "environment_identity"):
        if results.get(key) != smoke[key] or preflight.get(key) != smoke[key]:
            raise cd.InvalidProbe("smoke or preflight source/environment mismatch")

    expected: Record = dict(phase="smoke", status="complete", thresholds=fixed)
    expected["capture_sha256"] = fixed["capture_sha256"]

    if any(results.get(key) != value for key, value in expected.items()):
        raise cd.InvalidProbe("smoke result does not match calibration")
    if results.get("registration", {}).get("sha256") != registration_sha:
        raise cd.InvalidProbe("smoke registration digest mismatch")

    if results.get("drawset_counts", {}).get("valid") != len(DRAWSETS):
        raise cd.InvalidProbe("incomplete calibration draws")


def freeze_final_registration(
    smoke_registration: Path,
    thresholds: Path,
    output: Path,

    *,
    protected_root: Path | None = None,
) -> Record:
    """Write a new final registration bound to the completed calibration run."""

    smoke = json.loads(smoke_registration.read_text())
    matches = validate_registration(smoke, cd.source_hashes()["sha256"])

    if not matches or smoke["registration_phase"] != "smoke":
        raise cd.InvalidProbe(
            "freeze requires the matching installed smoke registration"
        )

    files = {"thresholds": thresholds, "smoke_registration": smoke_registration}
    files["smoke_results"] = thresholds.parent / "results.json"
    files["smoke_status"] = thresholds.parent / "status.json"

    inputs = [Path(row["capture_path"]) for row in smoke["capture_roster"]]
    guard_output(output, [*inputs, *files.values()], protected_root=protected_root)
    fixed = json.loads(thresholds.read_text())
    registration_sha = cd.file_sha256(smoke_registration)
    _validate_thresholds(fixed, smoke, registration_sha)

    results = json.loads(files["smoke_results"].read_text())
    status = json.loads(files["smoke_status"].read_text())
    _check_smoke_result(smoke, fixed, results, status, registration_sha)

    binding = {name: _artifact(path) for name, path in files.items()}
    final = {**smoke, "registration_phase": "final", "smoke_calibration": binding}
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x") as stream:
        json.dump(final, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return final


def _final_thresholds(registration: Fields, supplied: Path) -> Record:
    """Recheck the frozen file digests before using a calibrated gain floor."""
    if registration["registration_phase"] != "final":
        raise cd.InvalidProbe("final measurement requires a frozen final registration")

    binding = registration["smoke_calibration"]
    if str(supplied.resolve()) != binding["thresholds"]["path"]:
        raise cd.InvalidProbe("The threshold path differs from the registered path")

    for name, entry in binding.items():
        if cd.file_sha256(Path(entry["path"])) != entry["sha256"]:
            raise cd.InvalidProbe(f"The calibration file has changed since registration: {name}")

    smoke_path = Path(binding["smoke_registration"]["path"])
    smoke = json.loads(smoke_path.read_text())
    matches = validate_registration(smoke, registration["current_source_sha256"])

    same_roster = smoke.get("capture_roster") == registration["capture_roster"]
    if not matches or smoke["registration_phase"] != "smoke" or not same_roster:
        raise cd.InvalidProbe(
            "frozen smoke registration differs from final registration"
        )

    fixed = json.loads(supplied.read_text())
    _validate_thresholds(fixed, smoke, binding["smoke_registration"]["sha256"])
    return fixed


def split_residual(
    g: Tensor,
    d0: Tensor,
    hd0: Tensor,

    hvp: HessianOracle,
    ranges: Mapping[str, slice],
    damping: float,
) -> Record:
    """Require the six saved groups in their original parameter order."""

    if tuple(ranges) != GROUPS:
        raise cd.InvalidProbe("capture must have six contiguous saved groups")

    limits = dict(
        atol=TOLERANCES.atol,
        grad_rtol=TOLERANCES.grad_rtol,
        hvp_rtol=TOLERANCES.hvp_rtol,
    )

    try:
        return residual.split_residual(g, d0, hd0, hvp, ranges, damping, **limits)
    except residual.InvalidResidual as error:
        raise cd.InvalidProbe(str(error)) from error


def corrections(
    split: Fields,
    subspace: ov.OverlaySubspace | None,
    overlay: ov.CoupleFacOverlay,

    d0: Tensor,
    hd0: Tensor,
    g: Tensor,
) -> Record:
    """Apply the registered direction checks and flag invalid probes."""

    limits = dict(atol=TOLERANCES.atol, rtol=TOLERANCES.grad_rtol)

    try:
        return residual.corrections(split, subspace, overlay, d0, hd0, g, **limits)
    except residual.InvalidResidual as error:
        raise cd.InvalidProbe(str(error)) from error


_NUMERICAL_ERRORS = (RuntimeError, ValueError, OverflowError, TypeError)

_COUNT_FIELDS = {
    "status": "counts",
    "raw_status": "raw_counts",
    "applied_status": "applied_counts",
}


def _candidate_labels(solved: Fields | None = None) -> CandidateScales:
    """List the scale grid and pairwise controls in evaluation order."""
    labels: CandidateScales = {
        arm: {f"alpha_{i}": alpha for i, alpha in enumerate(SCALE_GRID)} for arm in ARMS
    }

    norms = (
        {arm: float(solved[arm]["delta"].norm()) for arm in ARMS}
        if solved is not None
        else {}
    )

    for left, right in PAIRS:
        name = f"matched_{left}__{right}"
        labels[left][name] = labels[right][name] = None

        if norms and math.isfinite(norms[left]) and math.isfinite(norms[right]):
            scales = residual.matching_scales(norms[left], norms[right])
            labels[left][name], labels[right][name] = scales

    return labels


def _outcomes(statuses: list[str], valid: str) -> dict[str, int]:
    """Count technical failures separately from work awaiting its first attempt."""
    pending = statuses.count("not_attempted")
    counts = dict(expected=len(statuses), attempted=len(statuses) - pending)

    counts.update(
        valid=statuses.count(valid),
        technical_failure=statuses.count("technical_failure"),
    )
    counts["not_attempted"] = pending

    return counts


def _row_counts(rows: Fields, status_field: str = "status") -> dict[str, int]:
    """Count unresolved preferences only among finite observations."""

    field = (
        "applied_interpretation"
        if status_field == "applied_status"
        else "interpretation"
    )

    statuses = [row.get(status_field, "not_attempted") for row in rows.values()]
    unresolved = sum(
        row.get(status_field) == "finite" and row.get(field) == "unresolved_preference"
        for row in rows.values()
    )

    return {**_outcomes(statuses, "finite"), "unresolved": unresolved}


def _measurement_counts(measurements: Record) -> None:
    """Keep raw loss and safeguarded outcome counts separate."""
    for field, target in _COUNT_FIELDS.items():
        measurements[target] = {
            arm: _row_counts(rows, field) for arm, rows in measurements["arms"].items()
        }

    measurements["unresolved_is_subset_of_valid"] = True


def _empty_measurements() -> Record:
    """Declare every candidate before attempting the first numerical operation."""
    arms: Record = {}
    for arm, entries in _candidate_labels().items():
        arms[arm] = {}

        for label, alpha in entries.items():
            row = dict.fromkeys(_COUNT_FIELDS, "not_attempted")
            kind = "scale" if alpha is not None else "matched_down_only"
            arms[arm][label] = {**row, "alpha": alpha, "kind": kind}

    result = {"arms": arms}
    _measurement_counts(result)
    return result


def _number(value: float, field: str, failures: list[str]) -> float | None:
    """Keep a reason for each non-finite scalar written as JSON null."""
    if not math.isfinite(value):
        failures.append(f"{field}: nonfinite {value}")
        return None
    return value


def _repeat_losses(
    loss_at: LossAt, direction: Tensor, field: str, failures: list[str]
) -> list[float | None]:
    """Evaluate the same step three times and retain failed attempts in place."""
    values: list[float | None] = []

    for i in range(3):
        try:
            values.append(_number(float(loss_at(direction)), f"{field}[{i}]", failures))
        except _NUMERICAL_ERRORS as error:
            failures.append(f"{field}[{i}]: {type(error).__name__}: {error}")

            values.append(None)

    return values


def _preference(gain: float, floor: float) -> str:
    """Treat loss changes at or below the repeatability floor as unresolved."""
    if abs(gain) <= floor:
        return "unresolved_preference"
    return "improvement" if gain > 0 else "harm"


def _strict_sign(gain: float) -> str:
    """Classify the observed change before accounting for numerical resolution."""
    if gain == 0:
        return "exact_tie"
    return "improvement" if gain > 0 else "harm"


@dataclass(frozen=True)
class _Candidates:
    """Steps sharing a reference direction, a batch and a curvature graph."""

    d0: Tensor
    g: Tensor
    hd0: Tensor
    hvp: HessianOracle

    solved: Fields
    loss_at: LossAt
    floor: float
    norm_ratio: float

    def direction(self, arm: str, label: str, scale: float | None) -> Tensor | None:
        """Use the saved step and native corrected step at the grid endpoints."""
        if label == "alpha_0":
            return self.d0
        if label == f"alpha_{len(SCALE_GRID) - 1}":
            return self.solved[arm]["direction"]

        if scale is None:
            return None
        return self.d0 + scale * self.solved[arm]["delta"]

    def baselines(self) -> Record:
        """Measure the original loss, base-step loss, model and norm once per draw."""

        failures: list[str] = []
        origin = _repeat_losses(
            self.loss_at, torch.zeros_like(self.d0), "loss_theta", failures
        )
        base = _repeat_losses(self.loss_at, self.d0, "loss_d0", failures)

        value = model_value(self.g, self.d0, self.hd0, damping=1.0)
        m0 = _number(value, "model_d0", failures)
        norm0 = _number(float(self.d0.norm()), "norm_d0", failures)

        if not all(bool(torch.isfinite(v).all()) for v in (self.d0, self.g, self.hd0)):
            failures.append("nonfinite baseline direction/gradient/HVP")
        status = "technical_failure" if failures else "finite"

        values = dict(theta=origin, d0=base, model_d0=m0, norm_d0=norm0)
        return {**values, "status": status, "numerical_failures": failures}

    def model(
        self, d: Tensor, label: str, m0: float | None, failures: list[str]
    ) -> Record:
        """Keep the undamped model and damping penalty even if the comparison fails."""
        undamped = damped = penalty = None

        try:
            hd = self.hd0 if label == "alpha_0" else self.hvp(d)
            if not bool(torch.isfinite(hd).all()):
                failures.append("nonfinite candidate HVP")

            value = model_value(self.g, d, hd, damping=0.0)
            undamped = _number(value, "model.undamped", failures)
            penalty = _number(float(0.5 * d.dot(d)), "model.damping", failures)
            value = model_value(self.g, d, hd, damping=1.0)
            damped = _number(value, "model.damped", failures)

        except _NUMERICAL_ERRORS as error:
            failures.append(f"candidate HVP/model: {type(error).__name__}: {error}")

        delta = None
        if damped is not None and m0 is not None:
            delta = _number(damped - m0, "model.model_delta", failures)

        return dict(
            undamped=undamped, damping=penalty, damped=damped, model_delta=delta
        )

    def measure_loss(self, row: Record, direction: Tensor, failures: list[str]) -> None:
        """Retain finite raw differences even when another check failed."""
        loss_failures: list[str] = []

        repeats = _repeat_losses(self.loss_at, direction, "loss", loss_failures)
        failures.extend(loss_failures)
        row.update(
            loss_repeats=repeats, loss=repeats[0], raw_status="technical_failure"
        )

        if repeats[0] is None or row["loss_d0"] is None:
            return
        delta = _number(repeats[0] - row["loss_d0"], "raw_delta_loss", failures)
        if delta is None:
            return

        row.update(raw_delta_loss=delta, actual_gain=-delta)
        if not loss_failures and all(
            value is not None for value in row["loss_d0_repeats"]
        ):
            row["raw_status"] = "finite"

        row["strict_sign"] = _strict_sign(-delta)
        row["interpretation"] = _preference(-delta, self.floor)

    def measure(
        self, row: Record, arm: str, label: str, scale: float | None, baseline: Fields
    ) -> None:
        """Evaluate one proposal; apply the safeguard only with complete evidence."""

        failures = list(baseline["numerical_failures"])
        row.update(status="technical_failure", applied_status="technical_failure")
        row.update(loss_theta_repeats=baseline["theta"], loss_d0_repeats=baseline["d0"])

        row.update(loss_theta=baseline["theta"][0], loss_d0=baseline["d0"][0])
        row.update(
            model_baseline=baseline["model_d0"], raw_delta_loss=None, actual_gain=None
        )
        row.update(applied_gain=None, applied_direction=None)

        direction = self.direction(arm, label, scale)
        if direction is None or not bool(torch.isfinite(direction).all()):
            failures.append("nonfinite direction or unresolved norm-matching scale")
            row["numerical_failures"] = failures
            return

        norm0 = baseline["norm_d0"]
        norm = _number(float(direction.norm()), "step_norm", failures)
        change = _number(
            float((direction - self.d0).norm()), "correction_norm", failures
        )

        near_zero = None
        if change is not None and norm0 is not None:
            near_zero = (
                change == 0 or change < TOLERANCES.correction_relative_floor * norm0
            )

        row.update(
            step_norm=norm, correction_norm=change, near_zero_correction=near_zero
        )

        row["norm_match_scale"] = scale if label.startswith("matched_") else None
        row["model"] = self.model(direction, label, baseline["model_d0"], failures)
        self.measure_loss(row, direction, failures)

        if failures:
            row["gates_status"] = "unavailable_technical_failure"
            row["numerical_failures"] = failures
            row["technical_error"] = "; ".join(failures)
            return

        assert norm is not None

        delta = row["model"]["model_delta"]
        gates = cd._gates(
            norm, norm0, delta, row["loss"], row["loss_d0"], self.norm_ratio
        )

        applied = row["actual_gain"] if gates["accepted"] else 0.0
        row.update(status="finite", gates=gates, applied_status="finite")
        row.update(
            applied_direction="raw" if gates["accepted"] else "d0", applied_gain=applied
        )

        row["applied_strict_sign"] = _strict_sign(applied)
        row["applied_interpretation"] = _preference(applied, self.floor)

    def reverse_order(self, rows: Fields, scales: CandidateScales) -> None:
        """Re-evaluate finite candidates in reverse to detect order dependence."""

        for arm in reversed(ARMS):
            for label, scale in reversed(tuple(scales[arm].items())):
                row = rows[arm][label]
                if row["status"] != "finite":
                    continue

                try:
                    direction = self.direction(arm, label, scale)
                    assert direction is not None
                    value = float(self.loss_at(direction))

                    if not math.isfinite(value):
                        raise cd.InvalidProbe("nonfinite reverse-order loss")
                    row["reverse_order_loss"] = value

                except _NUMERICAL_ERRORS as error:
                    row.update(
                        status="technical_failure", applied_status="technical_failure"
                    )
                    row.update(applied_gain=None, applied_direction=None)

                    row["technical_error"] = f"reverse order: {error}"


def _loss_interactions(rows: Fields) -> Record:
    """Subtract the component loss changes from the full change at each scale."""
    result: Record = {}
    for i in range(len(SCALE_GRID)):
        label = f"alpha_{i}"
        values = [rows[arm][label] for arm in ARMS]

        if not all(row["raw_status"] == "finite" for row in values):
            result[label] = {"status": "technical_unavailable"}
            continue

        full, off, rest = (row["raw_delta_loss"] for row in values)
        delta = full - off - rest
        finite = math.isfinite(delta)

        result[label] = {
            "status": "finite" if finite else "nonfinite",
            "delta_loss_full_minus_components": delta if finite else None,
        }
    return result


def measure_candidates(
    d0: Tensor,
    g: Tensor,

    hd0: Tensor,
    hvp: HessianOracle,
    solved: Fields,
    loss_at: LossAt,

    *,
    floor: float,
    norm_ratio: float = 2.0,
    reverse_order_check: bool = False,
) -> Record:
    """Measure the grid and norm-matched controls against the same base step."""

    trial = _Candidates(d0, g, hd0, hvp, solved, loss_at, floor, norm_ratio)
    baseline = trial.baselines()
    scales = _candidate_labels(solved)
    result = _empty_measurements()
    rows = result["arms"]

    for arm, entries in scales.items():
        for label, scale in entries.items():
            trial.measure(rows[arm][label], arm, label, scale, baseline)

    if reverse_order_check:
        trial.reverse_order(rows, scales)
    result["loss_interaction"] = _loss_interactions(rows)
    result["baselines"] = baseline
    result["norm_matched_pairs"] = [f"{left}__{right}" for left, right in PAIRS]

    _measurement_counts(result)
    return result


def _capture_manifest(path: Path) -> Record:
    """Verify completion, schema and the raw tensor-file checksum of a capture."""
    manifest = json.loads((path / "manifest.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if status["kind"] != "frozen_state" or status["status"] != "complete":
        raise cd.InvalidProbe("capture not completed")

    if manifest["sha256"] != cd.file_sha256(path / "state.pt"):
        raise cd.InvalidProbe("capture bytes differ from manifest")
    if manifest["schema"] != cd.SCHEMA or manifest["phase"] != cd.PHASE:
        raise cd.InvalidProbe("capture schema or phase mismatch")
    return manifest


def inventory(root: Path, registration: Fields) -> Record:
    """Verify the capture files and historical source identities using the manifests."""
    entries = []
    for seed, step in STATES:
        path = root / f"seed_{seed}" / f"step_{step:06d}"
        entry: Record = {"seed": seed, "step": step}

        try:
            manifest = _capture_manifest(path)
            if (manifest["seed"], manifest["step"]) != (seed, step):
                raise cd.InvalidProbe("capture seed/step identity mismatch")

            source = manifest["provenance"].get("source")
            if not source or "sha256" not in source:
                raise cd.InvalidProbe("historical source identity missing")

            entry.update(
                status="bytes_checked_not_loaded", capture_sha256=manifest["sha256"]
            )
            entry["capture_path"] = str(path.resolve())
            entry["historical_source_sha256"] = source["sha256"]

        except (KeyError, ValueError, OSError, TypeError, cd.InvalidProbe) as error:
            entry.update(status="technical_failure", reason=str(error))
        entries.append(entry)

    if registration.get("capture_roster") and entries != registration["capture_roster"]:
        raise cd.InvalidProbe(
            "capture bytes or historical source drifted since registration"
        )
    valid = sum(e["status"] == "bytes_checked_not_loaded" for e in entries)

    result: Record = dict(measurement_schema=SCHEMA, expected=len(STATES))
    result["current_source_sha256"] = registration["current_source_sha256"]
    result.update(valid_bytes=valid, entries=entries)
    result.update(tensor_deserialized=False, model_loaded=False, hvp_run=False)
    return result


def _registered_payload(path: Path, registered: Fields) -> Record:
    """Check both the saved bytes and the identity inside the loaded payload."""
    manifest = _capture_manifest(path)
    source = manifest["provenance"]["source"]["sha256"]

    same_source = source == registered["historical_source_sha256"]
    if manifest["sha256"] != registered["capture_sha256"] or not same_source:
        raise cd.InvalidProbe(
            "capture bytes or historical source differ from registration"
        )

    payload, loaded_manifest = cd.load_capture(path)
    state = registered["seed"], registered["step"]
    if loaded_manifest != manifest or (payload["seed"], payload["step"]) != state:
        raise cd.InvalidProbe("capture identity mismatch")
    return payload


def _check_saved_model(model: Any, payload: Fields) -> None:
    """Check shapes and dtypes before loading can silently cast saved tensors."""
    expected = model.state_dict()
    stored = payload["state_dict"]
    if set(expected) != set(stored):
        raise cd.InvalidProbe("loading preflight weights/buffers differ")

    for name, value in expected.items():
        if value.shape != stored[name].shape or value.dtype != stored[name].dtype:
            raise cd.InvalidProbe(
                "loading preflight weights/buffers shape or dtype mismatch"
            )

    saved.require_finite(*stored.values())
    if not all(type(mode) is bool for mode in payload["modes"].values()):
        raise cd.InvalidProbe("loading preflight invalid saved module modes")
    cd.restore_model(model, payload)

    if tuple(row["group"] for row in payload["layout"]) != GROUPS:
        raise cd.InvalidProbe("loading preflight partition is not the six saved groups")

    if payload["d0"].numel() != sum(p.numel() for p in group_major_params(model)):
        raise cd.InvalidProbe(
            "loading preflight stored vector length does not match layout"
        )


def _load_registered_capture(
    registered: Fields, model_factory: ModelFactory | None
) -> Record:
    """Run one forward pass on the CPU with gradients disabled and the saved modes restored."""
    payload = _registered_payload(Path(registered["capture_path"]), registered)
    d0, g0, x, y = (payload[key] for key in ("d0", "g0", "x", "y"))

    vectors = (
        d0.ndim == 1 and g0.shape == d0.shape and d0.dtype == g0.dtype == torch.float32
    )
    batch = x.dtype == d0.dtype and x.ndim >= 2 and y.dtype == torch.int64
    targets = y.ndim == 1 and y.numel() > 0 and batch and x.shape[0] == y.shape[0]

    if not vectors or not targets:
        raise cd.InvalidProbe(
            "loading preflight d0/g0/prepared batch dimensions or dtypes invalid"
        )

    saved.require_finite(d0, g0, x, y)
    protocol = saved.config_from_payload(payload)

    if int(y.min()) < 0 or int(y.max()) >= protocol.num_classes:
        raise cd.InvalidProbe(
            "loading preflight class target outside registered class range"
        )

    if model_factory is None:
        from .training_comparison import build_model

        model_factory = build_model

    with cd.isolated_execution(payload["runtime"], device=torch.device("cpu")):
        model = model_factory(replace(protocol, pretrained=False)).to(
            device="cpu", dtype=d0.dtype
        )
        _check_saved_model(model, payload)

        with torch.no_grad():
            logits = saved.BufferedModel(model)(x)

        saved.require_finite(logits)
        if logits.shape != (y.numel(), protocol.num_classes):
            raise cd.InvalidProbe("loading preflight output/class shape mismatch")

        for name, value in model.state_dict().items():
            if not torch.equal(value, payload["state_dict"][name]):
                raise cd.InvalidProbe("loading preflight mutated model state")

    result = {**registered, "status": "compatible_loaded"}
    result.update(batch_shape=list(x.shape), target_shape=list(y.shape))
    result.update(dtype=str(d0.dtype), parameter_count=d0.numel())
    result.update(num_classes=protocol.num_classes, state_preserved=True)
    return result


def load_preflight(
    registration_path: Path, *, model_factory: ModelFactory | None = None
) -> Record:
    """Validate the registered captures one at a time on CPU with autograd disabled."""
    registration = json.loads(registration_path.read_text())

    if not validate_registration(registration, cd.source_hashes()["sha256"]):
        raise cd.InvalidProbe(
            "loading preflight registration/source/environment mismatch"
        )

    entries = []
    cpu = torch.device("cpu")

    with cd.isolated_execution(cd.execution_state(cpu), device=cpu):
        for registered in registration["capture_roster"]:
            try:
                entry = _load_registered_capture(registered, model_factory)

            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                entry = {**registered, "status": "technical_failure", "reason": reason}
            entries.append(entry)

    valid = sum(entry["status"] == "compatible_loaded" for entry in entries)

    status = "complete" if valid == len(STATES) else "technical_failure"
    result: Record = dict(measurement_schema=SCHEMA, status=status)
    result["registration_sha256"] = cd.file_sha256(registration_path)
    result["current_source_sha256"] = registration["current_source_sha256"]
    result["environment_identity"] = environment_identity()

    result["capture_roster"] = registration["capture_roster"]
    result.update(expected=len(STATES), attempted=len(entries), valid=valid)
    result.update(
        technical_failure=len(entries) - valid, not_attempted=len(STATES) - len(entries)
    )

    result.update(entries=entries, device="cpu", hvp_run=False, gradient_run=False)
    result.update(training_run=False, pretrained_requested=False)

    return result


def _probe_plan(reference: Record | None) -> dict[Pair, BlockDraws] | None:
    """Restore the ordered random requests recorded by the primary run."""
    if reference is None:
        return None

    layout: dict[Pair, BlockDraws] = {}
    for row in reference["probe_layout"]:
        left, right = row["pair"]
        if (left, right) in layout:
            raise ValueError(f"Duplicate probe block: {left}, {right}")

        layout[left, right] = BlockDraws(
            torch.device(row["device"]), row["width"], row["count"], row["batch"]
        )
    return layout


def _draws(cur: ParamCurvature) -> list[Record]:
    """Keep the shape of each random request alongside its block identity."""
    if cur.probe_layout is None:
        raise ValueError("Missing block probe diagnostics")
    rows = []

    for pair, draw in cur.probe_layout().items():
        row = dict(pair=list(pair), device=str(draw.device), width=draw.width)
        rows.append(dict(row, count=draw.count, batch=draw.batch))
    return rows


def _check_coupling(reference: Record, current: dict[Pair, float]) -> None:
    """Stop before ranking if the repeated probes disagree with the original scores."""
    for row, (pair, score) in zip(reference["coupling"], current.items(), strict=True):
        expected = row["value"]
        if tuple(row["pair"]) != pair or not math.isfinite(expected):
            raise ValueError(f"Invalid reference coupling for {pair}")

        if not abs(score - expected) <= 1e-6 + 1e-4 * expected:
            raise ValueError(f"Coupling probe drift for {pair}: {score} vs {expected}")


def _select_pairs(
    cur: ParamCurvature, overlay: ov.CoupleFacOverlay,
    pair_rule: ov.PairRule,
    reference: Record | None,
) -> tuple[dict[Pair, float], list[Pair], Record]:
    """Draw one block estimate and select pairs by coupling or squared mass."""

    if pair_rule == "coupling":
        coupling = cur.coupling()
        return coupling, overlay.select(coupling, _PROTOCOL["tau"]), {}

    if pair_rule != "mass":
        raise ValueError("unknown pair rule")
    if cur.block_report is None:
        raise ValueError("mass selection requires raw block estimates")

    profile = cur.block_report()
    if reference is not None:
        _check_coupling(reference, profile.coupling)

    selected = overlay.select_mass(profile.offdiag_sq)
    sep = phi_sep(profile.diag_frob)
    saved.require_finite(profile.phi, sep, *profile.diag_frob.values())

    masses = [dict(pair=list(k), value=v) for k, v in profile.offdiag_sq.items()]

    extra: Record = dict(
        pair_rule=pair_rule, diag_frob=profile.diag_frob, offdiag_sq=masses
    )
    extra.update(phi=profile.phi, phi_sep=sep, margin=sep - profile.phi)

    return profile.coupling, selected, extra


def _geometry(
    model: Any,
    payload: Record,
    protocol: Any,
    name: str,

    *,
    pair_rule: ov.PairRule = "coupling",
    reference: Record | None = None,
) -> tuple[ParamCurvature, Record, Record]:
    """Construct the shared basis, three corrections and diagnostics for one draw.

    The saved training protocol identifies the state. Pair selection and the
    solve use the fixed settings of this measurement.
    """

    device = next(model.parameters()).device
    coupling_seed, basis_seed = (
        int(payload["seed"]) + offset for offset in DRAWSETS[name]
    )

    coupling_rng = torch.Generator(device=device).manual_seed(coupling_seed)
    probes = _PROTOCOL["coupling_n_probes_online"]

    cur, checks = cd.replay_curvature(
        model, payload, n_probes=probes, generator=coupling_rng,
        probe_layout=_probe_plan(reference),
    )

    d0 = payload["d0"].to(device)
    hd0 = cur.hvp(d0)

    ranges = {
        row["group"]: slice(row["start"], row["stop"]) for row in payload["layout"]
    }
    damping = _PROTOCOL["damping"]
    split = split_residual(cur.flat_grad, d0, hd0, cur.hvp, ranges, damping)

    coupling, selected, geometry = _select_pairs(cur, _OVERLAY, pair_rule, reference)
    saved.require_finite(*coupling.values())

    basis_rng = torch.Generator(device=device).manual_seed(basis_seed)
    subspace = _OVERLAY.build(d0, cur.hvp, ranges, selected, generator=basis_rng)
    solved = corrections(split, subspace, _OVERLAY, d0, hd0, cur.flat_grad)

    resolution = split["hvp_residual_resolution"]
    coverage = action_coverage(
        subspace, split["off"], resolution=resolution, rtol=TOLERANCES.grad_rtol
    )
    seeds = {"coupling": coupling_seed, "basis": basis_seed}

    geometry.update(drawset=name, seeds=seeds, replay_checks=checks)
    geometry.update(split_checks=split["checks"], source_checks=split["source_checks"])

    geometry["hvp_residual_resolution"] = resolution

    geometry["residual_norms"] = {arm: float(split[arm].norm()) for arm in ARMS}
    geometry["projected_residual_norms"] = {
        arm: float(subspace.project(split[arm]).norm()) if subspace else 0.0
        for arm in ARMS
    }

    geometry.update(coverage=coverage, selected_pairs=[list(pair) for pair in selected])
    geometry["coupling"] = [
        dict(pair=list(pair), value=value) for pair, value in coupling.items()
    ]

    geometry["correction_additivity"] = solved["additivity"]
    geometry["correction_norms"] = {
        arm: float(solved[arm]["delta"].norm()) for arm in ARMS
    }
    geometry["off_rest_dot"] = solved["off_rest_dot"]

    bundle = {"split": split, "subspace": subspace, "solved": solved, "hd0": hd0}
    return cur, bundle, geometry


def _result_counts(result: Record) -> None:
    """Aggregate counts across both draws, which share the same training states."""
    draws = result["drawsets"].values()
    for draw in draws:
        _measurement_counts(draw["measurements"])
    statuses = [draw["status"] for draw in draws]

    result["drawset_counts"] = _outcomes(statuses, "complete")

    for field in _COUNT_FIELDS.values():
        result[field] = {}
        for arm in ARMS:
            counts = [draw["measurements"][field][arm] for draw in draws]
            result[field][arm] = {key: sum(c[key] for c in counts) for key in counts[0]}

    result["count_semantics"] = (
        "unresolved is a subset of valid, not an additional outcome; steps/draws are not independent training seeds"
    )


def _write_result(path: Path, result: Record) -> None:
    """Write strict JSON and retain the paths of any non-finite scalar diagnostics."""
    problems: list[str] = []

    def clean(value: Any, field: str) -> Any:
        """Record each non-finite scalar as missing using JSON null."""
        if isinstance(value, float) and not math.isfinite(value):
            problems.append(f"{field}: nonfinite {value}")
            return None

        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = clean(item, f"{field}.{key}")

        elif isinstance(value, list):
            for i, item in enumerate(value):
                value[i] = clean(item, f"{field}[{i}]")
        elif isinstance(value, tuple):
            return [clean(item, f"{field}[{i}]") for i, item in enumerate(value)]

        return value

    clean(result, "result")
    if problems:
        result.setdefault("nonfinite_fields", []).extend(problems)
        result["status"] = "technical_failure"

    _result_counts(result)
    cd.write_json(path, result)

    if problems:
        raise cd.InvalidProbe(
            "nonfinite scalar diagnostics retained as null with explicit field reasons"
        )


@dataclass(frozen=True)
class _Request:
    """Inputs shared by registration checks, CPU preflight and state restoration."""

    capture: Path
    registration_path: Path
    phase: str
    thresholds: Path | None

    device: torch.device
    factory: ModelFactory | None


def _measurement_inputs(
    request: _Request, output: Path, protected_root: Path | None
) -> tuple[Record, Record, Record | None]:
    """Resolve the requested state and protect every input before creating output."""

    capture, registration_path = request.capture, request.registration_path
    phase, thresholds = request.phase, request.thresholds
    calibrated = thresholds is not None

    if phase not in ("smoke", "final") or (phase == "final") != calibrated:
        raise ValueError(
            "final requires frozen thresholds; smoke must calibrate its own"
        )

    registration = json.loads(registration_path.read_text())
    if not validate_registration(registration, cd.source_hashes()["sha256"]):
        raise cd.InvalidProbe(
            "registered current source/config/environment differs from installed source"
        )

    if phase == "smoke" and registration["registration_phase"] != "smoke":
        raise cd.InvalidProbe("smoke requires a smoke registration")

    fixed = (
        _final_thresholds(registration, thresholds) if thresholds is not None else None
    )
    inputs = [Path(row["capture_path"]) for row in registration["capture_roster"]]
    requested = capture.resolve()

    for registered in registration["capture_roster"]:
        if Path(registered["capture_path"]).resolve() == requested:
            break
    else:
        raise cd.InvalidProbe("requested capture path is not registered")

    if phase == "smoke" and (registered["seed"], registered["step"]) != SMOKE_STATE:
        raise cd.InvalidProbe(
            f"technical smoke requires seed {SMOKE_STATE[0]} step {SMOKE_STATE[1]}"
        )

    inputs.extend([capture, registration_path])

    if thresholds is not None:
        inputs.append(thresholds)
        inputs.extend(
            Path(item["path"]) for item in registration["smoke_calibration"].values()
        )

    guard_output(output, inputs, protected_root=protected_root)
    return registration, registered, fixed


def _start_result(
    run: cd.ArtifactDirectory, request: _Request, registration: Fields, entry: Fields
) -> Record:
    """Persist the requested state and complete candidate roster before loading."""

    seed, step = entry["seed"], entry["step"]
    phase = registration["registration_phase"]

    identity: Record = dict(
        measurement_schema=SCHEMA, phase=phase, seed=seed, step=step
    )

    identity["requested_capture"] = str(request.capture.resolve())
    identity["capture_sha256"] = entry["capture_sha256"]
    identity["current_source_sha256"] = registration["current_source_sha256"]
    identity["registration"] = {**_artifact(request.registration_path), "phase": phase}

    result = {**identity, "status": "running"}
    result["historical_source_sha256"] = entry["historical_source_sha256"]
    result.update(historical_probe_replay=False, d0_recomputed=False)
    result.update(device=str(request.device), dtype=None, runtime_flags=None)

    result.update(
        environment=environment_block(), environment_identity=environment_identity()
    )
    result.update(capture_status="not_attempted", technical_validation="not_run")

    result["loading_preflight"] = {"status": "not_attempted", "expected": len(STATES)}
    result["drawsets"] = {}

    for name, offsets in DRAWSETS.items():
        seeds = {"coupling": seed + offsets[0], "basis": seed + offsets[1]}

        draw = dict(drawset=name, status="not_attempted", seed=seed, step=step)
        draw.update(seeds=seeds, measurements=_empty_measurements())
        result["drawsets"][name] = draw

    _write_result(run.path / "results.json", result)
    run.status["measurement_identity"] = identity
    run.flush()
    return result


def _preflight(
    run: cd.ArtifactDirectory, result: Record, registration: Fields, request: _Request
) -> None:
    """Load every state for calibration; final runs reuse the frozen evidence."""

    if result["phase"] == "final":
        evidence = registration["smoke_calibration"]["smoke_results"]

        result["loading_preflight"] = {
            "status": "bound_to_frozen_smoke",
            "smoke_results": evidence,
        }
        return

    with run.stage("all_nine_cpu_loading_preflight"):
        report = load_preflight(
            request.registration_path, model_factory=request.factory
        )
        result["loading_preflight"] = report

        cd.write_json(run.path / "loading_preflight.json", report)
        _write_result(run.path / "results.json", result)

        if report["status"] != "complete":
            raise cd.InvalidProbe(
                "all-nine CPU loading/compatibility preflight failed before any HVP"
            )


@dataclass(frozen=True)
class _RestoredState:
    """One restored model, its fixed batch and a loss function isolated from RNG drift."""

    model: Any
    protocol: Exp7Config
    payload: Record
    params: list[nn.Parameter]

    d0: Tensor
    x: Tensor
    y: Tensor
    loss_at: LossAt

    @classmethod
    def load(cls, request: _Request, registered: Fields) -> _RestoredState:
        """Validate the training settings and reuse the step vector from the capture."""

        device = request.device
        payload = _registered_payload(request.capture, registered)
        if payload["d0"].dtype != torch.float32:
            raise cd.InvalidProbe("saved direction is not float32")

        protocol = saved.config_from_payload(payload)
        for field, expected in _PROTOCOL.items():
            if getattr(protocol, field) != expected:
                raise cd.InvalidProbe(f"saved protocol differs: {field}")

        model, protocol = saved.diagnostic_model(payload, device, request.factory)
        params = group_major_params(model)
        d0 = payload["d0"].to(device)

        if (
            d0.numel() != sum(p.numel() for p in params)
            or d0.shape != payload["g0"].shape
        ):
            raise cd.InvalidProbe("stored direction does not match parameter layout")

        x, y = payload["x"].to(device), payload["y"].to(device)
        raw_loss = trial_loss(model, nn.CrossEntropyLoss(), params, 1.0)(x, y)

        def loss_at(direction: Tensor) -> float:
            """Start each trial with the captured random streams and backend flags."""
            with cd.isolated_execution(payload["runtime"], device=device):
                return raw_loss(direction)

        return cls(model, protocol, payload, params, d0, x, y, loss_at)

    def flat_reference(self) -> tuple[float, Tensor, Tensor]:
        """Differentiate a flat displacement and release its graph before replay."""
        forward = trial_forward(self.model, self.params, 1.0)
        loss, grad, hvp = cd.displacement_curvature(
            forward, nn.CrossEntropyLoss(), self.x, self.y, torch.zeros_like(self.d0)
        )

        return loss, grad, hvp(self.d0)


def _save_factors(
    root: Path, result: Fields, geometry: Record, bundle: Fields, d0: Tensor
) -> None:
    """Save the sparse basis and reduced spectrum with the exact draw identity."""

    keys = ("measurement_schema", "capture_sha256", "current_source_sha256")
    metadata = {key: result[key] for key in keys}
    metadata["registration_sha256"] = result["registration"]["sha256"]

    metadata.update(
        {key: geometry[key] for key in ("seed", "step", "drawset", "seeds")}
    )

    factor_file = root / f"factored_{geometry['drawset']}.pt"
    subspace = bundle["subspace"]
    space = subspace if subspace is not None else cd._empty_subspace(d0)
    cd.save_tensors(factor_file, {**metadata, "subspace": cd._subspace_payload(space)})

    geometry["factored_geometry"] = {
        **metadata,
        "filename": factor_file.name,
        "sha256": cd.file_sha256(factor_file),
    }


def _repeatability(measurements: Fields) -> float:
    """Bound the spread across repetitions, reverse order and both baseline steps."""
    spreads = []

    for arm in measurements["arms"].values():
        for row in arm.values():
            repeats = row["loss_repeats"]
            spreads.append(max(repeats) - min(repeats))

            if "reverse_order_loss" in row:
                spreads.append(abs(row["reverse_order_loss"] - repeats[0]))

    for key in ("theta", "d0"):
        values = measurements["baselines"][key]
        spreads.append(max(values) - min(values))
    return max(spreads, default=0.0)


def _measure_draw(
    root: Path, result: Record, state: _RestoredState, name: str, floor: float
) -> float:
    """Verify independent derivatives before measuring candidates on one graph."""

    path = root / "results.json"
    flat_loss, flat_g, flat_hd0 = state.flat_reference()
    cur, bundle, geometry = _geometry(state.model, state.payload, state.protocol, name)
    pending = result["drawsets"][name]["measurements"]

    geometry.update(
        status="running", seed=result["seed"], step=result["step"], measurements=pending
    )
    result["drawsets"][name] = geometry
    _save_factors(root, result, geometry, bundle, state.d0)

    grad_limits = dict(rtol=TOLERANCES.grad_rtol, atol=TOLERANCES.atol)
    hvp_limits = dict(rtol=TOLERANCES.hvp_rtol, atol=TOLERANCES.atol)
    grad_check = cd.agreement(flat_g, cur.flat_grad, **grad_limits)
    hvp_check = cd.agreement(flat_hd0, bundle["hd0"], **hvp_limits)
    loss_check = cd.agreement(flat_loss, cur.loss, **grad_limits)

    checks = {"loss": loss_check, "gradient": grad_check, "hvp_d0": hvp_check}
    geometry["independent_flat_ad"] = checks
    _write_result(path, result)
    if not all(check["passed"] for check in checks.values()):
        raise cd.InvalidProbe("independent flat-AD loss/gradient/HVP mismatch")

    settings: Record = dict(floor=floor, reverse_order_check=result["phase"] == "smoke")

    hd0, solved = bundle["hd0"], bundle["solved"]
    measurements = measure_candidates(
        state.d0, cur.flat_grad, hd0, cur.hvp, solved, state.loss_at, **settings
    )

    geometry["measurements"] = measurements
    _write_result(path, result)

    if any(counts["technical_failure"] for counts in measurements["counts"].values()):
        raise cd.InvalidProbe(
            "candidate technical failures retained; measurement stopped"
        )

    spread = _repeatability(measurements)
    geometry["status"] = "complete"
    _write_result(path, result)
    return spread


def _calibrate(result: Fields, registration: Fields, spread: float) -> Record:
    """Set the reporting floor to ten times the observed spread, at least 10⁻⁴."""
    registration_sha = result["registration"]["sha256"]

    fixed = _calibration_identity(registration, registration_sha)
    fixed.update(
        capture_sha256=result["capture_sha256"],
        environment_identity=environment_identity(),
    )

    fixed.update(
        gain_floor=max(1e-4, 10 * spread), same_candidate_repeatability_spread=spread
    )

    _validate_thresholds(fixed, registration, registration_sha)
    return fixed


def _finish(
    run: cd.ArtifactDirectory, result: Record, state: _RestoredState, fixed: Fields
) -> None:
    """Apply the common floor and check that trials left parameters and buffers intact."""

    floor = fixed["gain_floor"]

    for geometry in result["drawsets"].values():
        for arm in geometry["measurements"]["arms"].values():
            for row in arm.values():
                if row["raw_status"] == "finite":
                    row["interpretation"] = _preference(-row["raw_delta_loss"], floor)

                if row["applied_status"] == "finite":
                    row["applied_interpretation"] = _preference(
                        row["applied_gain"], floor
                    )

    stored = state.payload["state_dict"]
    preserved = all(
        torch.equal(value.detach().cpu(), stored[key])
        for key, value in state.model.state_dict().items()
    )

    result["state_preservation_check"] = {"passed": preserved}
    if not preserved:
        raise cd.InvalidProbe("measurement mutated restored model state")

    result.update(thresholds=fixed, status="complete")
    result["technical_validation"] = "measured_requires_external_smoke_or_result_review"

    result["resources"] = {
        "elapsed_seconds": time.monotonic() - run.start,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }

    _write_result(run.path / "results.json", result)


def _record_failure(path: Path, result: Record, error: Exception) -> None:
    """Distinguish a failed draw from those blocked before they could start."""
    result["status"] = "technical_failure"
    result["technical_error"] = f"{type(error).__name__}: {error}"
    if result["capture_status"] == "running":
        result["capture_status"] = "technical_failure"

    for draw in result["drawsets"].values():
        if draw["status"] == "running":
            draw.update(status="technical_failure", technical_error=str(error))
        elif draw["status"] == "not_attempted":
            draw["not_run_reason"] = "blocked_by_prior_technical_failure"

    _write_result(path, result)


def measure_capture(
    capture: Path,
    output: Path,
    registration_path: Path,

    *,
    device: torch.device,
    phase: str,

    thresholds: Path | None = None,
    model_factory: ModelFactory | None = None,
    protected_root: Path | None = None,
) -> Record:
    """Measure one registered state, keeping calibration and final results separate."""

    request = _Request(
        capture, registration_path, phase, thresholds, device, model_factory
    )

    registration, registered, fixed = _measurement_inputs(
        request, output, protected_root
    )
    kind = f"residual_ablation_v{SCHEMA}_{phase}"
    path = output / "results.json"

    with (
        cd.ArtifactDirectory(output, kind=kind) as run,
        cd.isolated_execution(cd.execution_state(device), device=device),
    ):
        result = _start_result(run, request, registration, registered)

        try:
            _preflight(run, result, registration, request)
            with run.stage("load_and_validate"):
                result["capture_status"] = "running"
                _write_result(path, result)

                state = _RestoredState.load(request, registered)
                flags = state.payload["runtime"]["backend"]

                result.update(
                    dtype=str(state.d0.dtype),
                    runtime_flags=flags,
                    capture_status="complete",
                )

                _write_result(path, result)

            floor = fixed["gain_floor"] if fixed else TOLERANCES.gain_floor
            spreads = []
            for name in DRAWSETS:
                result["drawsets"][name]["status"] = "running"
                _write_result(path, result)

                with (
                    run.stage(f"geometry_and_measure_{name}"),
                    cd.isolated_execution(state.payload["runtime"], device=device),
                ):
                    spreads.append(_measure_draw(run.path, result, state, name, floor))

            spread = max(spreads, default=0.0)
            if fixed is None:
                fixed = _calibrate(result, registration, spread)

                cd.write_json(run.path / "thresholds.json", fixed)
            elif spread > fixed["gain_floor"] / 10:
                raise cd.InvalidProbe(
                    "final same-candidate repeatability exceeds frozen gain floor"
                )

            _finish(run, result, state, fixed)
            return result
        except Exception as error:
            _record_failure(path, result, error)
            raise


def reject_legacy_summary(root: Path) -> None:
    """Prevent a pilot summary from silently dropping residual measurements."""
    for path in root.rglob("status.json"):
        kind = json.loads(path.read_text()).get("kind", "")

        if kind.startswith("residual_ablation_v"):
            raise cd.InvalidProbe(
                "Summarise the pilot and residual ablation records separately"
            )
