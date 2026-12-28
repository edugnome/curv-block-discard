"""Compare a K-FAC step with corrections at a fixed model and minibatch.

Only the K-FAC step changes the training trajectory. The diagnostic copy
repeats the forward pass at the saved state and holds one curvature graph at a time.
"""

from __future__ import annotations

import json
import math
import os
import resource
import time

# isort: split

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from off_block_hessian.corrections.overlay import CoupleFacOverlay, OverlaySubspace

# isort: split

from off_block_hessian.corrections.safeguard import (
    LossAt,
    TrustRegionSafeguard,
    model_value,
)

# isort: split

from off_block_hessian.hessian.memory import run_peak_allocated
from off_block_hessian.hessian.param_space import (
    ParamBlockEstimator as ParamBlockEstimator,
)
from off_block_hessian.hessian.param_space import ParamCurvature

from . import capture as states
from . import runtime
from .config import Exp7Config, Exp11Config
from .frozen_branches import BranchTape, branch_intervention, record_branches
from .param_ops import group_major_params, trial_forward, trial_loss

# isort: split

from .provenance import config_to_dict, environment_block
from .runtime import ArtifactDirectory, InvalidProbe, Record, cpu_copy
from .training import Trainer
from .utils import set_seed

SCHEMA = runtime.SCHEMA
PHASE = states.PHASE
SCALE_GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
RAY_GRID = tuple(Exp11Config().t_grid)

BudgetExceeded = runtime.BudgetExceeded
execution_state = runtime.execution_state
isolated_execution = runtime.isolated_execution
write_json = runtime.write_json
save_tensors = runtime.save_tensors

file_sha256 = runtime.file_sha256
tensor_sha256 = runtime.tensor_sha256
tree_hash = runtime.tree_hash
source_hashes = runtime.source_hashes

build_capture_hook = states.build_capture_hook
write_capture = states.write_capture
load_capture = states.load_capture
restore_model = states.restore_model
parameter_layout = states.parameter_layout

replay_curvature = states.replay_curvature
agreement = states.agreement
_finite = states.require_finite
_BufferedModel = states.BufferedModel
_config_from_payload = states.config_from_payload

Tolerances = states.Tolerances
_DEFAULT_TOLERANCES = states.DEFAULT_TOLERANCES
Forward = Callable[[Tensor, Tensor], Tensor]
Coordinates = dict[str, Tensor]


def reference_capture(
    capture: Path,
    output: Path,

    *,
    device: torch.device,
    model_factory: states.ModelFactory | None = None,
    tolerances: Tolerances = _DEFAULT_TOLERANCES,
) -> Record:
    """Check loss and gradient while retaining the recorded K-FAC direction.

    If the measurement code differs, report the source mismatch separately.
    """

    run = ArtifactDirectory(output, kind="retained_state_reference")
    with run, isolated_execution(execution_state(device), device=device):
        with run.stage("retained_reference"):
            payload, manifest = load_capture(capture)

            source = manifest["provenance"].get("source")
            current = source_hashes()["sha256"]
            match = source["sha256"] == current if source is not None else None

            model, _ = states.diagnostic_model(payload, device, model_factory)
            d0 = payload["d0"].to(device)
            _finite(d0)
            if d0.shape != payload["g0"].shape:
                raise InvalidProbe("stored direction/gradient shape mismatch")

            generator = torch.Generator(device=device).manual_seed(0)
            cur, checks = replay_curvature(
                model, payload, n_probes=1, generator=generator, tolerances=tolerances
            )

            result: Record = dict(
                schema=SCHEMA, scope="retained_state_loss_gradient_with_stored_d0"
            )
            result.update(historical_probe_replay=False, d0_recomputed=False)

            result.update(
                source_fingerprint_match=match, capture_sha256=manifest["sha256"]
            )
            result.update(seed=payload["seed"], step=payload["step"])

            result.update(
                device=str(device), dtype=str(d0.dtype), checks=checks, loss=cur.loss
            )
            result["stored_d0_norm"] = float(d0.norm())
            result["gradient_dot_stored_d0"] = float(cur.flat_grad @ d0)

            result["environment"] = environment_block()
            del cur

            write_json(run.path / "results.json", result)
            return result


def displacement_curvature(
    forward: Forward, loss_fn: nn.Module, x: Tensor, y: Tensor, displacement: Tensor
) -> tuple[float, Tensor, Callable[[Tensor], Tensor]]:
    """Differentiate a flat displacement, leaving the model parameters untouched."""

    point = displacement.detach().clone().requires_grad_(True)
    loss = loss_fn(forward(point, x), y)
    grad = torch.autograd.grad(loss, point, create_graph=True)[0]

    def hvp(vector: Tensor) -> Tensor:
        """Apply the displacement Hessian, including a zero product for affine losses."""
        if not grad.requires_grad:
            return torch.zeros_like(point)

        result = torch.autograd.grad(
            grad, point, grad_outputs=vector, retain_graph=True, allow_unused=True
        )[0]
        return torch.zeros_like(point) if result is None else result.detach()

    return float(loss.detach()), grad.detach(), hvp


def reduce_original(
    grad: Tensor, d0: Tensor, hd0: Tensor, subspace: OverlaySubspace, *, damping: float
) -> Record:
    """Project the quadratic model at the captured state into the correction space."""

    base = dict(g_d0=float(grad.dot(d0)), d0_h_d0=float(d0.dot(hd0)))
    base.update(norm_d0_sq=float(d0.dot(d0)), damping=damping)
    base["m0"] = model_value(grad, d0, hd0, damping=damping)

    projected = {"u_g": subspace.project(grad).detach()}
    projected["u_hd0"] = subspace.project(hd0).detach()
    projected["u_d0"] = subspace.project(d0).detach()
    return dict(base, **projected, h=subspace.reduced.detach())


def original_model_values(
    reduced: Record, c: Tensor, *, norm_sq: float, damped_model: float | None = None
) -> dict[str, float]:
    """Separate curvature and damping at the original state.

    A supplied full value comes from a separate Hessian evaluation, so its
    difference from the reduced value can reflect both replay and rounding error.
    """

    correction = float(
        (reduced["u_g"] + reduced["u_hd0"]).dot(c) + 0.5 * c.dot(reduced["h"] @ c)
    )
    undamped = reduced["g_d0"] + 0.5 * reduced["d0_h_d0"] + correction
    damping = 0.5 * reduced["damping"] * norm_sq

    if damped_model is None:
        model_delta = correction + 0.5 * reduced["damping"] * (
            norm_sq - reduced["norm_d0_sq"]
        )
        damped_model = reduced["m0"] + model_delta

    values = dict(undamped=undamped, damping=damping, damped=damped_model)
    values["full_minus_reduced"] = damped_model - (undamped + damping)
    return values


def _sf_solve(h: Tensor, residual: Tensor, damping: float) -> Tensor:
    """Solve the damped system with the absolute eigenvalues of the symmetric part."""
    if not residual.numel():
        return residual.clone()

    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (h + h.t()))
    return -(
        eigenvectors @ ((eigenvectors.t() @ residual) / (eigenvalues.abs() + damping))
    )


def refresh_coordinates(
    reduced: Record, endpoint_gradient: Tensor, endpoint_h: Tensor
) -> tuple[Coordinates, dict[str, Coordinates]]:
    """Refresh gradient and curvature separately in the same basis, retaining λd₀."""

    damping = reduced["damping"]
    old_r = reduced["u_g"] + reduced["u_hd0"] + damping * reduced["u_d0"]
    new_r = endpoint_gradient + damping * reduced["u_d0"]

    systems = {"original": {"h": reduced["h"], "residual": old_r}}
    systems["gradient_refresh"] = {"h": reduced["h"], "residual": new_r}
    systems["curvature_refresh"] = {"h": endpoint_h, "residual": old_r}
    systems["both_refresh"] = {"h": endpoint_h, "residual": new_r}

    return {
        name: _sf_solve(system["h"], system["residual"], damping)
        for name, system in systems.items()
    }, systems


def add_controls(
    coordinates: Coordinates, subspace: OverlaySubspace
) -> tuple[Coordinates, dict[str, dict[str, str]]]:
    """Scale the original correction and match each pair to the smaller lifted norm."""

    candidates = dict(coordinates)
    original = coordinates["original"]
    for i, alpha in enumerate(SCALE_GRID):
        candidates[f"scale_{i}"] = alpha * original

    pairs = {}
    norm0 = float(subspace.lift(original).norm())
    for name, c in coordinates.items():
        if name == "original":
            continue

        norm1 = float(subspace.lift(c).norm())
        target = min(norm0, norm1)
        left, right = f"matched_{name}_original", f"matched_{name}_refreshed"
        candidates[left] = original * (target / norm0 if norm0 else 0.0)
        candidates[right] = c * (target / norm1 if norm1 else 0.0)

        pairs[name] = {"original": left, "refreshed": right}
    return candidates, pairs


def preference(gain: float, floor: float) -> str:
    """Report a tie when the measured gain lies within the noise floor."""
    _finite(gain)
    return "tie" if abs(gain) <= floor else ("correction" if gain > 0 else "base")


def _gates(
    norm: float, norm0: float, delta: float, loss: float, loss0: float, tr_ratio: float
) -> Record:
    """Evaluate every safeguard and report the first rejection in production order."""

    gates: Record = {
        "ratio": norm <= tr_ratio * norm0,
        "model": delta <= TrustRegionSafeguard().tol,
        "loss": loss <= loss0,
    }

    gates["accepted"] = all(gates.values())
    gates["rejected_by"] = next(
        (key for key in ("ratio", "model", "loss") if not gates[key]), None
    )
    return gates


def _control_family(name: str) -> str:
    """Find the system used by a scaled or norm-matched correction."""
    if name.startswith("scale_"):
        return "original"
    if not name.startswith("matched_"):
        return name

    if name.endswith("_original"):
        return "original"
    if name.endswith("_refreshed"):
        return name[len("matched_") : -len("_refreshed")]
    return name


def measure_candidates(
    d0: Tensor,
    subspace: OverlaySubspace,
    candidates: Coordinates,
    reduced: Record,

    systems: dict[str, Coordinates],
    loss_at: LossAt,
    *,
    tr_ratio: float,
    gain_floor: float,

    correction_relative_floor: float = 1e-3,
    original_models: Mapping[str, float] | None = None,
    original_model_baseline: float | None = None,
) -> Record:
    """Measure every candidate even if its norm alone would cause rejection.

    Full Hessian values must share their replayed baseline. When they are absent,
    use the reduced model from the initial pass for the comparison.
    """

    if (original_models is None) != (original_model_baseline is None):
        raise ValueError(
            "original_models and their same-replay baseline are required together"
        )

    baseline = (
        reduced["m0"] if original_model_baseline is None else original_model_baseline
    )
    _finite(baseline)

    loss0 = loss_at(d0)
    norm0 = float(d0.norm())

    source = (
        "anchored_reduced_only"
        if original_models is None
        else "replayed_model_value_H0"
    )

    rows = {}
    for name, c in candidates.items():
        delta = subspace.lift(c)
        direction = d0 + delta
        norm, correction_norm = float(direction.norm()), float(delta.norm())

        full = None if original_models is None else original_models[name]
        values = original_model_values(
            reduced, c, norm_sq=float(direction.dot(direction)), damped_model=full
        )

        loss = loss_at(direction)
        _finite(loss0, loss, norm, correction_norm, *values.values())
        gain = loss0 - loss
        model_delta = values["damped"] - baseline

        evaluation: Record = dict(source=source, tensor_dtype=str(d0.dtype))
        evaluation.update(baseline=baseline, model_delta=model_delta)
        row: Record = dict(loss=loss, loss_d0=loss0, actual_gain=gain)
        row.update(preference=preference(gain, gain_floor), step_norm=norm)
        row["correction_norm"] = correction_norm

        row["near_zero_correction"] = (
            correction_norm < correction_relative_floor * norm0 or correction_norm == 0
        )
        row.update(model=values, model_evaluation=evaluation)
        row["original_gates"] = _gates(norm, norm0, model_delta, loss, loss0, tr_ratio)

        rows[name] = row
        system = systems.get(_control_family(name))
        if system is None:
            row["updated_gates"] = {"status": "not_applicable"}
            continue

        updated_delta = float(
            system["residual"].dot(c)
            + 0.5 * c.dot(system["h"] @ c)
            + 0.5 * reduced["damping"] * delta.dot(delta)
        )

        row["updated_model_delta"] = updated_delta
        row["updated_gates"] = _gates(norm, norm0, updated_delta, loss, loss0, tr_ratio)
    return rows


def comparison_decomposition(
    reduced: Record,
    c: Tensor,
    d0: Tensor,
    delta: Tensor,

    *,
    loss_d0: float,
    loss_d1: float,

    endpoint_slope: float,
    gain_floor: float,
) -> Record:
    """Separate gradient transport error, finite-step remainder and damping.

    Positive gains favour the correction and use the sign of a loss reduction.
    Errors compare loss changes, defined as displaced loss minus base loss.
    """

    predicted_slope = float((reduced["u_g"] + reduced["u_hd0"]).dot(c))
    quadratic = 0.5 * float(c.dot(reduced["h"] @ c))
    model_difference = predicted_slope + quadratic
    actual_difference = loss_d1 - loss_d0

    damping_difference = (
        0.5
        * reduced["damping"]
        * float((d0 + delta).square().sum() - d0.square().sum())
    )

    transport = endpoint_slope - predicted_slope
    remainder = actual_difference - endpoint_slope - quadratic
    actual_gain, model_gain = -actual_difference, -model_difference
    damped_gain = model_gain - damping_difference

    record: Record = dict(actual_gain=actual_gain, undamped_gain=model_gain)
    record.update(damping_gain=-damping_difference, damped_gain=damped_gain)

    penalty_slope = reduced["damping"] * float(d0.dot(delta))
    record["predicted_endpoint_slope"] = predicted_slope
    record["predicted_endpoint_slope_damped"] = predicted_slope + penalty_slope

    record["endpoint_slope"] = endpoint_slope
    record.update(transport_error=transport, finite_step_remainder=remainder)
    record["actual_minus_undamped_model"] = actual_difference - model_difference

    actual = preference(actual_gain, gain_floor)
    damped = preference(damped_gain, gain_floor)
    record.update(actual_preference=actual, damped_preference=damped)
    record["undamped_preference"] = preference(model_gain, gain_floor)

    record["ranking_error"] = None if "tie" in (actual, damped) else actual != damped
    return record


def _requested_states(folder: Path, status: Record) -> list[Record]:
    """List requested seed and step pairs even if input validation failed."""
    path = folder / "provenance.json"
    requested = (
        json.loads(path.read_text()) if path.exists() else status.get("requested", {})
    )

    defaults = dict(
        capture_root=str(folder.resolve()),
        capture_status="not_run",
        probe_status="not_run",
    )

    return [
        dict(defaults, seed=seed, step=step)
        for seed in requested.get("seeds", [])
        for step in requested.get("steps", [])
    ]


def summarize(input_root: Path) -> Record:
    """Match probe results to captures by digest and keep failed or missing states."""
    captures: list[Record] = []
    probes: list[Record] = []
    capture_runs: list[Record] = []
    expected: list[Record] = []

    statuses = []
    for path in sorted(Path(input_root).rglob("status.json")):
        status = json.loads(path.read_text())
        statuses.append(status["status"])
        folder = path.parent

        row: Record = dict(
            path=str(folder.resolve()),
            status=status["status"],
            error=status.get("error"),
        )

        if status["kind"] == "capture":
            capture_runs.append(row)
            expected.extend(_requested_states(folder, status))

        elif status["kind"] == "frozen_state":
            file = folder / "manifest.json"
            manifest = json.loads(file.read_text()) if file.exists() else {}

            row.update(seed=manifest.get("seed"), step=manifest.get("step"))
            row.update(sha256=manifest.get("sha256"), probe_status="not_run")
            captures.append(row)

        elif status["kind"] == "probe":
            file = folder / "results.json"
            row["result"] = json.loads(file.read_text()) if file.exists() else {}
            probes.append(row)

    by_digest: dict[str, list[str]] = {}
    for probe in probes:
        digest = probe["result"].get("capture_sha256")
        if digest is not None:
            by_digest.setdefault(digest, []).append(probe["status"])

    by_path = {}
    for row in captures:
        if row["sha256"] in by_digest:
            row["probe_status"] = by_digest[row["sha256"]]
        by_path[Path(row["path"])] = row

    for state in expected:
        parent = Path(state["capture_root"]) / f"seed_{state['seed']}"
        path = parent / f"step_{state['step']:06d}"

        if path in by_path:
            row = by_path[path]
            state.update(capture_status=row["status"], probe_status=row["probe_status"])

    counts = {
        "captured": sum(c["status"] == "complete" for c in captures),
        "complete_probes": sum(p["status"] == "complete" for p in probes),
    }

    for kind in ("technical_failure", "budget_exhausted"):
        counts[kind] = statuses.count(kind)

    result: Record = dict(
        schema=SCHEMA, created_at=runtime.utc_now(), expected_states=expected
    )

    result.update(
        captures=captures, capture_runs=capture_runs, probes=probes, counts=counts
    )

    result["scientific_conclusion"] = "undetermined"
    result["independent_verification"] = "not_performed_by_this_cli"
    return result


def _subspace_payload(subspace: OverlaySubspace) -> Record:
    """Represent the basis implicitly by its row ranges and sparse factors."""
    columns = [
        {"start": sl.start, "stop": sl.stop, "values": values}
        for sl, values in subspace.columns
    ]

    data: Record = dict(pairs=list(subspace.pairs), dim=subspace.dim, columns=columns)
    data["transform"] = subspace.transform
    data["eigenvalues"] = subspace.eigenvalues
    data["eigenvectors"] = subspace.eigenvectors
    return data


def _subspace_to(subspace: OverlaySubspace, device: torch.device) -> OverlaySubspace:
    """Move only the factors, preserving their arithmetic precision."""
    columns = tuple((sl, values.to(device)) for sl, values in subspace.columns)
    transform = subspace.transform.to(device)
    values = subspace.eigenvalues.to(device)
    vectors = subspace.eigenvectors.to(device)

    return OverlaySubspace(
        subspace.pairs, columns, transform, subspace.dim, values, vectors
    )


def _empty_subspace(d0: Tensor) -> OverlaySubspace:
    """Keep a zero-width block so projection and lifting also work at rank zero."""
    empty = d0.new_empty((0, 0))
    return OverlaySubspace(
        (), ((slice(0, 0), empty),), empty, d0.numel(), d0.new_empty(0), empty
    )


def _proposal_coordinates(
    subspace: OverlaySubspace, residual: Tensor, damping: float
) -> Tensor:
    """Recover the coordinates of the raw proposal in the original precision.

    Project the combined residual and use the damped inverse absolute eigenvalues
    as multipliers to preserve the original float32 rounding of the proposal.
    """

    inv_curvature = 1.0 / (subspace.eigenvalues.abs() + damping)
    return -(
        subspace.eigenvectors
        @ (inv_curvature * (subspace.eigenvectors.t() @ subspace.project(residual)))
    )


def _production_decision(
    probe: _Probe, cur: ParamCurvature, d0: Tensor, raw_d1: Tensor, hd0: Tensor
) -> Record:
    """Record the safeguard decision alongside the original proposal."""

    model, payload, protocol = probe.model, probe.payload, probe.protocol
    device = d0.device

    loss_fn = nn.CrossEntropyLoss()
    raw_loss_at = trial_loss(model, loss_fn, group_major_params(model), 1.0)(
        payload["x"].to(device), payload["y"].to(device)
    )

    def loss_at(d: Tensor) -> float:
        """Use the same random draws for the base and proposed directions."""
        with isolated_execution(payload["runtime"], device=device):
            return raw_loss_at(d)

    options: Record = dict(
        hd0=hd0, tr_ratio=protocol.tr_ratio, damping=protocol.damping
    )

    decision = TrustRegionSafeguard().accept(
        cur.flat_grad, d0, raw_d1, cur.hvp, loss_at=loss_at, **options
    )

    result: Record = dict(accepted=decision.accepted, rejected_by=decision.rejected_by)
    result["raw_proposal_preserved"] = True
    result["applied_candidate"] = "raw_d1" if decision.accepted else "d0"
    result["m0"] = decision.m0

    for field in ("m1", "loss_d0", "loss_d1"):
        value = getattr(decision, field)
        result[field] = value if math.isfinite(value) else None
    return result


def _geometry(probe: _Probe) -> Record:
    """Build the native correction and release its graph before endpoint probes."""
    model, payload = probe.model, probe.payload
    protocol, tolerances = probe.protocol, probe.tolerances

    device = next(model.parameters()).device
    seed = int(payload["seed"])
    seeds = dict(coupling=seed + 100_003, overlay=seed + 200_003, jet=seed + 300_007)

    generator = torch.Generator(device=device).manual_seed(seeds["coupling"])
    n_probes = protocol.coupling_n_probes_online
    cur, checks = replay_curvature(
        model, payload, n_probes=n_probes, generator=generator, tolerances=tolerances
    )

    d0 = payload["d0"].to(device)
    rank, power = protocol.overlay_rank, protocol.overlay_n_power_iter
    overlay = CoupleFacOverlay(
        rank, power, damping=protocol.damping, max_pairs=protocol.overlay_max_pairs
    )

    coupling = cur.coupling()
    _finite(*coupling.values())
    selected = overlay.select(coupling, protocol.tau)

    ranges = {
        row["group"]: slice(row["start"], row["stop"]) for row in payload["layout"]
    }
    generator = torch.Generator(device=device).manual_seed(seeds["overlay"])
    subspace = overlay.build(d0, cur.hvp, ranges, selected, generator=generator)

    if subspace is None:
        subspace = _empty_subspace(d0)

    hd0 = cur.hvp(d0)
    reduced = reduce_original(
        cur.flat_grad, d0, hd0, subspace, damping=protocol.damping
    )

    raw_d1 = overlay.correct(cur.flat_grad, d0, hd0, subspace)
    delta = raw_d1 - d0
    residual = cur.flat_grad + hd0 + protocol.damping * d0
    original_c = _proposal_coordinates(subspace, residual, protocol.damping)
    lifted = subspace.lift(original_c)

    lift_check = agreement(
        lifted, delta, rtol=tolerances.grad_rtol, atol=tolerances.atol
    )
    if not lift_check["passed"] or not torch.equal(d0 + lifted, raw_d1):
        raise InvalidProbe(f"raw proposal/reduced-coordinate mismatch: {lift_check}")

    generator = torch.Generator(device=device).manual_seed(seeds["jet"])
    random_probe = torch.randn(
        d0.shape, device=device, dtype=d0.dtype, generator=generator
    )

    random_probe *= float(d0.norm()) / max(float(random_probe.norm()), 1e-30)
    probes = {"d0": d0, "correction": delta, "random": random_probe}

    reference: Record = dict(loss=cur.loss, gradient=cpu_copy(cur.flat_grad))
    reference["hvps"] = {
        name: cpu_copy(hd0 if name == "d0" else cur.hvp(vector))
        for name, vector in probes.items()
    }

    decision = _production_decision(probe, cur, d0, raw_d1, hd0)
    _finite(d0, raw_d1, delta, hd0, original_c, subspace.eigenvalues)
    geometry: Record = dict(d0=d0, raw_d1=raw_d1.detach(), delta=delta.detach())
    geometry.update(subspace=subspace, reduced=reduced, original_c=original_c)
    geometry.update(replay=checks, reference=reference, probes=probes, seeds=seeds)

    geometry["coupling"] = [
        dict(pair=list(pair), value=v) for pair, v in coupling.items()
    ]
    geometry["selected_pairs"] = [list(pair) for pair in selected]

    geometry.update(production_decision=decision, lift_check=lift_check)
    return geometry


def _projected_hessian(
    hvp: Callable[[Tensor], Tensor], subspace: OverlaySubspace
) -> Tensor:
    """Form the symmetric reduced Hessian one lifted column at a time."""

    k = subspace.transform.shape[1]
    if not k:
        return subspace.transform.new_empty((0, 0))

    eye = torch.eye(k, dtype=subspace.transform.dtype, device=subspace.transform.device)
    reduced = torch.stack(
        [subspace.project(hvp(subspace.lift(eye[:, j]))) for j in range(k)], dim=1
    )
    return 0.5 * (reduced + reduced.t())


def _endpoint_geometry(
    forward: Forward, x: Tensor, y: Tensor, geometry: Record
) -> Record:
    """Evaluate the slope and reduced Hessian at the end of the K-FAC step."""

    loss, grad, hvp = displacement_curvature(
        forward, nn.CrossEntropyLoss(), x, y, geometry["d0"]
    )

    subspace = geometry["subspace"]
    projected_h = _projected_hessian(hvp, subspace)
    _finite(loss, grad, projected_h)

    endpoint = dict(
        loss=loss, gradient=cpu_copy(grad), u_gradient=subspace.project(grad)
    )
    endpoint.update(h=projected_h, slope=float(grad.dot(geometry["delta"])))
    return endpoint


def _original_candidate_models(
    model: Any, state: Record, base: Record, candidates: Coordinates, tol: Tolerances
) -> tuple[dict[str, float], float, Record]:
    """Replay H₀ after releasing the endpoint graph and compare same-pass values.

    Replay tolerances test repeatability; model acceptance uses a separate strict gate.
    """

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(base["seeds"]["coupling"])

    cur, capture_checks = replay_curvature(
        model, state, n_probes=1, generator=generator, tolerances=tol
    )

    d0, subspace = base["d0"], base["subspace"]
    damping = base["reduced"]["damping"]
    hd0 = cur.hvp(d0)
    m0 = model_value(cur.flat_grad, d0, hd0, damping=damping)
    _finite(m0)

    reference = base["reference"]
    first = dict(rtol=tol.grad_rtol, atol=tol.atol)
    second = dict(rtol=tol.hvp_rtol, atol=tol.atol)
    checks: Record = dict(capture_replay=capture_checks)

    checks["loss"] = agreement(cur.loss, reference["loss"], **first)
    checks["gradient"] = agreement(cur.flat_grad, reference["gradient"], **first)
    checks["hvp_d0"] = agreement(hd0, reference["hvps"]["d0"], **second)

    values = {}
    for name, c in candidates.items():
        direction = d0 + subspace.lift(c)
        if torch.equal(direction, d0):
            values[name] = m0

        else:
            values[name] = model_value(
                cur.flat_grad, direction, cur.hvp(direction), damping=damping
            )
        _finite(values[name])

    for name, initial, replayed in (
        ("m0", base["reduced"]["m0"], m0),
        ("m1", base["production_decision"]["m1"], values["original"]),
    ):
        check: Record = dict(initial=initial, replayed=replayed)

        if initial is None:
            check.update(difference=None, status="not_evaluated_in_initial_decision")
        else:
            check["difference"] = replayed - initial
            check.update(agreement(replayed, initial, **second))

        checks[name] = check

    checks["passed"] = all(
        checks[key]["passed"] for key in ("loss", "gradient", "hvp_d0", "m0")
    ) and checks["m1"].get("passed", True)

    if not checks["passed"]:
        raise InvalidProbe(f"replayed H0 numerical repeatability mismatch: {checks}")
    return values, m0, checks


def _jet(
    forward: Forward, x: Tensor, y: Tensor, geometry: Record, tolerances: Tolerances
) -> tuple[Record, Record]:
    """Compare loss, gradient and prescribed Hessian products at zero displacement."""

    loss, grad, hvp = displacement_curvature(
        forward, nn.CrossEntropyLoss(), x, y, torch.zeros_like(geometry["d0"])
    )

    reference = geometry["reference"]
    first = dict(rtol=tolerances.grad_rtol, atol=tolerances.atol)
    checks: Record = dict(loss=agreement(loss, reference["loss"], **first))
    checks["gradient"] = agreement(grad, reference["gradient"], **first)
    checks["hvps"] = {}

    tensors: Record = dict(loss=loss, gradient=cpu_copy(grad), hvps={})
    second = dict(rtol=tolerances.hvp_rtol, atol=tolerances.atol)
    for name, vector in geometry["probes"].items():
        product = hvp(vector.to(x.device))
        checks["hvps"][name] = agreement(product, reference["hvps"][name], **second)

        tensors["hvps"][name] = cpu_copy(product)
        del product

    checks["passed"] = all(
        checks[key]["passed"] for key in ("loss", "gradient")
    ) and all(value["passed"] for value in checks["hvps"].values())
    return checks, tensors


def _endpoint_slope(
    forward: Forward, x: Tensor, y: Tensor, d0: Tensor, delta: Tensor
) -> float:
    """Differentiate the endpoint loss along the raw correction."""

    point = d0.detach().clone().requires_grad_(True)
    loss = nn.CrossEntropyLoss()(forward(point, x), y)
    grad = torch.autograd.grad(loss, point)[0]
    slope = float(grad.dot(delta))
    _finite(slope)

    return slope


def _rays(loss_at: LossAt, geometry: Record) -> Record:
    """Compare measured and quadratic losses along both unmodified step directions."""
    d0, d1 = geometry["d0"], geometry["raw_d1"]
    r, c = geometry["reduced"], geometry["original_c"]
    loss0 = loss_at(torch.zeros_like(d0))

    coefficients = {"d0": (r["g_d0"], r["d0_h_d0"])}
    coefficients["d1"] = (
        r["g_d0"] + float(r["u_g"].dot(c)),
        r["d0_h_d0"] + 2 * float(r["u_hd0"].dot(c)) + float(c.dot(r["h"] @ c)),
    )

    rays = {}
    for name, direction in (("d0", d0), ("d1", d1)):
        gd, dhd = coefficients[name]
        rows = []
        norm_sq = float(direction.dot(direction))

        for t in RAY_GRID:
            loss = loss_at(t * direction)
            undamped = t * gd + 0.5 * t * t * dhd
            damped = undamped + 0.5 * r["damping"] * t * t * norm_sq
            _finite(loss, undamped, damped)

            row = dict(t=t, loss=loss, delta_loss=loss - loss0)
            row.update(undamped_model=undamped, damped_model=damped)
            row["actual_minus_undamped_model"] = loss - loss0 - undamped
            row["actual_minus_damped_model"] = loss - loss0 - damped
            rows.append(row)

        rays[name] = rows
    return rays


@dataclass(frozen=True)
class _Comparison:
    """Use identical candidates, systems and thresholds in every branch condition."""

    geometry: Record
    candidates: Coordinates
    systems: dict[str, Coordinates]
    pairs: dict[str, dict[str, str]]

    protocol: Exp7Config
    tolerances: Tolerances
    gain_floor: float


def _controls(rows: Record, pairs: dict[str, dict[str, str]], floor: float) -> Record:
    """Contrast each refresh with the best scale and the norm-matched proposal."""
    scale = []
    for i, alpha in enumerate(SCALE_GRID):
        name = f"scale_{i}"
        scale.append(dict(alpha=alpha, candidate=name, gain=rows[name]["actual_gain"]))

    best = max(point["gain"] for point in scale)
    primary = {}
    for name in ("gradient_refresh", "curvature_refresh", "both_refresh"):
        gain = rows[name]["actual_gain"]
        near_zero = rows[name]["near_zero_correction"]

        comparison = dict(gain_over_best_scale_control=gain - best)
        comparison["preference_over_scale_control"] = preference(gain - best, floor)
        comparison["near_zero_correction"] = near_zero

        comparison["substantive"] = (
            not near_zero and gain > floor and gain - best > floor
        )
        primary[name] = comparison

    matched = {}
    for name, pair in pairs.items():
        refreshed = rows[pair["refreshed"]]["actual_gain"]
        gain = refreshed - rows[pair["original"]]["actual_gain"]
        matched[name] = dict(pair, refreshed_minus_original_gain=gain)

    result: Record = dict(scale_control=scale, best_scale_gain=best)
    result.update(primary_refresh_comparison=primary, norm_matched=matched)
    return result


def _measure(
    loss_at: LossAt, study: _Comparison, *, endpoint_slope: float, rays: bool
) -> Record:
    """Evaluate fixed candidates and separate model errors under one branch condition."""
    geometry = study.geometry

    controls: Record = dict(tr_ratio=study.protocol.tr_ratio)
    controls["gain_floor"] = study.gain_floor
    controls["correction_relative_floor"] = study.tolerances.correction_relative_floor
    controls["original_models"] = geometry["original_models"]
    controls["original_model_baseline"] = geometry["original_model_baseline"]

    d0, space = geometry["d0"], geometry["subspace"]
    reduced = geometry["reduced"]
    rows = measure_candidates(
        d0, space, study.candidates, reduced, study.systems, loss_at, **controls
    )

    original = rows["original"]
    losses = dict(loss_d0=original["loss_d0"], loss_d1=original["loss"])
    losses.update(endpoint_slope=endpoint_slope, gain_floor=study.gain_floor)

    comparison = comparison_decomposition(
        reduced, geometry["original_c"], d0, geometry["delta"], **losses
    )

    gate_gain = -original["model_evaluation"]["model_delta"]
    comparison["gate_damped_gain"] = gate_gain
    comparison["gate_minus_reduced_damped_gain"] = gate_gain - comparison["damped_gain"]
    comparison["model_evaluation"] = original["model_evaluation"]

    result = _controls(rows, study.pairs, study.gain_floor)
    result.update(candidates=rows, comparison=comparison)
    if rays:
        result["rays"] = _rays(loss_at, geometry)
    return result


def _calibrate(
    loss_at: LossAt, base: Record, tol: Tolerances, digest: str, supplied: Path | None
) -> Record:
    """Set the repeatability floor during calibration and check later reads against it."""

    directions = dict(zero=torch.zeros_like(base["d0"]))
    directions.update(d0=base["d0"], raw_d1=base["raw_d1"])
    repeated = {name: [loss_at(d) for _ in range(3)] for name, d in directions.items()}

    for values in repeated.values():
        _finite(*values)
    error = max(max(values) - min(values) for values in repeated.values())
    required = max(tol.gain_floor, 10 * error)

    if supplied is None:
        result: Record = dict(
            schema=SCHEMA, tolerances=asdict(tol), gain_floor=required
        )
        result.update(repeatability_error=error, repeats=repeated)

        result["calibration_capture_sha256"] = digest
        result["role"] = "smoke_calibration_freeze_before_fanout"
        return result

    fixed = json.loads(supplied.read_text())
    if fixed["tolerances"] != asdict(tol):
        raise InvalidProbe("registered numerical tolerances differ from this probe")

    floor = fixed["gain_floor"]
    if not math.isfinite(floor) or floor < required:
        raise InvalidProbe("repeatability exceeds the frozen gain/noise threshold")

    fixed.update(role="fixed_from_smoke", registration_file=str(supplied.resolve()))
    fixed.update(this_repeatability_error=error, this_repeats=repeated)
    return fixed


def _sham_check(native: Record, sham: Record, atol: float) -> Record:
    """Check actual losses at finite displacements under sham substitution."""
    errors = [
        abs(row["loss"] - native["candidates"][name]["loss"])
        for name, row in sham["candidates"].items()
    ]

    for ray in ("d0", "d1"):
        pairs = zip(sham["rays"][ray], native["rays"][ray], strict=True)
        errors.extend(abs(a["loss"] - b["loss"]) for a, b in pairs)
    error = max(errors, default=0.0)
    return dict(max_absolute_error=error, atol=atol, passed=error <= atol)


class _Probe:
    """Keep a diagnostic model, fixed minibatch and partial results between graphs."""

    def __init__(
        self, run: ArtifactDirectory, device: torch.device, tolerances: Tolerances
    ):
        """Mark each diagnostic as unmeasured until its results have been saved."""

        self.run = run
        self.device = device
        self.tolerances = tolerances
        self.output = run.path / "results.json"

        tests = dict(
            model_error="not_run",
            refresh="not_run",
            architecture_intervention="not_run",
        )

        self.result: Record = dict(schema=SCHEMA, tests=tests)
        self.result["scientific_conclusion"] = "undetermined"
        self.result["independent_verification"] = "not_performed"

    def load(self, capture: Path, factory: states.ModelFactory | None) -> None:
        """Bind the saved batch and check the source identity before building the model."""
        self.payload, manifest = load_capture(capture)
        runtime.restore_execution(self.payload["runtime"], self.device)

        self.result.update(
            capture=str(capture.resolve()), capture_sha256=manifest["sha256"]
        )
        self.result.update(seed=self.payload["seed"], step=self.payload["step"])
        write_json(self.output, self.result)

        source = manifest["provenance"].get("source")
        current = source_hashes()
        if source is not None and source["sha256"] != current["sha256"]:
            raise InvalidProbe("probe source differs from captured source snapshot")

        provenance: Record = dict(environment=environment_block(), source=current)
        provenance.update(capture_manifest=manifest, device=str(self.device))
        write_json(self.run.path / "provenance.json", provenance)

        self.model, self.protocol = states.diagnostic_model(
            self.payload, self.device, factory
        )

        self.x, self.y = (
            self.payload["x"].to(self.device),
            self.payload["y"].to(self.device),
        )

        self.raw_forward = trial_forward(
            self.model, group_major_params(self.model), 1.0
        )

    def forward(self, d: Tensor, batch: Tensor) -> Tensor:
        """Apply a displacement with private buffers and the recorded random draws."""
        with isolated_execution(self.payload["runtime"], device=self.device):
            return self.raw_forward(d, batch)

    def loss_at(self, d: Tensor) -> float:
        """Measure the minibatch loss at the displacement with autograd disabled."""
        with torch.no_grad():
            value = float(nn.CrossEntropyLoss()(self.forward(d, self.x), self.y))
        _finite(value)
        return value

    def native_geometry(self) -> Record:
        """Save the original proposal, sparse factors and reference derivatives."""
        geometry = _geometry(self)
        keys = ("replay", "coupling", "selected_pairs", "seeds")
        checks = ("production_decision", "lift_check")
        self.result.update({key: geometry[key] for key in (*keys, *checks)})

        base = {key: geometry[key] for key in ("d0", "raw_d1", "reduced", "probes")}
        base.update(g0=self.payload["g0"], reference_jet=geometry["reference"])
        base["subspace"] = _subspace_payload(geometry["subspace"])
        save_tensors(self.run.path / "base_geometry.pt", base)
        write_json(self.output, self.result)

        return geometry

    def prepare(self, thresholds: Path | None) -> _Comparison:
        """Build the native and endpoint models in separate differentiation passes."""
        with self.run.stage("native_geometry"):
            geometry = self.native_geometry()

        with self.run.stage("repeatability"):
            digest = self.result["capture_sha256"]
            calibration = _calibrate(
                self.loss_at, geometry, self.tolerances, digest, thresholds
            )

            write_json(self.run.path / "thresholds.json", calibration)
            self.result["thresholds"] = calibration

        with self.run.stage("native_flat_ad_jet"):
            jet, tensors = _jet(self.forward, self.x, self.y, geometry, self.tolerances)
            save_tensors(self.run.path / "jet_native.pt", tensors)
            self.result["native_jet"] = jet
            write_json(self.output, self.result)

            del tensors
            if not jet["passed"]:
                raise InvalidProbe("native displacement AD-jet mismatch")

        with self.run.stage("endpoint_refresh"):
            endpoint = _endpoint_geometry(self.forward, self.x, self.y, geometry)
            coordinates, systems = refresh_coordinates(
                geometry["reduced"], endpoint["u_gradient"], endpoint["h"]
            )

            coordinates["original"] = geometry["original_c"]
            candidates, pairs = add_controls(coordinates, geometry["subspace"])
            reference = (geometry, candidates, systems, pairs)

            study = _Comparison(
                *reference, self.protocol, self.tolerances, calibration["gain_floor"]
            )

        with self.run.stage("original_candidate_models"):
            self.save_decisions(study, endpoint, coordinates)
        with self.run.stage("native_measurements"):
            self.measure_native(study, endpoint["slope"])
        return study

    def save_decisions(
        self, study: _Comparison, endpoint: Record, coordinates: Coordinates
    ) -> None:
        """Replay the original Hessian and retain the evidence for every model test."""

        geometry = study.geometry
        models, baseline, replay = _original_candidate_models(
            self.model, self.payload, geometry, study.candidates, self.tolerances
        )

        geometry.update(original_models=models, original_model_baseline=baseline)
        geometry["original_model_replay"] = replay
        self.result["original_model_replay"] = replay
        write_json(self.output, self.result)

        steps = ("d0", "raw_d1", "reduced", "production_decision")
        bundle = {name: geometry[name] for name in steps}
        bundle["original_models"] = models
        bundle["original_model_baseline"] = baseline
        bundle["original_model_replay"] = replay

        bundle.update(
            capture_sha256=self.result["capture_sha256"], g0=self.payload["g0"]
        )

        bundle["subspace"] = _subspace_payload(geometry["subspace"])
        bundle.update(
            endpoint=endpoint, coordinates=coordinates, candidates=study.candidates
        )
        bundle.update(systems=study.systems, matched_pairs=study.pairs)

        save_tensors(self.run.path / "decision_bundle.pt", bundle)

    def measure_native(self, study: _Comparison, slope: float) -> None:
        """Retain both decisions and all measurements even on a strict-gate mismatch."""
        native = _measure(self.loss_at, study, endpoint_slope=slope, rays=True)
        self.result["native"] = native
        self.result["tests"].update(model_error="complete", refresh="complete")

        initial = study.geometry["production_decision"]["accepted"]
        replayed = native["candidates"]["original"]["original_gates"]["accepted"]
        check = dict(initial_accepted=initial, replayed_accepted=replayed)
        check["passed"] = replayed == initial

        self.result["production_acceptance_check"] = check
        write_json(self.output, self.result)

        if not check["passed"]:
            raise InvalidProbe(
                f"independent gates disagree with production safeguard: {check}; "
                f"model replay: {study.geometry['original_model_replay']}"
            )

    def record_tape(self, geometry: Record) -> BranchTape:
        """Move the factors and tape to the CPU before differentiating frozen branches."""
        geometry["subspace"] = _subspace_to(geometry["subspace"], torch.device("cpu"))
        geometry["probes"] = cpu_copy(geometry["probes"])

        memory = dict(one_retained_graph=True, architecture_jets_factored_U="cpu")
        memory.update(
            branch_tape_storage="cpu", candidate_arithmetic_device=str(self.device)
        )
        self.result["memory_policy"] = memory

        with self.run.stage("record_reference_branches"):
            d0 = geometry["d0"]

            with torch.no_grad():
                tape = record_branches(
                    self.model, lambda: self.forward(torch.zeros_like(d0), self.x)
                )

            payload = tape.to_payload()
            save_tensors(self.run.path / "branches.pt", payload)
            tape = BranchTape.from_payload(payload)
            self.result.update(branch_tape=tape.summary(), interventions={})
            write_json(self.output, self.result)

        return tape

    def intervene(self, tape: BranchTape, mode: str, study: _Comparison) -> None:
        """Check local derivatives before measuring finite steps with fixed branches."""
        geometry = study.geometry

        with self.run.stage(f"intervention_{mode}_jet"):
            with branch_intervention(self.model, tape, mode):
                jet, tensors = _jet(
                    self.forward, self.x, self.y, geometry, self.tolerances
                )

            save_tensors(self.run.path / f"jet_{mode}.pt", tensors)
            del tensors
            entry = dict(jet=jet, measurements={"status": "not_run"})
            self.result["interventions"][mode] = entry
            write_json(self.output, self.result)

            if not jet["passed"]:
                raise InvalidProbe(f"{mode} reference AD-jet mismatch")

        with self.run.stage(f"intervention_{mode}_measurements"):
            with branch_intervention(self.model, tape, mode):
                slope = _endpoint_slope(
                    self.forward, self.x, self.y, geometry["d0"], geometry["delta"]
                )

                # Move factors to the device only for loss comparisons with gradients disabled.
                cpu_subspace = geometry["subspace"]
                geometry["subspace"] = _subspace_to(cpu_subspace, self.device)
                options: Record = dict(endpoint_slope=slope, rays=mode == "sham")

                try:
                    measurement = _measure(self.loss_at, study, **options)
                finally:
                    geometry["subspace"] = cpu_subspace

            entry["measurements"] = measurement

            if mode == "sham":
                check = _sham_check(
                    self.result["native"], measurement, self.tolerances.atol
                )
                self.result["sham_finite_losses"] = check

            write_json(self.output, self.result)
            if mode == "sham" and not check["passed"]:
                raise InvalidProbe("sham changes finite candidate losses")

    def finish(self) -> Record:
        """Report resource use and mark the completed run as awaiting independent verification."""
        self.result["tests"]["architecture_intervention"] = "complete"
        self.result["scientific_conclusion"] = (
            "measured_exploratory_requires_independent_verification"
        )

        resources: Record = dict(
            gpu_peak_allocated_bytes=run_peak_allocated(self.device)
        )

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        resources["process_peak_rss_bytes"] = peak * 1024
        resources["elapsed_seconds"] = time.monotonic() - self.run.start
        self.result["resources"] = resources

        write_json(self.output, self.result)
        return self.result


def probe_capture(
    capture: Path,
    output: Path,
    *,
    device: torch.device,

    max_minutes: float = 30,
    thresholds: Path | None = None,
    model_factory: states.ModelFactory | None = None,
    tolerances: Tolerances = _DEFAULT_TOLERANCES,
) -> Record:
    """Compare endpoint refreshes and frozen branches on one saved K-FAC state."""

    with (
        ArtifactDirectory(output, kind="probe", max_minutes=max_minutes) as run,
        isolated_execution(execution_state(device), device=device),
    ):
        probe = _Probe(run, device, tolerances)

        with run.stage("load_and_validate_capture"):
            probe.load(Path(capture), model_factory)
        study = probe.prepare(thresholds)
        tape = probe.record_tape(study.geometry)

        for mode in ("sham", "relu", "pool", "both"):
            probe.intervene(tape, mode, study)
        return probe.finish()


def _cached_inputs(cars_root: Path, torch_home: Path) -> Path:
    """Check the local Cars mirror and pretrained weights before any training."""

    weight = torch_home / "hub" / "checkpoints" / "resnet50-11ad3fa6.pth"
    if not cars_root.is_dir() or not weight.is_file():
        raise FileNotFoundError(
            "A local Cars directory and cached resnet50-11ad3fa6.pth are required"
        )

    annotations = cars_root / "car_devkit" / "devkit" / "cars_train_annos.mat"
    if not annotations.is_file():
        raise FileNotFoundError(f"Missing Cars annotations: {annotations}")
    return weight


@contextmanager
def _capture_paths(cars_root: Path, torch_home: Path) -> Iterator[None]:
    """Use the declared mirrors for this trajectory only, even after a failure."""
    from .data import _CARS_ROOT_ENV

    paths = {_CARS_ROOT_ENV: str(cars_root), "TORCH_HOME": str(torch_home)}
    saved = {key: os.environ[key] for key in paths if key in os.environ}

    try:
        os.environ.update(paths)
        # A previous torch.hub.set_dir call takes precedence over TORCH_HOME.
        hub = Path(torch.hub.get_dir()).resolve()
        if hub != (torch_home / "hub").resolve():
            raise InvalidProbe(f"Torch hub at {hub} does not match {torch_home}")

        yield
    finally:
        for name in paths.keys() - saved.keys():
            os.environ.pop(name, None)
        os.environ.update(saved)


def _capture_seed(
    root: Path, seed: int, device: torch.device, cfg: Exp7Config, provenance: Record
) -> Record:
    """Use a fresh loader and model for a single plain K-FAC trajectory."""

    from .data import get_stanford_cars_loaders
    from .training_comparison import build_model

    set_seed(seed, deterministic=cfg.training.deterministic)
    loader: Record = dict(image_size=cfg.image_size, augment=cfg.augment)
    loader.update(seed=0, num_workers=provenance["num_workers"])
    train_loader, _ = get_stanford_cars_loaders(cfg.training.batch_size, **loader)

    steps = provenance["steps"]
    n_steps = max(steps) + 1
    epochs = max(1, math.ceil(n_steps / max(len(train_loader), 1)))
    training = replace(cfg.training, epochs=epochs, max_steps=n_steps)
    model = build_model(cfg).to(device)

    records: list[str] = []

    def sink(payload: Record) -> None:
        """Add the path to the index only after the capture is complete."""
        path = root / f"seed_{seed}" / f"step_{payload['step']:06d}"
        write_capture(path, payload, provenance=provenance)
        records.append(str(path.resolve()))

    hook = build_capture_hook(model, cfg, seed=seed, steps=steps, sink=sink)
    trainer = Trainer(model, training, device, step_hook=hook)
    trainer.train(train_loader, checkpoint_epochs=[])

    if trainer.step_count != n_steps or len(records) != len(steps):
        raise InvalidProbe("capture ended before every registered state was saved")
    return dict(captures=records, n_steps=trainer.step_count)


def capture_pilot(
    output: Path,
    *,
    seeds: list[int],
    steps: list[int],

    device: torch.device,
    num_workers: int,
    cars_root: Path,
    torch_home: Path,
) -> Record:
    """Capture pre-update states on Stanford Cars using only cached inputs."""

    valid_seeds = seeds and len(seeds) == len(set(seeds))
    valid_steps = steps and len(steps) == len(set(steps)) and min(steps) >= 0
    if not valid_seeds or not valid_steps:
        raise ValueError("Expected distinct seeds and distinct non-negative steps")

    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")

    with ArtifactDirectory(output, kind="capture") as run:
        request: Record = dict(seeds=seeds, steps=sorted(steps), device=str(device))
        request["num_workers"] = num_workers
        request.update(cars_root=str(cars_root), torch_home=str(torch_home))

        run.status["requested"] = request
        run.flush()

        with run.stage("cached_inputs_and_provenance"):
            cars_root, torch_home = (
                Path(cars_root).resolve(),
                Path(torch_home).resolve(),
            )

            weight = _cached_inputs(cars_root, torch_home)

            protocol = Exp7Config.b1_cars()
            training = replace(protocol.training, seeds=list(seeds))
            protocol = replace(protocol, training=training)

            provenance: Record = dict(
                environment=environment_block(), source=source_hashes()
            )

            provenance.update(data_root=str(cars_root), data=tree_hash(cars_root))
            provenance["weight"] = dict(path=str(weight), sha256=file_sha256(weight))
            provenance.update(config=config_to_dict(protocol), num_workers=num_workers)

            provenance.update(
                steps=sorted(steps), seeds=seeds, step_indexing="zero_based_pre_update"
            )
            provenance["trajectory"] = states.TRAJECTORY
            write_json(run.path / "provenance.json", provenance)

        records = {}

        with _capture_paths(cars_root, torch_home):
            for seed in seeds:
                with run.stage(f"capture_seed_{seed}"):
                    result = _capture_seed(run.path, seed, device, protocol, provenance)

                    records[str(seed)] = result
                    write_json(run.path / "captures.json", records)

        return records
