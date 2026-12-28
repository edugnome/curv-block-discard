"""Recover signed quadratic models from stored FP32 corrections on the CPU.

The native basis U can have non-orthogonal columns. Solve Gx = Uᵀv for each
realised correction v. The separate coordinates in UW, W = G⁻¹ᐟ², serve only
as a check of the control. The original inverse determines the corrections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import Reduced, control, gram_matrix, norm

from . import require
from .measure import check_sum, to_space

_STORED = dict(full="projected_f", rest="projected_b", ctrl_U="control_coeff")
_MATCHED = dict(ctrl_U="full", full_B="rest", rest_F="full")


def unpenalised(point: dict) -> float:
    """Use direct q when recorded; otherwise remove the unit damping penalty."""
    m, length = point["model"], point["norm"]
    require(math.isfinite(length) and length > 0, "Invalid displacement length")
    penalty = 0.5 * length**2
    q = point.get("undamped", m - penalty)

    tolerance = 1e-6 + 1e-5 * (abs(m) + penalty)
    valid = math.isfinite(q) and math.isfinite(tolerance)
    require(valid and abs(q - (m - penalty)) <= tolerance, "Inconsistent displacement penalty")
    return q


def _relative(x: Tensor, reference: Tensor) -> float:
    """Measure disagreement in reduced coordinates relative to the reference."""
    return float((x - reference).norm()) / max(float(reference.norm()), 1e-30)


@dataclass(frozen=True)
class _Bases:
    """Sparse maps for the native and orthonormal coordinates of one draw."""

    native: Reduced
    white: Reduced
    gram: Tensor
    inverse_root: Tensor
    error: float


def _bases(space: OverlaySubspace, qc: dict) -> _Bases:
    """Check the recorded Gram defect and independently recover the control basis."""
    transform = space.transform.double()
    gram = gram_matrix(space.columns, transform)
    values, vectors = torch.linalg.eigh(gram)
    require(float(values.min()) > 0, "Non-positive Gram matrix")

    w = (vectors * values.rsqrt()) @ vectors.T
    eye = torch.eye(space.eigenvalues.numel(), dtype=torch.float64)
    error = float((w @ gram @ w - eye).abs().max())
    require(error <= 1e-9, "Inaccurate Gram inverse square root")

    defect = float((gram - eye).abs().max())
    require(abs(defect - qc["gram_before"]) < 1e-8, "Recorded Gram defect changed")
    native = Reduced(space.columns, space.dim, transform, eye)
    white = Reduced(space.columns, space.dim, transform @ w, eye)
    return _Bases(native, white, gram, w, error)


def _coordinates(bases: _Bases, ds: dict, qc: dict, checks: dict) -> dict:
    """Cross-check each lift against whitened and stored projections."""
    coordinates: dict = dict(dots={}, x={}, y={})
    checks.update(lift={}, alt={}, stored={})
    w = bases.inverse_root

    for arm, v in ds.items():
        rhs = bases.native.project(v)
        x = torch.linalg.solve(bases.gram, rhs)
        y = bases.white.project(v)

        coordinates["dots"][arm] = rhs.tolist()
        coordinates["x"][arm] = x.tolist()
        coordinates["y"][arm] = y.tolist()

        require(norm(v) > 0, f"Undefined relative lift error: {arm}")
        lift = norm(bases.native.lift(x) - v) / norm(v)
        alt = _relative(x, w @ y)
        require(lift <= 1e-5 and alt <= 1e-6, f"Inconsistent lift or whitening: {arm}")
        checks["lift"][arm], checks["alt"][arm] = lift, alt

        if arm in _STORED:
            old = torch.tensor(qc[_STORED[arm]], dtype=torch.float64)
            error = _relative(x, w @ old)
            require(error <= 1e-5, f"Stored projection differs: {arm}")
            checks["stored"][arm] = error

    return coordinates


def _control_error(
    bases: _Bases, qd: Tensor, y: dict, d2: float, obj: dict, qc: dict
) -> float:
    """Rebuild the two-length control and check its recorded feasibility status."""
    full = torch.tensor(y["full"], dtype=torch.float64)
    rest = torch.tensor(y["rest"], dtype=torch.float64)

    coefficients, status = control(qd, full, rest, math.sqrt(d2))
    require(status == qc.get("status"), "Recorded control status differs")
    stored = obj["deltas"]["ctrl_U"]

    if status == "single_feasible_vector":
        mass = obj.get("pair_rule") == "mass" and obj.get("drawset") == "primary"
        require(mass, "A singleton control is only permitted for mass ranking")
        require(torch.equal(stored, obj["deltas"]["full"]), "Singleton control differs from full")
        return 0.0

    c = bases.white.lift(torch.from_numpy(coefficients))
    error = norm(c - stored) / norm(stored)
    require(status == "ok" and error <= 1e-5, "Unresolved or inconsistent control")
    return error


def _lengths(d: Tensor, ds: dict, a: dict) -> tuple[dict, dict, dict]:
    """Add and rescale in native precision before accumulating norms in FP64."""
    scales = a["scales"]
    lengths = {arm: norm(v) for arm, v in ds.items()}
    total = {"base": norm(d)}

    require(total["base"] > 0, "Zero base step")
    radius = min(lengths["full"], lengths["rest"])
    require(radius >= 1e-3 * total["base"], "Correction below resolution")
    for arm, v in ds.items():
        total[arm] = norm(d + v)

    for arm, source in (("rest_F", "rest"), ("full_B", "full")):
        v = ds[source] * scales[arm]
        lengths[arm] = norm(v)
        total[arm] = norm(d + v)

    require(total["full"] > 0, "Zero corrected displacement")
    base = norm(d * scales["base_scaled"])
    require(abs(base / total["full"] - 1) <= 1e-5, "Incorrect scaled base")

    errors = {k: abs(lengths[k] / lengths[v] - 1) for k, v in _MATCHED.items()}
    errors["displacement"] = abs(total["ctrl_U"] / total["full"] - 1)
    require(all(v <= 1e-5 for v in errors.values()), "Matched lengths disagree")

    for arm, reading in a["models"].items():
        expected = reading["norm"]
        require(expected > 0 and abs(total[arm] / expected - 1) <= 1e-5, f"Incorrect norm: {arm}")
    return lengths, total, errors


def _spectrum(space: OverlaySubspace, native: Reduced, obj: dict, checks: dict) -> dict:
    """The inverse uses absolute eigenvalues; scoring uses their original signs."""
    v = space.eigenvectors.double()
    mu = space.eigenvalues.double()
    projections = {k: p.double() for k, p in obj["projections"].items()}
    require(set(projections) == {"full", "off", "rest"}, "Missing residual projection")

    checks["solutions"] = {}
    for arm, p in projections.items():
        z = -(v @ ((v.T @ p) / (mu.abs() + 1)))
        actual = obj["deltas"][arm]
        error = norm(native.lift(z) - actual) / norm(actual)

        require(error <= 1e-4, f"Native solve disagrees: {arm}")
        checks["solutions"][arm] = error

    signed = (v * mu) @ v.T
    values = {k: p.tolist() for k, p in projections.items()}
    system = dict(H=signed.tolist(), V=v.tolist(), mu=mu.tolist())
    return dict(system, projections=values, s=values["full"])


def extract(obj: dict, a: dict, d: Tensor) -> dict:
    """Derive reduced coordinates and checks from the saved factors and base step."""
    space = to_space(obj["subspace"], torch.device("cpu"))
    ds, qc = obj["deltas"], a["control"]
    require(set(ds) == {"full", "rest", "off", "ctrl_U"}, "Missing correction")
    require(d.shape == (space.dim,) and d.dtype == torch.float32, "Base step layout")

    for arm, v in ds.items():
        require(v.shape == d.shape and v.dtype == d.dtype, f"Correction layout: {arm}")
    checks: dict = dict(add=check_sum(ds))
    bases = _bases(space, qc)
    checks["gram_after"] = bases.error

    h = bases.native.project(d)
    qd = bases.white.project(d)
    saved = torch.tensor(qc["projected_d"], dtype=torch.float64)
    require(_relative(qd, bases.inverse_root @ h) < 1e-8, "Base projection disagrees")
    require(_relative(qd, saved) < 1e-6, "Stored base projection differs")

    coordinates = _coordinates(bases, ds, qc, checks)
    spectrum = _spectrum(space, bases.native, obj, checks)
    d2 = norm(d) ** 2
    checks["control"] = _control_error(bases, qd, coordinates["y"], d2, obj, qc)

    lengths, total, checks["scale"] = _lengths(d, ds, a)
    checks["penalty_difference"] = 0.5 * (total["full"] ** 2 - total["ctrl_U"] ** 2)
    base = a["models"]["base"]
    system = "Native U and signed H; Q = UW for control; FP64 norms after FP32 addition"
    row = dict(system=system, damping=1.0, d0_sq=d2, m0=base["model"], q0=unpenalised(base))

    row.update(G=bases.gram.tolist(), W=bases.inverse_root.tolist(), h=h.tolist())
    row.update(coordinates, **spectrum)
    row.update(scales=a["scales"], lengths=lengths, displacements=total, checks=checks)
    return row


def _dot(x: list[float], y: list[float]) -> float:
    """Sum each short dot product independently of the tensor kernels."""
    return math.fsum(i * j for i, j in zip(x, y, strict=True))


def model_changes(reduced: dict, models: dict) -> tuple[dict, dict]:
    """Return reduced changes from d and their signed discrepancies from the archived readings."""
    coordinates = dict(reduced["x"])
    for arm, source in (("rest_F", "rest"), ("full_B", "full")):
        coordinates[arm] = [v * reduced["scales"][arm] for v in coordinates[source]]

    scores, errors = {}, {}
    for arm, x in coordinates.items():
        squared = _dot(x, [_dot(row, x) for row in reduced["G"]])
        curvature = _dot(x, [_dot(row, x) for row in reduced["H"]])
        damping = reduced["damping"]

        m = _dot(reduced["s"], x) + 0.5 * (curvature + damping * squared)
        q = m - damping * (_dot(reduced["h"], x) + 0.5 * squared)
        scores[arm] = [m, q]

        if arm in models:
            ref = models[arm]
            dm = ref["model"] - reduced["m0"]
            dq = unpenalised(ref) - reduced["q0"]
            errors[arm] = [m - dm, q - dq]

    return scores, errors
