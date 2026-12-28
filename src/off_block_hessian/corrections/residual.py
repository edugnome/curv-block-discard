"""Split the damped Newton residual and correct its components in one basis.

For the block diagonal D of H, the off-block term is (H − D)d₀. The rest
is g + Dd₀ + λd₀. Only Hessian products are needed, one per source block
in addition to the supplied Hd₀. The split uses the step's arithmetic;
error norms and projected energies are accumulated in double precision.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from .overlay import CoupleFacOverlay, OverlaySubspace
from .types import HessianOracle

Subspace = OverlaySubspace | None

ARMS = ("full", "off", "rest")
PAIRS = (("full", "off"), ("full", "rest"), ("off", "rest"))

_ATOL = 1e-6
_GRAD_RTOL = 1e-4
_HVP_RTOL = 1e-3


class InvalidResidual(ValueError):
    """The partition, products or corrections violate a residual identity."""


def _check(
    error: Tensor,
    components: tuple[Tensor, ...],
    rtol: float,

    *,
    scale_override: float | None = None,
    atol: float = _ATOL,
) -> dict[str, Any]:
    """Scale the error by the sum of input norms, even under cancellation."""

    absolute = float(error.double().norm())
    scale = scale_override
    if scale is None:
        scale = sum(float(x.double().norm()) for x in components)

    threshold = atol + rtol * scale
    row = dict(absolute_error=absolute, component_norm_sum=scale)
    denominator = max(scale, atol)
    scaled = absolute / denominator if denominator else absolute

    row.update(scaled_error=scaled, threshold=threshold)
    return {**row, "passed": math.isfinite(absolute) and absolute <= threshold}


def _validate_partition(ranges: Mapping[str, slice], size: int) -> None:
    """Require ordered, non-empty blocks covering the whole step exactly once."""
    stop = 0

    for name, sl in ranges.items():
        contiguous = sl.start == stop and sl.step in (None, 1)
        if not contiguous or sl.stop is None or sl.stop <= stop:
            raise InvalidResidual(f"invalid contiguous block {name}: {sl}")

        stop = sl.stop

    if not ranges or stop != size:
        raise InvalidResidual(f"partition covers {stop} of {size} coordinates")


def _masked_products(
    d0: Tensor,
    hvp: HessianOracle,
    ranges: Mapping[str, slice],
) -> tuple[Tensor, Tensor, Tensor, float, list[dict[str, Any]]]:
    """Accumulate Hd₀ and its diagonal and off-block receivers independently."""

    total = torch.zeros_like(d0)
    diagonal = torch.zeros_like(d0)
    off = torch.zeros_like(d0)
    norm_sum = 0.0
    sources = []

    for name, sl in ranges.items():
        masked = torch.zeros_like(d0)
        masked[sl] = d0[sl]
        action = hvp(masked)

        if action.shape != d0.shape or not bool(torch.isfinite(action).all()):
            raise InvalidResidual(f"invalid masked Hessian product for {name}")
        norm = float(action.double().norm())
        norm_sum += norm
        sources.append({"group": name, "action_norm": norm})

        total += action
        diagonal[sl] = action[sl]
        off += action
        off[sl] -= action[sl]

    return total, diagonal, off, norm_sum, sources


def split_residual(
    g: Tensor,
    d0: Tensor,

    hd0: Tensor,
    hvp: HessianOracle,
    ranges: Mapping[str, slice],
    damping: float,

    *,
    atol: float = _ATOL,
    grad_rtol: float = _GRAD_RTOL,
    hvp_rtol: float = _HVP_RTOL,
) -> dict[str, Any]:
    """Split g + Hd₀ + λd₀ for contiguous blocks in flat parameter order.

    Use the supplied Hd₀ in both the full and off-block terms. Masked products
    independently check those terms.
    """

    if d0.ndim != 1 or g.shape != d0.shape or hd0.shape != d0.shape:
        raise InvalidResidual(
            "expected matching flat gradient, step and Hessian product"
        )
    _validate_partition(ranges, d0.numel())

    total, diagonal, receivers, norm_sum, sources = _masked_products(d0, hvp, ranges)
    full = g + hd0 + damping * d0
    off = hd0 - diagonal
    rest = g + diagonal + damping * d0

    scale = float(hd0.double().norm()) + norm_sum
    checks: dict[str, Any] = {}
    checks["masked_sum"] = _check(
        hd0 - total, (hd0,), hvp_rtol, scale_override=scale, atol=atol
    )

    checks["off_receivers"] = _check(
        off - receivers, (hd0, diagonal, receivers), hvp_rtol, atol=atol
    )

    checks["residual"] = _check(
        full - (off + rest), (full, off, rest), grad_rtol, atol=atol
    )

    checks["passed"] = all(row["passed"] for row in checks.values())
    if not checks["passed"]:
        raise InvalidResidual(f"residual decomposition failed: {checks}")

    # Combine the reconstruction errors into a vector-norm resolution.
    error = (
        checks["masked_sum"]["absolute_error"]
        + checks["off_receivers"]["absolute_error"]
    )

    resolution = (
        error + hvp_rtol * scale + grad_rtol * checks["residual"]["component_norm_sum"]
    )

    result: dict[str, Any] = dict(full=full, off=off, rest=rest, checks=checks)
    result.update(source_checks=sources, hvp_residual_resolution=max(atol, resolution))
    return result


def action_coverage(
    subspace: Subspace, off: Tensor, *, resolution: float, rtol: float = _GRAD_RTOL
) -> dict[str, Any]:
    """Return ‖Uᵀ off‖² / ‖off‖² only when the denominator and basis resolve.

    Check Uᵀ U through the stored project and lift operations. A failed
    orthogonality check still leaves the raw coordinate energy available.
    """

    denominator = float(off.double().dot(off.double()))

    row: dict[str, Any] = dict(numerator=None, denominator=denominator)
    row.update(resolution_norm=resolution, eta_action=None, status="unavailable")
    row["orthonormality_error"] = None

    finite = math.isfinite(denominator) and math.isfinite(resolution)
    if not finite or resolution < 0:
        row["status"] = "nonfinite_action_or_resolution"
    elif denominator == 0:
        row["status"] = "zero_denominator"

    elif math.sqrt(denominator) <= resolution:
        row["status"] = "unresolved_denominator"
    elif subspace is None or subspace.transform.shape[1] == 0:
        row.update(numerator=0.0, eta_action=0.0, status="resolved")

    else:
        k = subspace.transform.shape[1]
        eye = torch.eye(k, dtype=off.dtype, device=off.device)
        columns = [subspace.project(subspace.lift(eye[:, j])) for j in range(k)]
        gram = torch.stack(columns, dim=1)

        error = float((gram.double() - eye.double()).abs().max())
        projection = subspace.project(off).double()
        numerator = float(projection.dot(projection))
        row.update(orthonormality_error=error, numerator=numerator)

        if not math.isfinite(error) or error > rtol:
            row["status"] = "nonorthogonal_basis"
            return row

        ratio = numerator / denominator
        if not math.isfinite(ratio) or ratio > 1 + rtol:
            row["status"] = "projection_contract_unresolved"
        else:
            row.update(eta_action=ratio, status="resolved")

    return row


def corrections(
    split: Mapping[str, Any],
    subspace: Subspace,

    overlay: CoupleFacOverlay,
    d0: Tensor,
    hd0: Tensor,
    g: Tensor,

    *,
    atol: float = _ATOL,
    rtol: float = _GRAD_RTOL,
) -> dict[str, Any]:
    """Solve all three systems with the same reduced eigenpairs.

    Compare the full direction bit for bit with the overlay step. Subtracting
    d₀ afterwards can erase small corrections, so recovery is diagnostic only.
    """

    result: dict[str, Any] = {}

    for name in ARMS:
        if subspace is None:
            delta = torch.zeros_like(d0)
        else:
            delta = overlay._reduced_newton(subspace, split[name])

        direction = (
            overlay.correct(g, d0, hd0, subspace) if name == "full" else d0 + delta
        )
        result[name] = {"delta": delta, "direction": direction}

    full, off, rest = (result[name]["delta"] for name in ARMS)
    native = result["full"]["direction"]
    expected = d0 + full
    check = _check(native - expected, (native, expected), rtol, atol=atol)

    check["comparison_space"] = "direction"
    check["bitwise_equal"] = torch.equal(native, expected)
    check["passed"] = check["passed"] and check["bitwise_equal"]

    recovered = native - d0
    recovery = _check(recovered - full, (recovered, full), rtol, atol=atol)
    recovery["diagnostic_only"] = True

    add = _check(full - off - rest, (full, off, rest), rtol, atol=atol)
    add["native_full_check"] = check
    add["recovered_correction_check"] = recovery
    result["additivity"] = add
    result["off_rest_dot"] = float(off.dot(rest))

    if not check["passed"]:
        raise InvalidResidual(f"native full direction equivalence failed: {check}")
    if not add["passed"]:
        raise InvalidResidual(f"projected correction additivity failed: {add}")
    return result


def matching_scales(na: float, nb: float) -> tuple[float, float]:
    """Shrink both corrections to the smaller norm, including zero-length pairs."""
    target = min(na, nb)
    return (target / na if na else 0.0), (target / nb if nb else 0.0)


def norm_matched(corrections: Mapping[str, Tensor]) -> dict[str, dict[str, Tensor]]:
    """Return a pair of equal-length corrections for each arm comparison."""
    result = {}

    for left, right in PAIRS:
        a, b = corrections[left], corrections[right]
        sa, sb = matching_scales(float(a.norm()), float(b.norm()))
        result[f"{left}__{right}"] = {left: a * sa, right: b * sb}

    return result
