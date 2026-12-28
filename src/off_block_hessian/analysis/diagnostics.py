"""Compare a proposal to its base step and assess local models on a scale grid."""

from __future__ import annotations

import math
from statistics import median
from typing import Any

import numpy as np

from off_block_hessian.records.article import Record

_DELTAS = ("delta_m", "delta_penalty", "delta_q", "delta_loss")
_TESTS = ("ratio", "model", "loss")

# The K-FAC protocol used unit damping where the records omit it. EKFAC records it.
_LEGACY_KFAC_DAMPING = 1.0


def require(condition: bool, context: str) -> None:
    """Reject an inconsistent diagnostic and identify its input."""
    if not condition:
        raise ValueError(f"scalar diagnostics: {context}")


def mapping(value: Any, context: str) -> Record:
    """Require a mapping at the specified record path."""
    require(isinstance(value, dict), f"{context}: expected mapping")
    return value


def field(record: Record, key: str, context: str) -> Any:
    """Return a required field or identify its missing key."""
    require(key in record, f"{context}: missing {key}")
    return record[key]


def number(value: Any, context: str, *, nonnegative: bool = False) -> float:
    """Read a finite scalar, optionally requiring a non-negative value."""
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{context}: expected finite scalar",
    )

    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"scalar diagnostics: {context}: overflow") from exc

    require(math.isfinite(number), f"{context}: expected finite scalar")
    require(not nonnegative or number >= 0, f"{context}: must be non-negative")
    return number


def integer(value: Any, context: str, *, positive: bool = False) -> int:
    """Require a non-negative or positive integer, excluding booleans."""
    require(
        type(value) is int and value >= (1 if positive else 0),
        f"{context}: expected {'positive' if positive else 'non-negative'} integer",
    )

    return value


def nonempty_list(value: Any, context: str) -> list[Any]:
    """Require at least one observation."""
    require(isinstance(value, list) and bool(value), f"{context}: empty/invalid list")
    return value


def steps(records: list[Any], context: str) -> list[int]:
    """Check that step indices increase strictly within the trajectory."""
    steps = [
        integer(field(mapping(r, context), "step", context), f"{context}/step")
        for r in records
    ]

    require(
        all(b > a for a, b in zip(steps, steps[1:], strict=False)),
        f"{context}: duplicate or unordered step",
    )
    return steps


def _proposal_changes(values: Record, damping: float, context: str) -> tuple[Record, float]:
    """Remove the damping penalty and estimate the scale of binary32 rounding."""
    try:
        norm0_sq = number(values["norm_d0"] ** 2, f"{context}/norm_d0 squared")

        norm1_sq = number(values["norm_d1"] ** 2, f"{context}/norm_d1 squared")
    except OverflowError as exc:
        raise ValueError(
            f"scalar diagnostics: {context}: norm_d1/norm_d0 squared overflow"
        ) from exc

    delta_m = values["m_proposal"] - values["m_kfac"]
    delta_penalty = 0.5 * damping * (norm1_sq - norm0_sq)
    delta_q = delta_m - delta_penalty
    delta_loss = values["loss_d1"] - values["loss_d0"]

    deltas = dict(
        zip(_DELTAS, (delta_m, delta_penalty, delta_q, delta_loss), strict=True)
    )
    for key, value in deltas.items():
        number(value, f"{context}/{key}")

    penalty0 = number(0.5 * damping * norm0_sq, f"{context}/base penalty")
    penalty1 = number(0.5 * damping * norm1_sq, f"{context}/proposal penalty")
    scale = max(1.0, abs(values["m_proposal"]), abs(values["m_kfac"]), penalty0, penalty1)
    return deltas, 16 * 2**-23 * scale


def proposal_record(record: Record, arm: str, seed: str) -> Record:
    """Compare the base and proposed steps before any safeguard fallback."""
    context = f"exp7/{arm}/{seed}/step={record['step']}"
    values = {}

    for key in ("m_kfac", "m_proposal", "norm_d0", "norm_d1", "loss_d0", "loss_d1"):
        raw = field(record, key, context)
        values[key] = number(raw, f"{context}/{key}", nonnegative=key.startswith("norm_"))
    accepted = field(record, "accepted", context)
    verdict = field(record, "rejected_by", context)

    require(type(accepted) is bool, f"{context}/accepted: expected bool")
    require(
        (accepted and verdict is None) or (not accepted and verdict in _TESTS),
        f"{context}/rejected_by: inconsistent/invalid verdict",
    )

    recorded_damping = "damping" in record
    require(recorded_damping or arm == "kfac+overlay", f"{context}: missing damping")

    damping = number(
        record["damping"] if recorded_damping else _LEGACY_KFAC_DAMPING,
        f"{context}/damping",
        nonnegative=True,
    )

    deltas, screen = _proposal_changes(values, damping, context)
    return {
        "input_bundle": "exp7",
        "arm": arm,

        "seed": seed,
        "step": record["step"],
        "raw": dict(record),
        "accepted": accepted,
        "rejected_by": verdict,

        "damping": damping,
        "damping_source": (
            "record" if recorded_damping else "historical_fixed_protocol_not_recorded"
        ),
        **deltas,

        "binary32_sign_screen": screen,
        "borderline_q": abs(deltas["delta_q"]) <= screen,
    }


def proposal_counts(records: list[Record]) -> Record:
    """Count outcomes and take medians over proposals rejected by the loss gate."""
    rejected = [r for r in records if not r["accepted"]]
    loss = [r for r in rejected if r["rejected_by"] == "loss"]
    by_test = {test: sum(r["rejected_by"] == test for r in rejected) for test in _TESTS}
    accepted = sum(r["accepted"] for r in records)

    require(accepted + len(rejected) == len(records), "proposal count partition")
    require(
        sum(by_test.values()) == len(rejected), "proposal rejection count partition"
    )

    medians = {
        key: number(median(r[key] for r in loss), f"proposal median/{key}") if loss else None
        for key in _DELTAS
    }

    return {
        "n_candidates": len(records),
        "n_accepted": accepted,

        "n_rejected": len(rejected),
        "n_rejected_lower_q": sum(r["delta_q"] < 0 for r in rejected),
        "n_rejected_by": by_test,
        "n_lower_m": sum(r["delta_m"] < 0 for r in records),
        "n_loss_rejected": len(loss),

        "n_loss_rejected_lower_q": sum(r["delta_q"] < 0 for r in loss),
        "n_loss_rejected_nonimproving_q": sum(r["delta_q"] >= 0 for r in loss),
        "n_loss_rejected_borderline_q": sum(r["borderline_q"] for r in loss),
        "loss_rejected_medians": medians,
    }


def _grid_point(raw: Record, t: float, penalty: float, model_kind: str, tolerance: float) -> Record:
    """Test whether the absolute error is within the tolerance scaled by |Δloss|."""
    dl = number(field(raw, "dL", "validity/curve_d0"), f"validity/t={t}/dL")
    model = number(field(raw, "m", "validity/curve_d0"), f"validity/t={t}/m")

    if model_kind == "undamped":
        model = number(
            model - 0.5 * t * t * penalty, f"validity/t={t}/undamped model"
        )
    discrepancy = number(abs(dl - model), f"validity/t={t}/discrepancy")

    margin = number(
        discrepancy - tolerance * abs(dl), f"validity/t={t}/signed_margin"
    )

    return {
        "t": t,
        "delta_loss": dl,

        "model": model,
        "discrepancy": discrepancy,
        "signed_margin": margin,
        "passes": margin <= 0,
    }


def validity_prefix(
    curve: list[Record], lambda_norm_d0_sq: float, *,
    model_kind: str, tolerance: float = 0.1,
) -> Record:
    """Find the first failed grid point and the extent of the preceding valid prefix.

    A zero loss change passes only for a zero prediction. The first failure
    ends the prefix; subsequent points remain available for inspection.
    """
    require(model_kind in ("damped", "undamped"), "validity/model_kind")

    penalty = number(lambda_norm_d0_sq, "validity/lambda_norm_d0_sq", nonnegative=True)
    tolerance = number(tolerance, "validity/tolerance", nonnegative=True)
    points = []
    extent = None

    failed = None
    previous_t = 0.0
    for raw in nonempty_list(curve, "validity/curve_d0"):
        raw = mapping(raw, "validity/curve_d0 point")
        t = number(field(raw, "t", "validity/curve_d0"), "validity/t")

        require(
            t > previous_t, "validity/t: grid must be strictly increasing and positive"
        )

        previous_t = t
        point = _grid_point(raw, t, penalty, model_kind, tolerance)
        points.append(point)

        if failed is None:
            if point["passes"]:
                extent = t
            else:
                failed = point

    status = "no_failure"
    if failed is not None:
        status = "undefined_prefix" if extent is None else "failed_after_prefix"

    return {
        "status": status,
        "prefix_extent": extent,

        "first_failure": failed,
        "first_grid_point": points[0],
        "decisive_point": failed if failed is not None else points[-1],
        "points": points,
    }


def binary32_loss_spacing(loss: float) -> float | None:
    """Estimate the resolution of subtraction at the rounded baseline loss."""
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = abs(float(np.spacing(np.float32(loss))))
    return spacing if math.isfinite(spacing) and spacing > 0 else None


def resolution_ratio(value: float, spacing: float | None) -> float | None:
    """Express a magnitude in loss spacings if the ratio is finite."""
    ratio = abs(value) / spacing if spacing is not None else math.inf
    return ratio if math.isfinite(ratio) else None
