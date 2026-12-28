"""Check baseline repeats, raw losses and safeguarded residual steps."""

from __future__ import annotations

import math
from typing import Any

from .article import Record

SEEDS = (42, 43, 44)
STEPS = (20, 60, 200)
ARMS = ("full", "off", "rest")

GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
DRAWS = {"primary": (100003, 200003), "sensitivity": (300003, 400003)}

PAIRS = ("full__off", "full__rest", "off__rest")
COUNT_FIELDS = (
    "expected", "attempted", "valid",
    "technical_failure", "not_attempted", "unresolved",
)

STATUS_FIELDS = {
    "counts": "status",
    "raw_counts": "raw_status",
    "applied_counts": "applied_status",
}

TOLERANCES = {
    "grad_rtol": 1e-4,
    "hvp_rtol": 1e-3,

    "atol": 1e-6,
    "gain_floor": 1e-4,
    "correction_relative_floor": 1e-3,
}


def require(condition: bool, context: str) -> None:
    """Reject an inconsistent residual measurement."""
    if not condition:
        raise ValueError(f"residual ablation: {context}")


def number(value: Any, context: str, *, nonnegative: bool = False) -> float:
    """Check that a measured component is finite and satisfies its sign constraint."""
    valid = type(value) in (int, float) and math.isfinite(value)
    require(valid and (not nonnegative or value >= 0), f"{context}: finite scalar required")
    return float(value)


def labels(arm: str) -> dict[str, float | None]:
    """Map each scale and pair label to its registered scale, if any."""
    return {
        **{f"alpha_{i}": a for i, a in enumerate(GRID)},
        **{f"matched_{p}": None for p in PAIRS if arm in p.split("__")},
    }


def counts(rows: list[Record], field: str) -> dict[str, int]:
    """Include unresolved preferences in the total number of valid outcomes."""
    values = [row[field] for row in rows]

    require(
        all(v in ("finite", "technical_failure", "not_attempted") for v in values),
        f"{field}: outcome status",
    )

    interpretation = (
        "applied_interpretation" if field == "applied_status" else "interpretation"
    )
    return {
        "expected": len(rows),

        "attempted": sum(v != "not_attempted" for v in values),
        "valid": values.count("finite"),
        "technical_failure": values.count("technical_failure"),
        "not_attempted": values.count("not_attempted"),

        "unresolved": sum(
            r[field] == "finite" and r.get(interpretation) == "unresolved_preference"
            for r in rows
        ),
    }


def _sign(delta: float) -> str:
    """Classify the exact sign of a loss change, treating zero as a tie."""
    return "improvement" if delta < 0 else "harm" if delta > 0 else "exact_tie"


def _interpret(delta: float, floor: float) -> str:
    """Treat changes at or below the repeatability floor as unresolved."""
    return "unresolved_preference" if abs(delta) <= floor else _sign(delta)


def _raw_loss(row: Record, baselines: Record, floor: float) -> None:
    """Check the measured gain independently of model and safeguard failures."""
    for field, key in (("loss_theta_repeats", "theta"), ("loss_d0_repeats", "d0")):
        require(row[field] == baselines[key], "same-pass baseline repetitions")

    observed = row["loss_theta"], row["loss_d0"], row["model_baseline"]
    expected = baselines["theta"][0], baselines["d0"][0], baselines["model_d0"]
    require(observed == expected, "same-pass baseline scalars")

    delta = row["raw_delta_loss"]
    if delta is not None:
        number(delta, "raw delta loss")
        require(row["loss"] == row["loss_repeats"][0], "first loss repeat")
        require(delta == row["loss"] - row["loss_d0"], "raw loss change")

        require(row["actual_gain"] == -delta, "raw gain")
        require(row["strict_sign"] == _sign(delta), "strict sign")
        require(row["interpretation"] == _interpret(delta, floor), "gain floor")
    else:
        require(row["actual_gain"] is None and row["raw_status"] != "finite", "undefined raw gain")

    if row["raw_status"] == "finite":
        require(delta is not None, "finite raw endpoint")

        for values in (row["loss_repeats"], baselines["d0"]):
            require(len(values) == 3, "three raw-loss repetitions")
            for value in values:
                number(value, "raw-loss repetition")


def _gates(row: Record, norm: float, norm0: float) -> bool:
    """Reconstruct the first failed gate in ratio, model and loss order."""
    model = row["model"]
    gates = row["gates"]

    expected = {
        "ratio": norm <= 2 * norm0,
        "model": model["model_delta"] <= 0,
        "loss": row["loss"] <= row["loss_d0"],
    }

    for key, value in expected.items():
        require(
            type(gates[key]) is bool and gates[key] == value,
            f"strict native gate/{key}",
        )

    accepted = all(expected.values())
    rejected_by = next((k for k, ok in expected.items() if not ok), None)
    require(gates["accepted"] is accepted, "native acceptance")
    require(gates["rejected_by"] == rejected_by, "first failed gate")
    return accepted


def _finite_step(row: Record, baselines: Record, alpha: float | None, floor: float) -> None:
    """Check the correction, model, applied gain and down-only norm matching."""
    require(
        row["raw_status"] == row["applied_status"] == "finite",
        "finite joint/raw/applied status",
    )

    require(baselines["status"] == "finite", "finite candidate baseline")
    norm0 = number(baselines["norm_d0"], "baseline norm", nonnegative=True)
    norm = number(row["step_norm"], "step norm", nonnegative=True)
    correction = number(row["correction_norm"], "correction norm", nonnegative=True)
    near_zero = correction == 0 or correction < 1e-3 * norm0

    require(row["near_zero_correction"] is near_zero, "near-zero correction")
    model = row["model"]
    for key in ("undamped", "damping", "damped", "model_delta"):
        number(model[key], f"model/{key}", nonnegative=key == "damping")

    require(
        model["model_delta"] == model["damped"] - baselines["model_d0"], "model delta"
    )
    accepted = _gates(row, norm, norm0)
    gain = row["applied_gain"]

    require(
        gain == (row["actual_gain"] if accepted else 0.0)
        and row["applied_direction"] == ("raw" if accepted else "d0"),
        "separate applied outcome",
    )

    require(
        row["applied_strict_sign"] == _sign(-gain)
        and row["applied_interpretation"] == _interpret(-gain, floor),
        "applied interpretation",
    )

    if alpha == 0:
        # Separate loss calls may vary; only the zero direction is exact here.
        require(correction == 0 and norm == norm0, "alpha zero direction")

    if alpha is None:
        number(row["norm_match_scale"], "norm-match scale", nonnegative=True)
        require(row["norm_match_scale"] <= 1, "norm matching only decreases")
    else:
        require(row["norm_match_scale"] is None, "scale-grid identity")


def _candidate(
    row: Record, label: str, alpha: float | None,
    baselines: Record | None, floor: float,
) -> None:
    """Keep raw, joint and applied outcomes separate for every expected candidate."""

    require(
        row["alpha"] == alpha
        and row["kind"] == ("scale" if alpha is not None else "matched_down_only"),
        f"{label}: registered candidate",
    )

    for field in STATUS_FIELDS.values():
        require(
            row[field] in ("finite", "technical_failure", "not_attempted"),
            f"{field}: status",
        )

    if row["status"] == "not_attempted":
        require(
            row["raw_status"] == row["applied_status"] == "not_attempted",
            "unattempted row statuses",
        )

        return
    require(baselines is not None, "attempted candidate missing baseline")
    assert baselines is not None
    _raw_loss(row, baselines, floor)

    if row["status"] == "technical_failure":
        require(
            bool(row.get("technical_error") or row.get("numerical_failures")),
            "technical row reasons",
        )

        unavailable = row["applied_gain"] is None and row["applied_direction"] is None
        require(row["applied_status"] == "technical_failure", "technical applied status")
        require(unavailable, "technical applied outcome remains null")
        return
    _finite_step(row, baselines, alpha, floor)


def _baselines(baselines: Record) -> None:
    """Require three losses per baseline, with nulls allowed for failed runs."""
    require(
        baselines["status"] in ("finite", "technical_failure"), "baseline status"
    )

    for key in ("theta", "d0"):
        require(len(baselines[key]) == 3, "three baseline repetitions")
        for value in baselines[key]:
            if value is not None:
                number(value, f"baseline/{key}")

    if baselines["status"] == "finite":
        for key in ("model_d0", "norm_d0"):
            number(baselines[key], f"baseline/{key}", nonnegative=key == "norm_d0")


def check_candidates(measurements: Record, floor: float) -> None:
    """Check every scale and matched pair against the reported counts."""
    require(set(measurements["arms"]) == set(ARMS), "three residual arms")
    baselines = measurements.get("baselines")
    if baselines is not None:
        _baselines(baselines)

    for arm, rows in measurements["arms"].items():
        require(set(rows) == set(labels(arm)), "complete alpha/matched roster")
        for label, alpha in labels(arm).items():
            _candidate(rows[label], label, alpha, baselines, floor)

        for key, field in STATUS_FIELDS.items():
            require(
                measurements[key][arm] == counts(list(rows.values()), field),
                f"{key}/{arm}: valid/failure/not-attempted/unresolved counts",
            )

    require(
        measurements["unresolved_is_subset_of_valid"] is True,
        "unresolved count semantics",
    )
