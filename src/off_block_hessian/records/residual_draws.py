"""Validate the geometry draws and state identities of a residual ablation."""

from __future__ import annotations

import math
import re
from typing import Any

from . import residual_candidates as residual
from .article import Record


def _hash(value: Any) -> None:
    """Require a lowercase hexadecimal SHA-256 digest."""
    residual.require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "invalid SHA-256",
    )


def _coverage(row: Record, failed: bool, nonfinite_reasons: list[str]) -> None:
    """Validate the unclipped action fraction or the reason it is undefined."""
    status = row["status"]
    statuses = {
        "resolved", "zero_denominator", "unresolved_denominator",

        "nonorthogonal_basis", "projection_contract_unresolved",
        "nonfinite_action_or_resolution",
    }
    residual.require(status in statuses, "action status")
    fields = ("numerator", "denominator", "resolution_norm", "orthonormality_error")

    for field in fields:
        value = row[field]
        if value is not None:
            residual.number(value, f"action/{field}", nonnegative=True)

    if row["denominator"] is None or row["resolution_norm"] is None:
        explained = failed and bool(nonfinite_reasons)
        unavailable = status == "nonfinite_action_or_resolution" and row["eta_action"] is None
        residual.require(explained and unavailable, "nonfinite action reasons")
        return

    denominator, resolution = row["denominator"], row["resolution_norm"]
    if status == "resolved":
        eta = residual.number(row["eta_action"], "eta_action", nonnegative=True)
        numerator, error = row["numerator"], row["orthonormality_error"]

        residual.require(math.sqrt(denominator) > resolution, "action denominator below resolution")
        residual.require(
            numerator is not None and eta == numerator / denominator and eta <= 1 + 1e-4,
            "action projection arithmetic (no clipping)",
        )

        empty = error is None and numerator == 0 and eta == 0
        orthonormal = error is not None and error <= 1e-4
        residual.require(empty or orthonormal, "checked orthonormal projection")
    else:
        residual.require(row["eta_action"] is None, "unavailable eta is not zero")

        if status == "zero_denominator":
            residual.require(denominator == 0, "zero action denominator")

        elif status == "unresolved_denominator":
            residual.require(
                0 < math.sqrt(denominator) <= resolution,
                "unresolved action denominator",
            )


def _geometry(draw: Record, result: Record, name: str, geometry_receipts: dict[str, str]) -> None:
    """Check the registered draw identity and the checksum of any saved factors."""
    seed, step = result["seed"], result["step"]

    if "factored_geometry" in draw:
        artifact = draw["factored_geometry"]
        expected = {
            "measurement_schema": 2,

            "seed": seed,
            "step": step,
            "drawset": name,
            "seeds": draw["seeds"],
        }

        if result.get("format") != "curv-scientific-residual-record-v1":
            expected.update(
                {
                    "capture_sha256": result["capture_sha256"],

                    "current_source_sha256": result["current_source_sha256"],
                    "registration_sha256": result["registration"]["sha256"],
                    "filename": f"factored_{name}.pt",
                }
            )

        for key, value in expected.items():
            residual.require(artifact[key] == value, f"geometry identity/{key}")

        if result.get("format") != "curv-scientific-residual-record-v1":
            _hash(artifact["sha256"])
            matches = geometry_receipts.get(name) == artifact["sha256"]
            residual.require(matches, "geometry checksum receipt")

    elif draw["status"] != "technical_failure" or name in geometry_receipts:
        raise ValueError("residual ablation: missing geometry file")

    if "coverage" in draw:
        failed = result["status"] != "complete"
        _coverage(draw["coverage"], failed, result.get("nonfinite_fields", []))

        residual.require(
            draw["coverage"]["resolution_norm"] == draw["hvp_residual_resolution"],
            "action resolution source",
        )


def _all_candidates(measurements: Record, outcome: str) -> bool:
    """Check the outcome for every arm under all three counting conventions."""
    return all(
        counts[outcome] == 9
        for key in residual.STATUS_FIELDS for counts in measurements[key].values()
    )


def _complete_draw(draw: Record) -> None:
    """Require both native and independent checks for a completed draw."""
    measurements = draw["measurements"]
    complete = "factored_geometry" in draw and "coverage" in draw
    residual.require(complete and _all_candidates(measurements, "valid"), "complete draw accounting")

    residual.require(
        draw["split_checks"]["passed"] is True
        and [r["group"] for r in draw["source_checks"]] == list(residual.GROUPS),
        "six-source residual checks",
    )

    correction = draw["correction_additivity"]
    native = correction["native_full_check"]
    residual.require(correction["passed"] is True and native["passed"] is True, "additivity")

    residual.require(
        native["bitwise_equal"] is True and native["comparison_space"] == "direction",
        "native direction check",
    )

    residual.require(
        correction["recovered_correction_check"]["diagnostic_only"] is True,
        "recovered correction is diagnostic only",
    )
    independent = draw["independent_flat_ad"]

    for key in ("loss", "gradient", "hvp_d0"):
        residual.require(independent[key]["passed"] is True, f"independent flat AD/{key}")
    for key in ("loss", "gradient"):
        residual.require(draw["replay_checks"][key]["passed"] is True, f"recorded reference/{key}")


def _matched_norms(draw: Record, measurements: Record) -> None:
    """Each member of a pair may shrink only to the smaller correction norm."""
    residual.require(
        measurements["norm_matched_pairs"] == list(residual.PAIRS),
        "three pairwise controls",
    )

    for pair in residual.PAIRS:
        left, right = pair.split("__")
        norms = draw.get("correction_norms", {})

        for arm in (left, right):
            candidate = measurements["arms"][arm][f"matched_{pair}"]
            if candidate["status"] == "finite":
                scale = min(norms[left], norms[right]) / norms[arm] if norms[arm] else 0.0

                residual.require(
                    candidate["norm_match_scale"] == scale,
                    "same pairwise down-only target",
                )


def _interactions(measurements: Record) -> None:
    """Recompute full minus off minus rest on each finite raw scale triple."""
    residual.require(
        set(measurements["loss_interaction"]) == {f"alpha_{i}" for i in range(7)},
        "interaction grid",
    )

    for label, interaction in measurements["loss_interaction"].items():
        rows = [measurements["arms"][a][label] for a in residual.ARMS]

        if all(r["raw_status"] == "finite" for r in rows):
            full, off, rest = (row["raw_delta_loss"] for row in rows)
            value = full - off - rest
            status = "finite" if math.isfinite(value) else "nonfinite"
            residual.require(interaction["status"] == status, "raw loss interaction status")

            stored = interaction["delta_loss_full_minus_components"]
            expected = value if math.isfinite(value) else None
            residual.require(stored == expected, "raw loss interaction arithmetic")
        else:
            residual.require(interaction["status"] == "technical_unavailable", "unavailable interaction")


def _draw(
    draw: Record, result: Record, name: str,
    floor: float, geometry_receipts: dict[str, str],
) -> None:
    """Verify one geometry draw, including all unattempted and failed slots."""
    seed, step = result["seed"], result["step"]

    residual.require(
        (draw["seed"], draw["step"], draw["drawset"]) == (seed, step, name),
        "draw identity",
    )

    residual.require(
        draw["seeds"]
        == {"coupling": seed + residual.DRAWS[name][0], "basis": seed + residual.DRAWS[name][1]},
        "registered geometry seeds",
    )

    residual.require(
        draw["status"] in ("complete", "technical_failure", "not_attempted"),
        "terminal draw status",
    )
    measurements = draw["measurements"]

    residual.check_candidates(measurements, floor)
    if draw["status"] == "not_attempted":
        unattempted = _all_candidates(measurements, "not_attempted")
        residual.require(unattempted, "unattempted draw accounting")
        residual.require(name not in geometry_receipts, "unattempted draw has geometry receipt")

        return
    _geometry(draw, result, name, geometry_receipts)
    if draw["status"] == "complete":
        _complete_draw(draw)

    if measurements.get("baselines") is not None:
        _matched_norms(draw, measurements)
        _interactions(measurements)


def _state_identity(
    result: Record, context: Record, phase: str, public: bool,
) -> Record:
    """Find the capture and match the result to the corresponding protocol."""
    portable = result.get("format") == "curv-scientific-residual-record-v1"
    residual.require(portable == public, "record format identity")

    key = "protocol" if public else "registration"

    registration = context[key] if phase == "final" else context["calibration"][f"smoke_{key}"]
    state = (result["seed"], result["step"])
    roster = registration["capture_roster"]
    capture = next((r for r in roster if (r["seed"], r["step"]) == state), None)

    residual.require(capture is not None, "registered state identity")
    assert capture is not None
    expected_identity = {
        "measurement_schema": 2,
        "phase": phase,

        "historical_probe_replay": False,
        "d0_recomputed": False,
    }

    if not public:
        if phase == "final":
            reference = context["provenance"]["registration"]
        else:
            reference = context["registration"]["smoke_calibration"]["smoke_registration"]

        expected_identity.update(
            {
                "requested_capture": capture["capture_path"],
                "capture_sha256": capture["capture_sha256"],
                "historical_source_sha256": capture["historical_source_sha256"],

                "current_source_sha256": registration["current_source_sha256"],
                "registration": {**reference, "phase": phase},
                "environment_identity": registration["environment_identity"],
            }
        )

    for key, expected in expected_identity.items():
        residual.require(result[key] == expected, f"record/{key}")
    return registration


def _terminal_status(result: Record, status: Record, context: Record, public: bool) -> None:
    """Match the terminal status to the measurement, including failed states."""
    phase = result["phase"]
    residual.require(
        result["status"] in ("complete", "technical_failure"), "terminal result status"
    )

    expected = (1, f"residual_ablation_v2_{phase}", result["status"])
    actual = status["schema"], status["kind"], status["status"]
    residual.require(actual == expected, "terminal status/result envelope")
    identity_fields = ["measurement_schema", "phase", "seed", "step"]

    if not public:
        identity_fields.extend((
            "requested_capture", "capture_sha256", "current_source_sha256", "registration",
        ))

    residual.require(
        status["measurement_identity"] == {k: result[k] for k in identity_fields},
        "status measurement identity",
    )

    if result["status"] == "complete":
        residual.require(result["capture_status"] == "complete", "incomplete capture")
        residual.require(result["dtype"] == "torch.float32", "capture precision")
        residual.require(isinstance(result["runtime_flags"], dict), "runtime flags")

        validation = "measured_requires_external_smoke_or_result_review"
        residual.require(result["state_preservation_check"]["passed"] is True, "state preservation")
        residual.require(result["technical_validation"] == validation, "technical validation")

        residual.require(result["thresholds"] == context["thresholds"], "accepted thresholds")
    else:
        residual.require(bool(result.get("technical_error")), "technical state reason")

        if "thresholds" in result:
            residual.require(
                result["thresholds"] == context["thresholds"], "failed-state thresholds"
            )


def _state_counts(result: Record) -> None:
    """Reconcile per-arm counts with both draws in the same training state."""
    draws = list(result["drawsets"].values())
    statuses = [draw["status"] for draw in draws]
    expected_draws = {
        "expected": len(residual.DRAWS),

        "attempted": sum(status != "not_attempted" for status in statuses),
        "valid": statuses.count("complete"),
        "technical_failure": statuses.count("technical_failure"),
        "not_attempted": statuses.count("not_attempted"),
    }

    residual.require(result["drawset_counts"] == expected_draws, "drawset accounting")
    if result["status"] == "complete":
        residual.require(expected_draws["valid"] == 2, "complete state has two completed draws")
    for key in residual.STATUS_FIELDS:
        expected = {}

        for arm in residual.ARMS:
            counts = [d["measurements"][key][arm] for d in draws]
            expected[arm] = {field: sum(c[field] for c in counts) for field in residual.COUNT_FIELDS}
        residual.require(result[key] == expected, f"state/{key}: 18 expected rows per arm")

    residual.require(
        result["count_semantics"]
        == "unresolved is a subset of valid, not an additional outcome; steps/draws are not independent training seeds",
        "count semantics",
    )


def _validate_record(
    result: Record, status: Record, context: Record,
    geometry: dict[str, str], *, phase: str,
) -> None:
    """Verify a calibration or final result and its associated status record."""
    public = context.get("format") == "curv-scientific-residual-v1"

    registration = _state_identity(result, context, phase, public)
    _terminal_status(result, status, context, public)
    if phase == "final" and not public:
        binding = {
            "status": "bound_to_frozen_smoke",

            "smoke_results": registration["smoke_calibration"]["smoke_results"],
        }
        residual.require(result["loading_preflight"] == binding, "final loading-preflight binding")
    residual.require(set(result["drawsets"]) == set(residual.DRAWS), "both drawsets predeclared")

    if not public:
        recorded = {
            name for name, draw in result["drawsets"].items() if "factored_geometry" in draw
        }
        residual.require(set(geometry) == recorded, "geometry index roster")

    for name, draw in result["drawsets"].items():
        _draw(draw, result, name, context["thresholds"]["gain_floor"], geometry)
    _state_counts(result)
