"""Check paired crossing estimates, bootstrap intervals and measurement settings."""

from __future__ import annotations

import math
import re
from typing import Any

from .article import Record

_STATISTICS = {
    "resamples": 10000,
    "seed": 20261020,

    "rng": "numpy.PCG64",
    "arithmetic": "float64 CPU",
    "resampling": "complete paired vectors; independent cells",

    "marginal": "percentile",
    "probabilities": [0.025, 0.975],
    "quantile": "linear at (n-1)*p",
    "sd_ddof": 1,
    "family_size": 36,

    "screen_level": 0.95,
    "screen": "max(abs(bootstrap-observed)/fixed bootstrap SD)",
    "jackknife": "diagnostic only; no bias correction",
    "invalid_family": "whole family unavailable",
}

_ROSTER = [
    (f"s{seed}-{model}-{batch}", seed, model, batch)
    for seed in (42, 43, 44) for model in ("resnet18", "plain_resnet18")
    for batch in ("B0", "B1")
]

_FAMILY = ("S_stage", "S_layer", "DeltaS")
_METRICS = ("S", "Phi", "Phi_sep")


def _require(condition: bool, context: str) -> None:
    """Reject an inconsistent crossing record."""
    if not condition:
        raise ValueError(f"crossing check: {context}")


def _number(value: Any) -> bool:
    """Recognise finite real scalars, excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


def _close(actual: Any, expected: float, context: str) -> None:
    """Check a derived scalar at the precision of the recorded estimates."""
    _require(_number(actual), context)
    _require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), context)


def _interval(value: Any, context: str) -> None:
    """Require an ordered pair of finite endpoints."""
    _require(isinstance(value, list) and len(value) == 2, context)
    _require(all(_number(v) for v in value) and value[0] <= value[1], context)


def _hash_record(record: Record, context: str) -> None:
    """Check for a path and a lowercase SHA-256 digest."""
    _require(isinstance(record["path"], str) and bool(record["path"]), context)

    _require(
        isinstance(record["sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is not None,
        context,
    )


def _marginal(record: Record, context: str) -> None:
    """Reconcile the percentile interval, its half-width and the target flag."""
    _require(_number(record["estimate"]), f"{context}: estimate")

    _require(
        _number(record["bootstrap_mc_se"]) and record["bootstrap_mc_se"] >= 0,
        f"{context}: bootstrap SD",
    )

    _interval(record["percentile_95"], f"{context}: marginal interval")
    lo, hi = record["percentile_95"]
    _close(record["half_width"], (hi - lo) / 2, f"{context}: half width")
    _require(record["descriptive_half_width_target"] == 0.03, f"{context}: target")

    _require(
        type(record["target_met"]) is bool
        and record["target_met"] == (record["half_width"] <= 0.03),
        f"{context}: target flag (unmet is valid)",
    )


def _validate_receipts(bundle: Record) -> None:
    """Verify the original input references, review status and metadata counts."""
    source, provenance = bundle["source_analysis"], bundle["provenance"]
    references = provenance["references"]

    for key in (
        "manifest", "analysis", "campaign", "numerical_review",
        "review_integrity", "review_statistics", "routing_clarification",
    ):
        _hash_record(references[key], f"provenance/{key}")

    for key in ("manifest", "campaign"):
        _require(
            source[f"{key}_sha256"] == references[key]["sha256"], f"{key} identity"
        )

    for key in ("scientific_source_sha256", "implementation_sha256"):
        _require(bool(provenance[key]), f"provenance/{key}")

        for path, sha256 in provenance[key].items():
            _hash_record({"path": path, "sha256": sha256}, f"provenance/{key}")
    verification = provenance["verification"]
    review = "PASS_FOR_NEW_CONDITIONAL_DIAGNOSTIC_EVIDENCE_WITH_REPORTING_CONDITIONS"
    _require(verification["metadata"] == "PASS", "verification status")

    _require(verification["independent_numerical_review"] == review, "numerical review")
    _require(verification["required_scientific_corrections"] == [], "pending corrections")
    _require(bool(verification["reporting_conditions"]), "reporting conditions")
    _require(bool(provenance["limitations"]), "recorded limitations")
    metadata = source["metadata_verification"]

    passed = metadata["status"] == "PASS" and metadata["errors"] == []
    counts = metadata["cell_count"], metadata["checkpoint_count"], metadata["stream_count"]
    _require(passed and counts == (12, 6, 720), "source metadata verification")
    for checkpoint in provenance["protocol"]["checkpoints"]:
        _hash_record(checkpoint, "checkpoint provenance")


def _check_dataset(dataset: Record) -> None:
    """Require unaugmented test images and the registered CIFAR-100 normalisation."""
    _require(dataset["name"] == "CIFAR-100", "dataset name")
    for key in ("train", "download", "augmentation"):
        _require(dataset[key] is False, f"dataset/{key}")

    _require(dataset["batch_size"] == 32, "batch size")
    _require(dataset["target"] == "fine_labels", "target")
    _require(dataset["mean"] == [0.5071, 0.4865, 0.4409], "normalisation mean")
    _require(dataset["std"] == [0.2673, 0.2564, 0.2762], "normalisation deviation")


def _check_arithmetic(arithmetic: Record, environment: Record) -> None:
    """Verify precision, evaluation loss and deterministic execution settings."""
    for key in ("parameters", "input", "hvp"):
        _require(arithmetic[key] == "torch.float32", f"arithmetic/{key}")
    for key in ("autocast", "tf32", "cudnn_benchmark"):
        _require(arithmetic[key] is False, f"arithmetic/{key}")

    _require(arithmetic["deterministic_algorithms"] is True, "deterministic algorithms")
    _require(arithmetic["loss"] == "eval mean cross_entropy", "evaluation loss")
    _require(environment["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", "cuBLAS configuration")
    _require(environment["NVIDIA_TF32_OVERRIDE"] == "0", "TF32 override")


def _protocol(bundle: Record) -> Record:
    """Select the public or original protocol and verify its inputs and arithmetic."""
    _require(bundle["schema"] == 1, "bundle schema")
    public = bundle.get("format") == "curv-scientific-crossing-v1"

    if public:
        _require("provenance" not in bundle, "public envelope")
        protocol = bundle["protocol"]
    else:
        _validate_receipts(bundle)

        protocol = bundle["provenance"]["protocol"]
    _require(
        protocol["replicates"] == 30 and protocol["probes"] == 100, "30 by 100 budget"
    )

    batches = [
        {"id": "B0", "indices": list(range(32))},
        {"id": "B1", "indices": list(range(32, 64))},
    ]
    _require(protocol["batches"] == batches, "fixed disjoint input indices")

    _check_dataset(protocol["dataset"])
    _check_arithmetic(protocol["arithmetic"], protocol["environment"])

    adaptation = protocol["adaptation"]
    _require(adaptation["enabled"] is True, "adaptation disabled")
    _require(adaptation["exact_draw_replay_claimed"] is False, "unverified draw replay")

    for key in ("internal_retry_count", "internal_chunk_history"):
        _require(adaptation[key] == "UNAVAILABLE", f"adaptation/{key}")
    checkpoints = protocol["checkpoints"]
    captured = {(c["arch"], c["seed"]) for c in checkpoints}
    expected = {(model, seed) for _, seed, model, _ in _ROSTER}

    _require(len(checkpoints) == 6 and captured == expected, "six saved checkpoint roster")
    for checkpoint in checkpoints:
        _require(checkpoint["epoch"] == 300, "checkpoint epoch")
    return protocol


def group_count(partition: str, model: str) -> int:
    """Return the number of blocks in a registered stage or layer partition."""
    if partition == "stage":
        return 6
    return 22 if model == "resnet18" else 19


def _partition(cell: Record, partition: str) -> None:
    """Recover all three point estimates from the pooled squared norms."""
    context = cell["id"]
    pooled = cell["pooled_components"][partition]
    diag, full = pooled["diag_sq"], pooled["full_sq"]
    groups = group_count(partition, cell["model"])

    domain = f"{context}/{partition}: pooled domain/group count"
    _require(isinstance(diag, list) and len(diag) == groups, domain)
    _require(all(_number(v) and v > 0 for v in diag), domain)
    _require(_number(full) and full > 0, domain)
    diagonal = math.fsum(diag)

    separable = math.fsum(math.sqrt(v) for v in diag) ** 2
    expected = (separable / full, 1 - diagonal / full, 1 - diagonal / separable)
    for metric, point in zip(_METRICS, expected, strict=True):
        record = cell["partitions"][partition][metric]
        _marginal(record, f"{context}/{partition}/{metric}")

        _close(
            record["estimate"],
            point,
            f"{context}/{partition}/{metric}: pooled estimate",
        )


def _screen(cell: Record, index: int, family: Record) -> None:
    """Match family intervals to the paired estimates and fixed bootstrap deviations."""
    context = cell["id"]
    critical = family["critical_value"]
    _marginal(cell["DeltaS"], f"{context}/DeltaS")
    points = [cell["partitions"][p]["S"]["estimate"] for p in ("stage", "layer")]

    _close(
        cell["DeltaS"]["estimate"],
        points[0] - points[1],
        f"{context}: paired DeltaS",
    )

    points.append(cell["DeltaS"]["estimate"])
    for offset, (metric, point) in enumerate(zip(_FAMILY, points, strict=True)):
        j = 3 * index + offset
        interval, sd = cell["screen_95"][metric], family["fixed_sd"][j]
        _interval(interval, f"{context}/{metric}: family endpoints")

        _interval(
            family["intervals"][j], f"{context}/{metric}: family registry endpoints"
        )

        _require(
            interval == family["intervals"][j],
            f"{context}/{metric}: endpoint registry",
        )
        _require(_number(sd) and sd > 0, f"{context}/{metric}: positive family SD")

        record = (
            cell["DeltaS"]
            if metric == "DeltaS"
            else cell["partitions"][metric.removeprefix("S_")]["S"]
        )

        _close(sd, record["bootstrap_mc_se"], f"{context}/{metric}: fixed SD")
        bounds = point - critical * sd, point + critical * sd

        for endpoint, expected in zip(interval, bounds, strict=True):
            _close(endpoint, expected, f"{context}/{metric}: centred screen")
    stage, layer = cell["screen_95"]["S_stage"], cell["screen_95"]["S_layer"]
    classification = "unresolved"

    if stage[0] > 1 and layer[1] < 1:
        classification = "resolved_crossing"
    elif stage[1] < 1 and layer[0] > 1:
        classification = "resolved_reverse_crossing"
    # Decisions use the unrounded interval endpoints.
    _require(cell["crossing"] == classification, f"{context}: classification")


def _jackknife(cell: Record) -> None:
    """Require finite jackknife diagnostics or an explicit reason for their absence."""
    context = cell["id"]
    for partition in ("stage", "layer", "DeltaS"):
        diagnostics = cell["jackknife"][partition]

        if "unavailable" in diagnostics:
            reason = diagnostics["unavailable"]
            _require(isinstance(reason, str) and bool(reason), f"{context}: diagnostic reason")
            continue

        records = [diagnostics] if partition == "DeltaS" else [diagnostics[m] for m in _METRICS]

        for diagnostic in records:
            se = diagnostic["se"]
            valid = _number(diagnostic["bias"]) and _number(se) and se >= 0
            _require(valid, f"{context}: jackknife diagnostic")


def _input_comparisons(analysis: Record) -> None:
    """Recompute the signed differences between the two input batches."""
    cells = analysis["cells"]
    comparisons = analysis["input_comparisons"]

    _require(
        [(c["seed"], c["model"]) for c in comparisons]
        == [(seed, model) for _, seed, model, batch in _ROSTER if batch == "B0"],
        "input-comparison roster",
    )

    for i, comparison in enumerate(comparisons):
        a, b = cells[2 * i : 2 * i + 2]

        for partition in ("stage", "layer"):
            first = a["partitions"][partition]["S"]["estimate"]
            second = b["partitions"][partition]["S"]["estimate"]
            _close(comparison["B1_minus_B0_S"][partition], second - first, "input comparison S")

        _close(
            comparison["B1_minus_B0_DeltaS"],
            b["DeltaS"]["estimate"] - a["DeltaS"]["estimate"],
            "input comparison DeltaS",
        )


def validated_crossing(bundle: Record) -> Record:
    """Validate the complete paired family against the recorded bootstrap contract."""
    protocol = _protocol(bundle)
    source = bundle["source_analysis"]
    analysis = source["analysis"]
    _require(analysis["complete"] is True, "incomplete analysis")

    _require(
        analysis["statistics"] == protocol["statistics"] == _STATISTICS,
        "fixed bootstrap/family contract",
    )
    cells, family = analysis["cells"], analysis["family"]

    _require(
        [(c["id"], c["seed"], c["model"], c["batch"]) for c in cells] == _ROSTER,
        "fixed twelve-cell roster/order",
    )
    metrics = [f"{cell}:{metric}" for cell, *_ in _ROSTER for metric in _FAMILY]

    _require(family["status"] == "available", "unavailable metric family")
    _require(family["metrics"] == metrics, "metric family order")
    _require(len(family["intervals"]) == len(family["fixed_sd"]) == len(metrics), "incomplete family")
    critical = family["critical_value"]
    _require(_number(critical) and critical > 0, "family critical value")

    for index, cell in enumerate(cells):
        context = cell["id"]
        complete = cell["status"] == "complete" and cell["complete_pairs"] == 30
        _require(complete and cell["reasons"] == [], f"{context}: 30 complete pairs")

        for partition in ("stage", "layer"):
            _partition(cell, partition)
        _screen(cell, index, family)
        _jackknife(cell)

    _input_comparisons(analysis)
    return analysis
