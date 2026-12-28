"""Read and validate the primary frozen-state pilot and its calibration records."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from off_block_hessian.experiments.config import Exp11Config

from .article import Record

_SEEDS = (42, 43, 44)
_STEPS = (20, 60, 200)
_SCALE_GRID = (0.0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0)

REFRESH = ("gradient_refresh", "curvature_refresh", "both_refresh")
_SUMMARY = Path("verification/v2-complete-cohort-summary.json")
_FILES = ("results.json", "status.json", "provenance.json", "thresholds.json")

_THRESHOLD_FIELDS = ("schema", "tolerances", "gain_floor", "repeatability_error", "repeats")

# The original and its scales, each refresh and its matched pair, then both step rays.
_SHAM_CANDIDATES = 1 + len(_SCALE_GRID) + 3 * len(REFRESH)
_SHAM_LOSSES = _SHAM_CANDIDATES + 2 * len(Exp11Config().t_grid)
_JET_RTOL = dict(loss=1e-4, gradient=1e-4, d0=1e-3, correction=1e-3, random=1e-3)


def _same(actual: Any, expected: Any, context: str) -> None:
    """Identify the first mismatch between a measurement and its reference."""
    if actual != expected:
        raise ValueError(f"{context}: {actual!r} != {expected!r}")


def _finite(value: Any) -> float:
    """Read a finite scalar, excluding booleans."""
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not numeric or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return float(value)


def _gain(candidate: Record) -> float:
    """Verify the loss decrease of the raw candidate before any fallback."""
    gain = _finite(candidate["loss_d0"]) - _finite(candidate["loss"])

    _same(
        _finite(candidate["actual_gain"]), gain, "gain must equal L(d0) - L(candidate)"
    )
    return gain


def _candidate(candidate: Record) -> Record:
    """Keep the two measured losses and their difference."""
    _gain(candidate)
    return {key: candidate[key] for key in ("loss_d0", "loss", "actual_gain")}


def _cohort(rows: list[Record]) -> list[Record]:
    """Require exactly one primary measurement per registered seed and step."""
    expected = {(seed, step) for seed in _SEEDS for step in _STEPS}
    seen: set[tuple[int, int]] = set()
    for row in rows:
        identity = (row["seed"], row["step"])

        if identity not in expected:
            raise ValueError(f"unexpected primary state: {identity}")
        if identity in seen:
            raise ValueError(f"duplicate primary state: {identity}")
        seen.add(identity)

    if seen != expected:
        raise ValueError(f"missing primary states: {sorted(expected - seen)}")
    return sorted(rows, key=lambda row: (row["seed"], row["step"]))


def _validate_thresholds(thresholds: Record) -> None:
    """Validate the scientific gain and repeatability thresholds."""
    floor = _finite(thresholds["gain_floor"])
    error = _finite(
        thresholds.get("this_repeatability_error", thresholds["repeatability_error"])
    )

    minimum = _finite(thresholds["tolerances"]["gain_floor"])
    if floor <= 0 or error < 0 or floor < max(minimum, 10 * error):
        raise ValueError("invalid frozen gain/noise threshold")


def _fixed_thresholds(thresholds: Record) -> Record:
    """Select the calibration settings shared by all primary runs."""
    _validate_thresholds(thresholds)
    fields = (*_THRESHOLD_FIELDS[:-1], "calibration_capture_sha256", "repeats")
    return {key: thresholds[key] for key in fields}


def _check_row(row: Record) -> None:
    """Verify native gains, scale controls, gates and surrogate measurements."""
    native = row["native"]
    candidates = native["candidates"]
    original = candidates["original"]

    for candidate in candidates.values():
        _gain(candidate)
        _same(candidate["loss_d0"], original["loss_d0"], "native baseline loss")

    for name in REFRESH:
        _gain(candidates[name])
    scale = native["scale_control"]

    _same(
        [point["alpha"] for point in scale],
        list(_SCALE_GRID),
        "registered scale grid",
    )

    for i, point in enumerate(scale):
        _same(point["candidate"], f"scale_{i}", "scale candidate")
        _same(point["gain"], _gain(candidates[f"scale_{i}"]), "scale gain")

    _same(
        native["best_scale_gain"], max(p["gain"] for p in scale), "best scale gain"
    )

    _same(_gain(candidates["scale_0"]), 0.0, "zero-scale gain")
    _same(_gain(candidates["scale_6"]), _gain(original), "unit-scale gain")
    gates = original["original_gates"]

    _same(
        gates["loss"],
        original["loss"] <= original["loss_d0"],
        "non-increasing loss gate (no gain floor)",
    )

    rejected_by = next(
        (key for key in ("ratio", "model", "loss") if not gates[key]), None
    )
    _same(gates["rejected_by"], rejected_by, "raw rejection gate")
    _same(gates["accepted"], rejected_by is None, "raw acceptance")

    for key in ("predicted_endpoint_slope", "endpoint_slope"):
        _finite(native["comparison"][key])
    for name in ("relu", "pool"):
        _gain(row["interventions"][name])


def validated_rows(causal_pilot: Record) -> list[Record]:
    """Check the complete pilot cohort and return it in seed and step order."""
    _same(causal_pilot["schema"], 1, "canonical schema")
    if causal_pilot.get("format") == "curv-scientific-pilot-v1":
        thresholds = causal_pilot["thresholds"]
        _validate_thresholds(thresholds)

        for field in _THRESHOLD_FIELDS:
            if field not in thresholds:
                raise KeyError(field)
    else:
        _fixed_thresholds(causal_pilot["thresholds"])

    rows = _cohort(causal_pilot["rows"])
    for row in rows:
        _check_row(row)
    return rows


def _jet_references(jet: Record, mode: str) -> dict[str, float]:
    """Check each derivative error and recover the norms of the reference jet."""
    if not isinstance(jet, dict) or jet.keys() != _JET_RTOL.keys():
        raise ValueError(f"Incomplete derivative checks under {mode}")

    references = {}
    for name, relative in _JET_RTOL.items():
        value = jet[name]
        reference = _finite(value["reference_norm"])
        error = _finite(value["error_norm"])

        if reference < 0 or not 0 <= error <= 1e-6 + relative * reference:
            raise ValueError(f"Invalid {name} check under {mode}")
        references[name] = reference
    return references


def validated_hook(record: Record) -> tuple[int, float]:
    """Check all interventions against one native jet and the complete sham grid."""
    count = record["losses_checked"]
    if type(count) is not int or count != _SHAM_LOSSES:
        raise ValueError("Incorrect number of sham candidate and ray losses")

    error = _finite(record["max_sham_loss_error"])
    if not 0 <= error <= 1e-6:
        raise ValueError("Restoring native branches changed a candidate or ray loss")

    checks = record["checks"]
    native = _jet_references(checks["native"], "native")
    for mode in ("sham", "relu", "pool", "both"):
        references = _jet_references(checks[mode], mode)
        _same(references, native, f"{mode} reference norms")

    return count, error


def _check_summary(row: Record, reference: Record) -> None:
    """Compare each measured gain and loss shift with the selected summary."""
    native = row["native"]
    original = native["candidates"]["original"]
    checks = {
        "capture_sha256": row["capture_sha256"],

        "original_gain": _gain(original),
        "original_gates": original["original_gates"],
        "best_scale_gain": native["best_scale_gain"],
    }

    for key, value in checks.items():
        _same(value, reference[key], f"verified summary {key}")

    for key in ("predicted_endpoint_slope", "endpoint_slope"):
        measured = native["comparison"][key]
        _same(measured, reference["comparison"][key], f"verified summary {key}")

    for name in REFRESH:
        gain = _gain(native["candidates"][name])
        _same(gain, reference["refresh"][name]["gain"], f"verified summary {name} gain")

        _same(
            gain - native["best_scale_gain"],
            reference["refresh"][name]["extra_vs_scale"],
            f"verified summary {name} scale gain",
        )

    for name in ("relu", "pool"):
        candidate = row["interventions"][name]
        values = {
            "gain": _gain(candidate),

            "surrogate_base_loss_shift": candidate["loss_d0"] - original["loss_d0"],
            "surrogate_candidate_loss_shift": candidate["loss"] - original["loss"],
        }

        for key, value in values.items():
            expected = reference["interventions"][name][key]
            _same(value, expected, f"verified summary {name} {key}")


def _input_hashes(relative: Path, blobs: dict[str, bytes]) -> Record:
    """Keep the run path and a checksum for each selected JSON file."""
    digests = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    return {"path": relative.as_posix(), "sha256": digests}


def _intervention(data: Record, name: str) -> Record:
    """Select the raw correction under the specified frozen activation pattern."""
    return data["interventions"][name]["measurements"]["candidates"]["original"]


def _summary_row(data: Record, relative: Path) -> Record:
    """Reconstruct native gains and shifts of the surrogate baseline and candidate."""
    native = data["native"]
    original = native["candidates"]["original"]
    best = native["best_scale_gain"]
    refresh = {}

    for name in REFRESH:
        gain = _gain(native["candidates"][name])
        refresh[name] = {"gain": gain, "extra_vs_scale": gain - best}

    interventions = {}
    for name in ("relu", "pool"):
        candidate = _intervention(data, name)

        interventions[name] = {
            "gain": _gain(candidate),
            "surrogate_base_loss_shift": candidate["loss_d0"] - original["loss_d0"],
            "surrogate_candidate_loss_shift": candidate["loss"] - original["loss"],
        }

    return {
        "seed": data["seed"],
        "step": data["step"],

        "path": relative.as_posix(),
        "capture_sha256": data["capture_sha256"],
        "original_gain": _gain(original),
        "original_gates": original["original_gates"],

        "best_scale_gain": best,
        "comparison": native["comparison"],
        "refresh": refresh,
        "interventions": interventions,
    }


def reconstruct_summary(run_root: Path, primary_paths: list[Path]) -> Record:
    """Reconstruct the summary from the scalar results and provenance of selected probes."""
    rows, inputs, sources = [], [], set()
    for relative in primary_paths:
        primary = relative.parts[:2] == ("science-v2", "probes")

        if not primary or len(relative.parts) != 3 or relative.name in (".", ".."):
            raise ValueError(f"invalid primary path: {relative}")
        blobs = {name: (run_root / relative / name).read_bytes() for name in _FILES}
        data = json.loads(blobs["results.json"])
        provenance = json.loads(blobs["provenance.json"])

        sources.add(provenance["source"]["sha256"])
        rows.append(_summary_row(data, relative))
        inputs.append(_input_hashes(relative, blobs))

    return {
        "complete_fixed_cohort": True,
        "n_primary": len(rows),

        "missing_primary": [],
        "source_sha256": sorted(sources),
        "rows": _cohort(rows),
        "packaging": {
            "kind": "scalar_reconstruction",

            "independent_gpu_verification": False,
            "inputs": inputs,
        },
    }


def _primary(run_root: Path, reference: Record) -> tuple[Record, str, Record, Record]:
    """Read one complete primary run and check its capture and calibration identity."""
    recorded_path = Path(reference["path"])

    if recorded_path.parts[-3:-1] != ("science-v2", "probes") or recorded_path.name in (".", ".."):
        raise ValueError(
            f"primary path is not in science-v2/probes: {recorded_path}"
        )

    relative = Path("science-v2/probes") / recorded_path.name
    blobs = {name: (run_root / relative / name).read_bytes() for name in _FILES}
    artifacts = {name: json.loads(blob) for name, blob in blobs.items()}
    data, status, provenance, thresholds = (artifacts[name] for name in _FILES)
    _same(status["status"], "complete", f"{relative} must be complete")

    _same(
        (data["seed"], data["step"]),
        (reference["seed"], reference["step"]),
        "primary identity",
    )

    if not data["tests"] or any(
        value != "complete" for value in data["tests"].values()
    ):
        raise ValueError(f"{relative}: tests are not complete")

    for check in ("original_model_replay", "production_acceptance_check"):
        _same(data[check]["passed"], True, check)
    capture = provenance["capture_manifest"]

    _same(
        (capture["seed"], capture["step"]),
        (data["seed"], data["step"]),
        "capture identity",
    )

    _same(capture["sha256"], data["capture_sha256"], "capture checksum")
    this_source = provenance["source"]["sha256"]
    _same(this_source, capture["provenance"]["source"]["sha256"], "capture source")

    _same(data["thresholds"], thresholds, "embedded/sidecar thresholds")
    this_fixed = _fixed_thresholds(thresholds)
    return data, this_source, this_fixed, _input_hashes(relative, blobs)


def _compact_row(data: Record) -> Record:
    """Keep raw gains, scale comparisons and two surrogate interventions per state."""
    native = data["native"]
    # Check the matched-norm candidates alongside the exported observations.
    for candidate in native["candidates"].values():
        _gain(candidate)

    names = ("original", *REFRESH, *(f"scale_{i}" for i in range(7)))
    candidates = {name: _candidate(native["candidates"][name]) for name in names}
    candidates["original"]["original_gates"] = native["candidates"]["original"][
        "original_gates"
    ]

    _same(
        native["comparison"]["actual_gain"],
        _gain(candidates["original"]),
        "native comparison gain",
    )

    return {
        "seed": data["seed"],
        "step": data["step"],

        "capture_sha256": data["capture_sha256"],
        "native": {
            "candidates": candidates,
            "scale_control": native["scale_control"],
            "best_scale_gain": native["best_scale_gain"],

            "comparison": {
                key: native["comparison"][key]
                for key in ("predicted_endpoint_slope", "endpoint_slope")
            },
        },

        "interventions": {
            name: _candidate(_intervention(data, name)) for name in ("relu", "pool")
        },
    }


def export_cohort(run_root: Path) -> Record:
    """Build the scalar pilot bundle from the primary JSON files."""
    summary_bytes = (run_root / _SUMMARY).read_bytes()
    summary = json.loads(summary_bytes)
    references = _cohort(summary["rows"])
    _same(summary["complete_fixed_cohort"], True, "complete fixed cohort")

    _same(summary["n_primary"], len(references), "summary primary count")
    _same(summary["missing_primary"], [], "summary missing states")
    rows, inputs = [], []
    fixed: Record | None = None
    source: str | None = None

    for reference in references:
        data, this_source, this_fixed, hashes = _primary(run_root, reference)
        _same(summary["source_sha256"], [this_source], "summary source")

        if source is not None:
            _same(this_source, source, "mixed source snapshots")
        source = this_source

        if fixed is not None:
            _same(this_fixed, fixed, "mixed frozen thresholds")
        fixed = this_fixed
        rows.append(_compact_row(data))
        inputs.append(hashes)

    receipt = {
        "path": _SUMMARY.as_posix(),
        "sha256": hashlib.sha256(summary_bytes).hexdigest(),
    }

    if "packaging" in summary:
        for key in ("kind", "independent_gpu_verification"):
            receipt[key] = summary["packaging"][key]
    bundle = {
        "schema": 1,

        "thresholds": fixed,
        "provenance": {
            "run_root": run_root.name,
            "source_sha256": source,
            "summary": receipt,

            "inputs": inputs,
        },
        "rows": rows,
    }
    validated_rows(bundle)

    for row, reference in zip(rows, references, strict=True):
        _check_summary(row, reference)
    return bundle
