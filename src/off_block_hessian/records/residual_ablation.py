"""Verify residual protocols, calibration data and final scalar records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import residual_candidates as residual
from .article import Record
from .residual_draws import _hash, _validate_record


def _json_bytes(value: Any) -> bytes:
    """Serialise the canonical sorted JSON used for the recorded checksums."""
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "ascii"
    )


def _reference(reference: Record, value: Any) -> None:
    """Verify an absolute path and the checksum of its scalar data."""
    residual.require(
        set(reference) == {"path", "sha256"} and Path(reference["path"]).is_absolute(),
        "invalid file reference",
    )

    _hash(reference["sha256"])
    residual.require(
        hashlib.sha256(_json_bytes(value)).hexdigest() == reference["sha256"],
        "recorded JSON checksum",
    )


def _file_hash(path: Path) -> str:
    """Compute the SHA-256 of the saved geometry by streaming its file bytes."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_scientific_context(
    registration: Record, fixed: Record
) -> None:
    """Verify the registered states, numerical settings and calibrated gain floor."""
    for key, expected in {
        "measurement_schema": 2,

        "historical_probe_replay": False,
        "d0_recomputed": False,
        "partition": list(residual.GROUPS),
        "seeds": list(residual.SEEDS),

        "steps": list(residual.STEPS),
        "drawsets": {k: list(v) for k, v in residual.DRAWS.items()},
        "alpha_grid": list(residual.GRID),
        "lambda": 1.0,
        "coupling_probes": 10,

        "rank": 4,
        "power_iterations": 8,
        "tau": 0.1,
        "max_pairs": 3,
        "norm_ratio": 2.0,

        "tolerances": residual.TOLERANCES,
        "precision": "saved_runtime_float32_no_autocast_change",
        "cohorts": "smoke_and_final_separate;final_remeasures_all_nine_states",
    }.items():
        residual.require(registration[key] == expected, f"registration/{key}")

    roster = registration["capture_roster"]
    registered = [(r["seed"], r["step"]) for r in roster]
    expected_states = [(s, t) for s in residual.SEEDS for t in residual.STEPS]
    checked = all(r["status"] == "bytes_checked_not_loaded" for r in roster)
    residual.require(registered == expected_states and checked, "nine registered states")

    for key, expected in {
        "measurement_schema": 2,
        "capture_seed": 42,

        "capture_step": 60,
        "tolerances": residual.TOLERANCES,
        "role": "technical_smoke_only_not_final_data",
    }.items():
        residual.require(fixed[key] == expected, f"accepted calibration/{key}")

    spread = residual.number(
        fixed["same_candidate_repeatability_spread"], "smoke spread", nonnegative=True
    )

    residual.require(
        residual.number(fixed["gain_floor"], "gain floor") == max(1e-4, 10 * spread),
        "accepted smoke floor formula",
    )


def _validate_loading_preflight(
    preflight: Record, roster: list[Record]
) -> None:
    """Validate the complete smoke loading cohort and operation flags."""
    for key, expected in {
        "measurement_schema": 2,

        "status": "complete",
        "capture_roster": roster,
        "expected": 9,
        "attempted": 9,

        "valid": 9,
        "technical_failure": 0,
        "not_attempted": 0,
        "device": "cpu",
        "hvp_run": False,

        "gradient_run": False,
        "training_run": False,
        "pretrained_requested": False,
    }.items():
        value = preflight[key]

        correct_type = type(expected) not in (bool, int) or type(value) is type(expected)
        residual.require(value == expected and correct_type, f"load preflight/{key}")
    residual.require(len(preflight["entries"]) == len(roster) == 9, "preflight entries")

    for registered, entry in zip(roster, preflight["entries"], strict=True):
        identity = all(entry[k] == v for k, v in registered.items() if k != "status")
        loaded = entry["status"] == "compatible_loaded" and entry["state_preserved"] is True
        residual.require(identity and loaded, "loaded capture roster identity")


def _environment(environment: Record) -> None:
    """Require non-empty runtime versions and absolute interpreter paths."""
    paths = ("python_executable", "sys_prefix")
    required = ("python", *paths, "torch", "numpy", "torchvision")
    residual.require(set(environment) == {*required, "torch_cuda_build"}, "recorded environment fields")

    residual.require(
        all(isinstance(environment[k], str) and environment[k] for k in required)
        and all(Path(environment[k]).is_absolute() for k in paths),
        "recorded environment identity",
    )


def _calibration(context: Record) -> None:
    """Check capture paths and calibration identities against the original run."""
    registration, fixed = context["registration"], context["thresholds"]
    binding = registration["smoke_calibration"]
    environment = registration["environment_identity"]
    _environment(environment)

    roster = registration["capture_roster"]
    residual.require(len({r["capture_path"] for r in roster}) == 9, "nine registered captures")
    for row in roster:
        source = row["historical_source_sha256"]
        residual.require(Path(row["capture_path"]).is_absolute(), "capture path")

        residual.require(isinstance(source, str) and bool(source), "recorded capture identity")
        _hash(row["capture_sha256"])
    for key, expected in {
        "measurement_schema": 2,
        "source_sha256": registration["current_source_sha256"],

        "capture_seed": 42,
        "capture_step": 60,
        "capture_sha256": roster[1]["capture_sha256"],
        "tolerances": residual.TOLERANCES,
        "role": "technical_smoke_only_not_final_data",

        "smoke_registration_sha256": binding["smoke_registration"]["sha256"],
        "environment_identity": environment,
    }.items():
        residual.require(fixed[key] == expected, f"accepted calibration/{key}")
    result = context["calibration"]["smoke_results"]

    residual.require(
        (result["seed"], result["step"], result["status"]) == (42, 60, "complete"),
        "completed calibration state",
    )
    preflight = result["loading_preflight"]

    _validate_loading_preflight(preflight, roster)
    for key, expected in {
        "registration_sha256": binding["smoke_registration"]["sha256"],

        "current_source_sha256": registration["current_source_sha256"],
        "environment_identity": environment,
    }.items():
        residual.require(preflight[key] == expected, f"frozen all-nine load preflight/{key}")
    calibration = context["calibration"]

    _validate_record(
        result, calibration["smoke_status"], context, calibration["geometry_sha256"], phase="smoke"
    )


def _validate_context(context: Record) -> None:
    """Check the hashes binding the final protocol to its calibration run."""
    _json_bytes(context)
    registration, fixed = context["registration"], context["thresholds"]
    smoke = context["calibration"]["smoke_registration"]
    binding = registration["smoke_calibration"]

    _reference(context["provenance"]["registration"], registration)
    final = {**smoke, "registration_phase": "final", "smoke_calibration": binding}
    residual.require(smoke["registration_phase"] == "smoke", "calibration phase")
    residual.require(registration == final, "exact final/smoke registration binding")

    files = {"thresholds", "smoke_registration", "smoke_results", "smoke_status"}
    residual.require(set(binding) == files, "four frozen calibration files")
    residual.require(context["provenance"]["calibration"] == binding, "calibration identity")

    for key in binding:
        _reference(
            binding[key], fixed if key == "thresholds" else context["calibration"][key]
        )

    _validate_scientific_context(registration, fixed)
    _hash(registration["current_source_sha256"])
    _calibration(context)


def _validate_public_context(context: Record) -> None:
    """Validate the calibration and final protocols from the self-contained public metadata."""
    _json_bytes(context)
    residual.require("provenance" not in context, "public envelope")
    registration = context["protocol"]
    smoke = context["calibration"]["smoke_protocol"]

    residual.require(
        smoke["registration_phase"] == "smoke"
        and registration == {**smoke, "registration_phase": "final"},
        "smoke/final scientific protocol",
    )

    _validate_scientific_context(registration, context["thresholds"])
    result = context["calibration"]["smoke_results"]

    residual.require(
        (result["seed"], result["step"], result["status"]) == (42, 60, "complete"),
        "completed calibration state",
    )

    _validate_loading_preflight(
        result["loading_preflight"], registration["capture_roster"]
    )

    _validate_record(
        result, context["calibration"]["smoke_status"], context, {}, phase="smoke"
    )


def _indexed_geometry(state: Record, index: Record) -> dict[str, str]:
    """Match the scalar results and geometry checksums to their index entry."""
    geometry = state["geometry_sha256"]
    residual.require(index["geometry_sha256"] == geometry, "indexed geometry receipts")
    files = {"results.json": state["result"], "status.json": state["status_record"]}

    for name, value in files.items():
        path = str(Path(index["path"]) / name)
        _reference({"path": path, "sha256": index["sha256"][name]}, value)
    return geometry


def _ordered_states(bundle: Record, public: bool) -> list[Record]:
    """Match each seed and step to one final state and, if present, its receipts."""
    states = bundle["states"]
    for state in states:
        valid = type(state["seed"]) is int and type(state["step"]) is int
        residual.require(valid, "canonical integer state identity")

    identities = [(s, t) for s in residual.SEEDS for t in residual.STEPS]
    residual.require(
        sorted((s["seed"], s["step"]) for s in states) == identities,
        "nine unique final states",
    )

    if public:
        inputs = [None] * len(states)
    else:
        inputs = bundle["provenance"]["inputs"]

        residual.require(
            [(r["seed"], r["step"]) for r in inputs] == identities
            and len({r["path"] for r in inputs}) == 9,
            "expected a distinct input path for each of the nine states in order",
        )

    ordered = sorted(states, key=lambda r: (r["seed"], r["step"]))
    for state, index in zip(ordered, inputs, strict=True):
        result = state["result"]

        residual.require(
            (result["seed"], result["step"], result["status"])
            == (state["seed"], state["step"], state["status"]),
            "state/result identity",
        )

        geometry: dict[str, str] = {}
        if not public:
            assert index is not None

            geometry = _indexed_geometry(state, index)
        _validate_record(result, state["status_record"], bundle, geometry, phase="final")
    return ordered


def validated_ablation(bundle: Record) -> list[Record]:
    """Return all final states in seed and step order after checking the bundle."""
    try:
        identity = bundle["schema"], bundle["bundle"], bundle["phase"]
        residual.require(identity == (1, "residual_ablation_v2", "final"), "final bundle identity")
        public = bundle.get("format") == "curv-scientific-residual-v1"

        if public:
            _validate_public_context(bundle)
        else:
            _validate_context(bundle)

        return _ordered_states(bundle, public)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError, StopIteration) as exc:
        if str(exc).startswith("residual ablation:"):
            raise
        raise ValueError(f"residual ablation: invalid scalar records: {exc}") from exc


def _geometry_receipts(root: Path, result: Record) -> dict[str, str]:
    """Verify the bytes of every saved factor file named by this run."""
    receipts = {}
    for name, draw in result["drawsets"].items():
        if "factored_geometry" not in draw:
            continue

        artifact = draw["factored_geometry"]
        residual.require(
            name in residual.DRAWS and artifact["filename"] == f"factored_{name}.pt",
            "geometry filename",
        )

        checksum = _file_hash(root / artifact["filename"])
        residual.require(checksum == artifact["sha256"], "geometry file checksum mismatch")
        receipts[name] = checksum
    return receipts


def load_final_context(registration: Path, thresholds: Path) -> Record:
    """Verify the original calibration files before reading final runs."""
    raw = registration.read_bytes()
    final = json.loads(raw)
    residual.require(final["registration_phase"] == "final", "final registration required")
    binding = final["smoke_calibration"]

    residual.require(
        str(thresholds.resolve()) == binding["thresholds"]["path"],
        "exact accepted threshold path",
    )
    artifacts = {}

    for name, reference in binding.items():
        blob = Path(reference["path"]).read_bytes()

        residual.require(
            hashlib.sha256(blob).hexdigest() == reference["sha256"],
            f"frozen {name} checksum",
        )

        artifacts[name] = json.loads(blob)
    context = {
        "registration": final,

        "thresholds": artifacts.pop("thresholds"),
        "calibration": artifacts,
        "provenance": {
            "registration": {
                "path": str(registration.resolve()),

                "sha256": hashlib.sha256(raw).hexdigest(),
            },
            "calibration": binding,
        },
    }

    context["calibration"]["geometry_sha256"] = _geometry_receipts(
        Path(binding["smoke_results"]["path"]).parent, artifacts["smoke_results"]
    )
    _validate_context(context)
    return context


def read_final_run(
    root: Path, context: Record
) -> tuple[Record, Record]:
    """Read the scalar and checksum records for one final run."""

    blobs = {
        name: (root / name).read_bytes() for name in ("results.json", "status.json")
    }

    result, status = (
        json.loads(blobs[name]) for name in ("results.json", "status.json")
    )
    geometry = _geometry_receipts(root, result)

    _validate_record(result, status, context, geometry, phase="final")
    state = {
        "seed": result["seed"],
        "step": result["step"],
        "status": result["status"],

        "reason": result.get("technical_error"),
        "result": result,
        "status_record": status,
        "geometry_sha256": geometry,
    }

    index = {
        "seed": state["seed"],
        "step": state["step"],

        "path": str(root.resolve()),
        "sha256": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()
        },

        "geometry_sha256": geometry,
    }
    return state, index
