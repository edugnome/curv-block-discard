"""Synthetic residual measurements with independent calibration and file receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SEEDS = (42, 43, 44)
STEPS = (20, 60, 200)
ARMS = ("full", "off", "rest")
GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")

GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
DRAWS = {"primary": (100003, 200003), "sensitivity": (300003, 400003)}
PAIRS = ("full__off", "full__rest", "off__rest")
TOLERANCES = {
    "grad_rtol": 1e-4,

    "hvp_rtol": 1e-3,
    "atol": 1e-6,
    "gain_floor": 1e-4,
    "correction_relative_floor": 1e-3,
}

ENVIRONMENT = {
    "python": "3.12.13",
    "python_executable": "/synthetic/env/bin/python",
    "sys_prefix": "/synthetic/env",

    "torch": "synthetic",
    "torch_cuda_build": None,
    "numpy": "synthetic",
    "torchvision": "synthetic",
}


def _bytes(value):
    """Serialise the synthetic input with the registered checksum format."""
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _hash(blob):
    """Digest a synthetic file payload."""
    return hashlib.sha256(blob).hexdigest()


def _ref(path, value):
    """Pair the input path with its exact byte checksum."""
    return {"path": str(path), "sha256": _hash(_bytes(value))}


def _labels(arm):
    """Enumerate the scales and pair controls that include this arm."""
    return {
        **{f"alpha_{i}": a for i, a in enumerate(GRID)},
        **{f"matched_{p}": None for p in PAIRS if arm in p.split("__")},
    }


def _counts(rows, status="status"):
    """Derive outcome counts directly from the synthetic rows."""
    values = [r[status] for r in rows.values()]
    interpretation = (
        "applied_interpretation" if status == "applied_status" else "interpretation"
    )

    return {
        "expected": len(values),
        "attempted": sum(v != "not_attempted" for v in values),

        "valid": values.count("finite"),
        "technical_failure": values.count("technical_failure"),
        "not_attempted": values.count("not_attempted"),

        "unresolved": sum(
            r[status] == "finite" and r.get(interpretation) == "unresolved_preference"
            for r in rows.values()
        ),
    }


def _recount(result):
    """Recompute draw and state counts after changing candidate outcomes."""
    for draw in result["drawsets"].values():
        measurements = draw["measurements"]
        measurements["unresolved_is_subset_of_valid"] = True

        for field, key in (
            ("status", "counts"),
            ("raw_status", "raw_counts"),

            ("applied_status", "applied_counts"),
        ):
            measurements[key] = {
                arm: _counts(rows, field) for arm, rows in measurements["arms"].items()
            }

    result["drawset_counts"] = {
        "expected": 2,
        "attempted": sum(
            d["status"] != "not_attempted" for d in result["drawsets"].values()
        ),

        "valid": sum(d["status"] == "complete" for d in result["drawsets"].values()),
        "technical_failure": sum(
            d["status"] == "technical_failure" for d in result["drawsets"].values()
        ),

        "not_attempted": sum(
            d["status"] == "not_attempted" for d in result["drawsets"].values()
        ),
    }
    fields = ("expected", "attempted", "valid", "technical_failure", "not_attempted", "unresolved")

    draws = result["drawsets"].values()
    for key in ("counts", "raw_counts", "applied_counts"):
        result[key] = {}

        for arm in ARMS:
            outcomes = [d["measurements"][key][arm] for d in draws]
            result[key][arm] = {field: sum(row[field] for row in outcomes) for field in fields}


def _sign(delta):
    """Classify a synthetic loss change before applying the preference floor."""
    if delta == 0:
        return "exact_tie"
    return "improvement" if delta < 0 else "harm"


def _preference(delta):
    """Mark changes inside the closed repeatability band as unresolved."""
    return "unresolved_preference" if abs(delta) <= TOLERANCES["gain_floor"] else _sign(delta)


def _candidate(arm, alpha, label):
    """Assign a linear loss change and apply the loss gate to one candidate."""
    norms = {"full": 0.3, "off": 0.2, "rest": 0.4}

    scale = (
        alpha
        if alpha is not None
        else min(norms[a] for a in label[8:].split("__")) / norms[arm]
    )

    correction = norms[arm] * scale
    loss = 2.0 + {"full": -0.02, "off": 0.01, "rest": -0.03}[arm] * scale
    delta = loss - 2.0
    model = -0.1 * scale
    accepted = loss <= 2.0

    gain = -delta if accepted else 0.0
    return {
        "status": "finite",
        "raw_status": "finite",
        "applied_status": "finite",

        "alpha": alpha,
        "kind": "scale" if alpha is not None else "matched_down_only",
        "loss_theta_repeats": [3.0] * 3,
        "loss_d0_repeats": [2.0] * 3,
        "loss_theta": 3.0,

        "loss_d0": 2.0,
        "model_baseline": 0.0,
        "loss_repeats": [loss] * 3,
        "loss": loss,
        "raw_delta_loss": delta,

        "actual_gain": -delta,
        "strict_sign": _sign(delta),
        "interpretation": _preference(delta),
        "step_norm": 1.0 + correction,
        "correction_norm": correction,

        "near_zero_correction": correction < 1e-3,
        "norm_match_scale": scale if alpha is None else None,
        "model": {
            "undamped": model - 0.5 * (1 + correction) ** 2,
            "damping": 0.5 * (1 + correction) ** 2,

            "damped": model,
            "model_delta": model,
        },
        "gates": {
            "ratio": True,

            "model": True,
            "loss": accepted,
            "accepted": accepted,
            "rejected_by": None if accepted else "loss",
        },

        "applied_direction": "raw" if accepted else "d0",
        "applied_gain": gain,
        "applied_strict_sign": _sign(-gain),
        "applied_interpretation": _preference(-gain),
    }


def _measurements():
    """Generate every scale and down-only norm control with a common baseline."""
    arms = {
        arm: {label: _candidate(arm, a, label) for label, a in _labels(arm).items()}
        for arm in ARMS
    }

    interactions = {}
    for i, _ in enumerate(GRID):
        label = f"alpha_{i}"

        full, off, rest = (arms[arm][label]["raw_delta_loss"] for arm in ARMS)
        interactions[label] = {
            "status": "finite",
            "delta_loss_full_minus_components": full - off - rest,
        }

    return {
        "arms": arms,
        "baselines": {
            "theta": [3.0] * 3,
            "d0": [2.0] * 3,

            "model_d0": 0.0,
            "norm_d0": 1.0,
            "status": "finite",

            "numerical_failures": [],
        },
        "norm_matched_pairs": list(PAIRS),
        "loss_interaction": interactions,
    }


def _draw(result, name, offsets):
    """Attach synthetic projection and additivity checks to one geometry draw."""
    seed, step, phase = result["seed"], result["step"], result["phase"]
    reference = result["registration"]

    check = {
        "absolute_error": 0.0,
        "component_norm_sum": 1.0,
        "scaled_error": 0.0,
        "threshold": 0.001,

        "passed": True,
    }
    geometry_bytes = (
        f"synthetic geometry bytes {seed}/{step}/{phase}/{name}".encode()
    )

    return {
        "drawset": name,
        "status": "complete",
        "seed": seed,

        "step": step,
        "seeds": {"coupling": seed + offsets[0], "basis": seed + offsets[1]},
        "replay_checks": {key: {"passed": True} for key in ("loss", "gradient")},
        "split_checks": {
            **{k: dict(check) for k in ("masked_sum", "off_receivers", "residual")},

            "passed": True,
        },
        "source_checks": [{"group": group, "action_norm": 1.0} for group in GROUPS],
        "hvp_residual_resolution": 0.001,
        "residual_norms": {a: 1.0 for a in ARMS},

        "projected_residual_norms": {a: 0.5 for a in ARMS},
        "coverage": {
            "numerator": 1.0,
            "denominator": 4.0,
            "resolution_norm": 0.001,

            "eta_action": 0.25,
            "status": "resolved",
            "orthonormality_error": 0.0,
        },
        "selected_pairs": [["stem", "head"]],

        "coupling": [{"pair": ["stem", "head"], "value": 0.2}],
        "correction_additivity": {
            **check,
            "native_full_check": {
                **check,

                "comparison_space": "direction",
                "bitwise_equal": True,
            },
            "recovered_correction_check": {
                **check,

                "passed": False,
                "diagnostic_only": True,
            },
        },

        "correction_norms": {"full": 0.3, "off": 0.2, "rest": 0.4},
        "off_rest_dot": -0.055,
        "independent_flat_ad": {
            key: {"passed": True} for key in ("loss", "gradient", "hvp_d0")
        },

        "factored_geometry": {
            "measurement_schema": 2,
            "capture_sha256": result["capture_sha256"],
            "current_source_sha256": result["current_source_sha256"],

            "registration_sha256": reference["sha256"],
            "seed": seed,
            "step": step,
            "drawset": name,
            "seeds": {"coupling": seed + offsets[0], "basis": seed + offsets[1]},

            "filename": f"factored_{name}.pt",
            "sha256": _hash(geometry_bytes),
        },
        "measurements": _measurements(),
    }


def _result(seed, step, phase, registration, reference, thresholds):
    """Construct one state with both registered geometry draws."""
    roster = registration["capture_roster"]
    capture = next(r for r in roster if (r["seed"], r["step"]) == (seed, step))

    result = {
        "measurement_schema": 2,
        "phase": phase,
        "status": "complete",
        "requested_capture": capture["capture_path"],

        "seed": seed,
        "step": step,
        "capture_sha256": capture["capture_sha256"],
        "historical_source_sha256": capture["historical_source_sha256"],
        "current_source_sha256": registration["current_source_sha256"],

        "registration": {**reference, "phase": phase},
        "historical_probe_replay": False,
        "d0_recomputed": False,
        "device": "cpu",
        "dtype": "torch.float32",

        "runtime_flags": {},
        "environment": {},
        "environment_identity": dict(ENVIRONMENT),
        "capture_status": "complete",
        "technical_validation": "measured_requires_external_smoke_or_result_review",

        "state_preservation_check": {"passed": True},
        "thresholds": thresholds,
        "drawsets": {},
        "count_semantics": "unresolved is a subset of valid, not an additional outcome; steps/draws are not independent training seeds",
    }

    if phase == "smoke":
        result["loading_preflight"] = {
            "measurement_schema": 2,

            "status": "complete",
            "registration_sha256": reference["sha256"],
            "current_source_sha256": registration["current_source_sha256"],
            "environment_identity": dict(ENVIRONMENT),
            "capture_roster": registration["capture_roster"],

            "expected": 9,
            "attempted": 9,
            "valid": 9,
            "technical_failure": 0,
            "not_attempted": 0,

            "entries": [
                {**r, "status": "compatible_loaded", "state_preserved": True}
                for r in registration["capture_roster"]
            ],
            "device": "cpu",

            "hvp_run": False,
            "gradient_run": False,
            "training_run": False,

            "pretrained_requested": False,
        }
    else:
        result["loading_preflight"] = {
            "status": "bound_to_frozen_smoke",

            "smoke_results": registration["smoke_calibration"]["smoke_results"],
        }

    for name, offsets in DRAWS.items():
        result["drawsets"][name] = _draw(result, name, offsets)
    _recount(result)
    return result


def _status(result):
    """Bind a terminal status to the identity of the synthetic result."""
    fields = (
        "measurement_schema", "phase", "seed", "step", "requested_capture",
        "capture_sha256", "current_source_sha256", "registration",
    )

    status = {
        "schema": 1,
        "kind": f"residual_ablation_v2_{result['phase']}",
        "status": result["status"],

        "measurement_identity": {key: result[key] for key in fields},
    }
    if result["status"] != "complete":
        status["error"] = {"message": result.get("technical_error", "synthetic failure")}
    return status


def _write_run(path, result):
    """Write the scalar records and opaque bytes used to check geometry hashes."""
    path.mkdir(parents=True)
    (path / "results.json").write_bytes(_bytes(result))
    (path / "status.json").write_bytes(_bytes(_status(result)))

    for name, draw in result["drawsets"].items():
        if "factored_geometry" in draw:
            (path / f"factored_{name}.pt").write_bytes(
                f"synthetic geometry bytes {result['seed']}/{result['step']}/{result['phase']}/{name}".encode()
            )


def _capture(root, seed, step):
    """Record a unique path and checksum for a synthetic training state."""
    path = root / "captures" / f"seed_{seed}" / f"step_{step:06d}"
    return {
        "seed": seed,
        "step": step,

        "status": "bytes_checked_not_loaded",
        "capture_sha256": _hash(f"capture {seed}/{step}".encode()),
        "historical_source_sha256": "synthetic source",
        "capture_path": str(path),
    }


def _protocol(root):
    """Describe the complete synthetic capture roster in metadata only."""
    return {
        "measurement_schema": 2,

        "registration_phase": "smoke",
        "current_source_sha256": "a" * 64,
        "installed_source_root": "/synthetic/src",

        "environment_identity": dict(ENVIRONMENT),
        "capture_roster": [_capture(root, seed, step) for seed in SEEDS for step in STEPS],
        "historical_probe_replay": False,
        "d0_recomputed": False,
        "partition": list(GROUPS),

        "seeds": list(SEEDS),
        "steps": list(STEPS),
        "drawsets": {k: list(v) for k, v in DRAWS.items()},
        "alpha_grid": list(GRID),
        "lambda": 1.0,

        "coupling_probes": 10,
        "rank": 4,
        "power_iterations": 8,
        "tau": 0.1,
        "max_pairs": 3,

        "norm_ratio": 2.0,
        "tolerances": dict(TOLERANCES),
        "precision": "saved_runtime_float32_no_autocast_change",
        "cohorts": "smoke_and_final_separate;final_remeasures_all_nine_states",
    }


def _calibration(root, smoke):
    """Bind the final run to the calibration files and fixed thresholds."""
    smoke_path = root / "smoke-registration.json"
    smoke_path.write_bytes(_bytes(smoke))

    smoke_ref = _ref(smoke_path, smoke)
    thresholds = {
        "measurement_schema": 2,
        "source_sha256": "a" * 64,
        "capture_seed": 42,

        "capture_step": 60,
        "capture_sha256": smoke["capture_roster"][1]["capture_sha256"],
        "tolerances": dict(TOLERANCES),
        "gain_floor": 1e-4,
        "same_candidate_repeatability_spread": 0.0,

        "role": "technical_smoke_only_not_final_data",
        "smoke_registration_sha256": smoke_ref["sha256"],
        "environment_identity": dict(ENVIRONMENT),
    }
    smoke_result = _result(42, 60, "smoke", smoke, smoke_ref, thresholds)

    _write_run(root / "smoke", smoke_result)
    (root / "smoke" / "thresholds.json").write_bytes(_bytes(thresholds))
    binding = {
        "smoke_registration": smoke_ref,

        "thresholds": _ref(root / "smoke/thresholds.json", thresholds),
        "smoke_results": _ref(root / "smoke/results.json", smoke_result),
        "smoke_status": _ref(root / "smoke/status.json", _status(smoke_result)),
    }
    final = {**smoke, "registration_phase": "final", "smoke_calibration": binding}

    final_path = root / "final-registration.json"
    final_path.write_bytes(_bytes(final))
    return final, final_path, thresholds, smoke_result, binding


def build_bundle(tmp_path: Path) -> dict[str, Any]:
    """Build independent final results and their index in a temporary directory."""
    root = tmp_path / "inputs"

    root.mkdir()
    smoke = _protocol(root)
    final, final_path, thresholds, smoke_result, binding = _calibration(root, smoke)
    states, inputs = [], []
    final_ref = _ref(final_path, final)

    for seed in SEEDS:
        for step in STEPS:
            result = _result(seed, step, "final", final, final_ref, thresholds)
            path = root / f"s{seed}-t{step}"

            _write_run(path, result)
            geometry = {
                name: draw["factored_geometry"]["sha256"]
                for name, draw in result["drawsets"].items()
            }

            states.append(
                {
                    "seed": seed,

                    "step": step,
                    "status": "complete",
                    "reason": None,

                    "result": result,
                    "status_record": _status(result),
                    "geometry_sha256": geometry,
                }
            )

            inputs.append(
                {
                    "seed": seed,

                    "step": step,
                    "path": str(path),
                    "sha256": {
                        "results.json": _hash(_bytes(result)),

                        "status.json": _hash(_bytes(_status(result))),
                    },
                    "geometry_sha256": geometry,
                }
            )

    return {
        "schema": 1,
        "bundle": "residual_ablation_v2",
        "phase": "final",
        "registration": final,

        "thresholds": thresholds,
        "calibration": {
            "smoke_registration": smoke,
            "smoke_results": smoke_result,
            "smoke_status": _status(smoke_result),

            "geometry_sha256": {
                name: d["factored_geometry"]["sha256"]
                for name, d in smoke_result["drawsets"].items()
            },
        },

        "states": states,
        "provenance": {
            "registration": final_ref,

            "calibration": binding,
            "inputs": inputs,
        },
    }


def _seal_state_artifacts(bundle):
    """Update file hashes after changing the measurements under test."""
    indices = {(r["seed"], r["step"]): r for r in bundle["provenance"]["inputs"]}
    for state in bundle["states"]:
        index = indices[state["seed"], state["step"]]

        index["sha256"] = {
            "results.json": _hash(_bytes(state["result"])),
            "status.json": _hash(_bytes(state["status_record"])),
        }
        index["geometry_sha256"] = dict(state["geometry_sha256"])
