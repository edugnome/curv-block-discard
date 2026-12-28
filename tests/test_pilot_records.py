"""Validate frozen-state gains, calibration and source checksums from JSON files."""

from __future__ import annotations

import copy
import hashlib
import json
import math

# isort: split

from pathlib import Path
from typing import Any

import pytest

from off_block_hessian.analysis import pilot
from off_block_hessian.experiments.config import Exp11Config
from off_block_hessian.records import causal_pilot
from off_block_hessian.records.article import Record


def _write(path: Path, data: dict[str, Any]) -> None:
    """Write a synthetic pilot record and create its parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _candidate(gain: float, base: float = 0.0) -> dict[str, Any]:
    """Set the candidate loss from a specified raw gain."""
    return {"loss_d0": base, "loss": base - gain, "actual_gain": gain}


def _raw(seed: int, step: int) -> dict[str, Any]:
    """Create one state with a loss rejection and a ReLU preference reversal."""
    candidates = {
        "original": _candidate(-0.5),

        "gradient_refresh": _candidate(0.5),
        "curvature_refresh": _candidate(-1.0),
        "both_refresh": _candidate(0.0),
        **{f"scale_{i}": _candidate(0.0) for i in range(7)},
    }

    candidates["scale_6"] = _candidate(-0.5)
    candidates["original"]["original_gates"] = {
        "ratio": True,

        "model": True,
        "loss": False,
        "accepted": False,
        "rejected_by": "loss",
    }

    comparison = {
        "actual_gain": -0.5,
        "predicted_endpoint_slope": -2.0,
        "endpoint_slope": 1.0,
    }

    return {
        "seed": seed,
        "step": step,
        "capture_sha256": f"{seed * 1000 + step:064x}",
        "tests": {"architecture_intervention": "complete", "refresh": "complete"},

        "original_model_replay": {"passed": True},
        "production_acceptance_check": {"passed": True},
        "thresholds": _thresholds(),
        "native": {
            "candidates": candidates,

            "best_scale_gain": 0.0,
            "scale_control": [
                {
                    "alpha": alpha,

                    "candidate": f"scale_{i}",
                    "gain": candidates[f"scale_{i}"]["actual_gain"],
                }
                for i, alpha in enumerate((0, 0.03125, 0.0625, 0.125, 0.25, 0.5, 1))
            ],

            "comparison": comparison,
        },

        "interventions": {
            # Both losses rise, but the within-surrogate ranking flips.
            "relu": {
                "measurements": {"candidates": {"original": _candidate(0.5, 2.0)}}
            },

            "pool": {"measurements": {"candidates": {"original": _candidate(-0.5)}}},
        },
    }


def _thresholds() -> dict[str, Any]:
    """Build a fixed gain threshold and its repeatability measurements."""
    return {
        "schema": 1,

        "gain_floor": 0.0001,
        "tolerances": {"gain_floor": 0.0001, "atol": 1e-6},
        "calibration_capture_sha256": "a" * 64,
        "repeatability_error": 0.0,

        "repeats": {"d0": [0.0, 0.0, 0.0]},
        "role": "fixed_from_smoke",
        "this_repeatability_error": 0.0,
        "this_repeats": {"d0": [0.0, 0.0, 0.0]},
    }


def _reference(data: dict[str, Any], path: str) -> dict[str, Any]:
    """Compute expected refresh gains and surrogate shifts for a synthetic state."""
    original = data["native"]["candidates"]["original"]
    return {
        "seed": data["seed"],
        "step": data["step"],

        "path": path,
        "capture_sha256": data["capture_sha256"],
        "original_gain": original["actual_gain"],
        "original_gates": original["original_gates"],
        "best_scale_gain": 0.0,

        "comparison": data["native"]["comparison"],
        "refresh": {
            name: {"gain": gain, "extra_vs_scale": gain}
            for name, gain in (
                ("gradient_refresh", 0.5),

                ("curvature_refresh", -1.0),
                ("both_refresh", 0.0),
            )
        },

        "interventions": {
            "relu": {
                "gain": 0.5,

                "surrogate_base_loss_shift": 2.0,
                "surrogate_candidate_loss_shift": 1.0,
            },
            "pool": {
                "gain": -0.5,

                "surrogate_base_loss_shift": 0.0,
                "surrogate_candidate_loss_shift": 0.0,
            },
        },
    }


@pytest.fixture
def run_root(tmp_path: Path) -> Path:
    """Stage one primary run per state and the corresponding cohort summary."""
    root = tmp_path / "causal_pilot_run"
    refs = []

    for seed in (42, 43, 44):
        for step in (20, 60, 200):
            data = _raw(seed, step)
            rel = f"science-v2/probes/s{seed}_t{step}_main"
            directory = root / rel

            _write(directory / "results.json", data)
            _write(directory / "thresholds.json", data["thresholds"])
            _write(directory / "status.json", {"status": "complete"})

            _write(
                directory / "provenance.json",
                {
                    "source": {"sha256": "b" * 64},

                    "capture_manifest": {
                        "seed": seed,
                        "step": step,

                        "sha256": data["capture_sha256"],
                        "provenance": {"source": {"sha256": "b" * 64}},
                    },
                },
            )

            refs.append(_reference(data, f"results/{root.name}/{rel}"))
    _write(
        root / "verification/v2-complete-cohort-summary.json",
        {
            "complete_fixed_cohort": True,

            "n_primary": len(refs),
            "missing_primary": [],
            "source_sha256": ["b" * 64],

            "rows": refs,
        },
    )
    return root


def _change(path: Path, change: Any) -> None:
    """Rewrite just the specified JSON record."""
    data = json.loads(path.read_text())
    change(data)
    _write(path, data)


def test_export_is_derived_from_primary_json_with_hashed_provenance(
    run_root: Path,
) -> None:
    """Reconcile each exported receipt with the exact bytes of its primary inputs."""
    bundle = causal_pilot.export_cohort(run_root)
    provenance = bundle["provenance"]

    summary = json.loads((run_root / causal_pilot._SUMMARY).read_text())
    assert len(bundle["rows"]) == len(provenance["inputs"]) == len(summary["rows"])
    assert [provenance["source_sha256"]] == summary["source_sha256"]

    for record in provenance["inputs"]:
        folder = run_root / record["path"]
        expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        assert record["sha256"] == expected


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d["rows"].pop(),
        lambda d: d["rows"].append(copy.deepcopy(d["rows"][0])),

        lambda d: d["rows"][0].update(seed=45),
    ],
)
def test_export_rejects_bad_primary_cohorts(run_root: Path, mutation: Any) -> None:
    """Reject omissions, repeated states and seeds outside the cohort."""
    _change(run_root / "verification/v2-complete-cohort-summary.json", mutation)

    with pytest.raises(ValueError):
        causal_pilot.export_cohort(run_root)


def _change_refresh(row):
    """Make the recorded refresh gain inconsistent with its measured losses."""
    row["native"]["candidates"]["gradient_refresh"]["actual_gain"] = 0.6


def _change_gate(row):
    """Flip the loss gate while leaving the candidate measurements intact."""
    row["native"]["candidates"]["original"]["original_gates"]["loss"] = True


_INVALID_RUNS = [
    ("status.json", lambda d: d.update(status="incomplete")),
    ("provenance.json", lambda d: d["source"].update(sha256="c" * 64)),
    ("provenance.json", lambda d: d["capture_manifest"].update(seed=43)),

    ("results.json", _change_refresh),
    ("results.json", lambda d: d["native"].update(best_scale_gain=1.0)),
    ("results.json", lambda d: d["native"]["comparison"].update(endpoint_slope=math.nan)),
    ("results.json", _change_gate),
]


@pytest.mark.parametrize("file, mutation", _INVALID_RUNS)
def test_export_rejects_inconsistent_primary_records(
    run_root: Path, file: str, mutation: Any
) -> None:
    """Reject an inconsistent status, capture, gain or gate."""
    _change(run_root / "science-v2/probes/s42_t20_main" / file, mutation)

    with pytest.raises(ValueError):
        causal_pilot.export_cohort(run_root)


_MIXED_CALIBRATION = [
    ("gain_floor", 0.001),
    ("calibration_capture_sha256", "d" * 64),
    ("tolerances", {"gain_floor": 0.0001, "atol": 1e-5}),
]


@pytest.mark.parametrize("field, value", _MIXED_CALIBRATION)
def test_export_rejects_mixed_frozen_thresholds(
    run_root: Path, field: str, value: Any
) -> None:
    """All primary states must share one calibration."""
    directory = run_root / "science-v2/probes/s43_t60_main"

    _change(directory / "thresholds.json", lambda d: d.update({field: value}))
    _change(
        directory / "results.json", lambda d: d["thresholds"].update({field: value})
    )

    with pytest.raises(ValueError):
        causal_pilot.export_cohort(run_root)


def test_export_checks_embedded_thresholds_against_the_sidecar(run_root: Path) -> None:
    """The published threshold must agree with the value used for the measurement."""
    path = run_root / "science-v2/probes/s43_t60_main/thresholds.json"
    _change(path, lambda d: d.update(gain_floor=0.001))
    with pytest.raises(ValueError):
        causal_pilot.export_cohort(run_root)


def test_export_does_not_trust_a_stale_verified_summary(run_root: Path) -> None:
    """Check measured gains even when the summary declares the cohort complete."""
    _change(
        run_root / "verification/v2-complete-cohort-summary.json",
        lambda d: d["rows"][0].update(original_gain=1.0),
    )

    with pytest.raises(ValueError):
        causal_pilot.export_cohort(run_root)


def test_only_the_verified_primary_paths_are_observations(run_root: Path) -> None:
    """Ignore duplicate measurements outside the selected primary paths."""
    expected = causal_pilot.export_cohort(run_root)["rows"]
    _write(run_root / "science-v2/probes/s42_t60_repeat/results.json", _raw(42, 60))
    _write(run_root / "science/probes/s42_t60_main/results.json", _raw(42, 60))
    assert causal_pilot.export_cohort(run_root)["rows"] == expected


def test_render_revalidates_gains_and_complete_cohort(run_root: Path) -> None:
    """Reject a changed gain or incomplete cohort before counting preferences."""
    bundle = causal_pilot.export_cohort(run_root)
    bundle["rows"][0]["interventions"]["pool"]["actual_gain"] = 7.0
    with pytest.raises(ValueError):
        pilot.calibrated_preferences(bundle)

    bundle = causal_pilot.export_cohort(run_root)
    bundle["rows"].pop()
    with pytest.raises(ValueError):
        pilot.calibrated_preferences(bundle)


def test_reconstruction_records_the_input_files(run_root: Path) -> None:
    """Distinguish a scalar reconstruction from independent verification."""
    path = run_root / causal_pilot._SUMMARY
    reference = json.loads(path.read_text())

    path.unlink()
    probes = run_root / "science-v2/probes"
    primary = sorted(p.relative_to(run_root) for p in probes.iterdir())
    summary = causal_pilot.reconstruct_summary(run_root, primary)

    for key in ("complete_fixed_cohort", "n_primary", "missing_primary", "source_sha256"):
        assert summary[key] == reference[key]
    assert summary["packaging"]["kind"] == "scalar_reconstruction"
    assert summary["packaging"]["independent_gpu_verification"] is False
    assert [r["path"] for r in summary["packaging"]["inputs"]] == [p.as_posix() for p in primary]

    _write(path, summary)
    bundle = causal_pilot.export_cohort(run_root)
    assert len(bundle["rows"]) == len(primary)
    assert bundle["provenance"]["summary"]["kind"] == "scalar_reconstruction"
    assert bundle["provenance"]["summary"]["independent_gpu_verification"] is False


def test_reconstruct_summary_requires_explicit_complete_primary_selection(
    run_root: Path,
) -> None:
    """Reject partial, duplicate and out-of-tree primary selections."""
    probes = run_root / "science-v2/probes"
    primary = sorted(p.relative_to(run_root) for p in probes.iterdir())

    with pytest.raises(ValueError):
        causal_pilot.reconstruct_summary(run_root, primary[:-1])

    with pytest.raises(ValueError):
        causal_pilot.reconstruct_summary(run_root, primary + primary[:1])
    with pytest.raises(ValueError):
        causal_pilot.reconstruct_summary(run_root, [Path("../outside")])


@pytest.mark.parametrize(("gain", "passed"), [(0.0, True), (-math.ulp(1.0), False)])
def test_loss_gate_accepts_ties_without_slack(run_root: Path, gain: float, passed: bool) -> None:
    """The loss gate accepts a tie and rejects even a loss increase below the reporting floor."""
    bundle = causal_pilot.export_cohort(run_root)
    native = bundle["rows"][0]["native"]

    unit = native["scale_control"][-1]
    unit["gain"] = gain
    native["candidates"][unit["candidate"]] = _candidate(gain)
    original = native["candidates"]["original"]
    original.update(_candidate(gain))

    gates = original["original_gates"]
    gates.update(loss=passed, accepted=passed, rejected_by=None if passed else "loss")
    counts = pilot.calibrated_preferences(bundle)
    assert counts["loss_rejections"] == len(bundle["rows"]) - int(passed)

    gates.update(loss=not passed, accepted=not passed, rejected_by="loss" if passed else None)
    with pytest.raises(ValueError):
        causal_pilot.validated_rows(bundle)


def _hook_case() -> tuple[Record, dict[pilot.Checkpoint, pilot.Refresh]]:
    """Build a complete single-checkpoint control on the closed agreement bounds."""
    native = _raw(3, 5)["native"]
    original = native["candidates"]["original"]
    fixed = dict(relu=original, pool=original)
    probe = pilot.refresh(native, fixed, 0.25, 0.125)

    derivatives = dict(loss=1e-4, gradient=1e-4, d0=1e-3, correction=1e-3, random=1e-3)
    jet = {
        name: dict(reference_norm=2.0, error_norm=1e-6 + relative * 2.0)
        for name, relative in derivatives.items()
    }

    modes = ("native", "sham", "relu", "pool", "both")
    checks = {mode: copy.deepcopy(jet) for mode in modes}
    matched = 2 * len(causal_pilot.REFRESH)
    rays = 2 * len(Exp11Config().t_grid)
    losses = len(native["candidates"]) + matched + rays

    row = dict(seed=3, step=5, checks=checks, max_sham_loss_error=1e-6, losses_checked=losses)
    return row, {(3, 5): probe}


_JET_CASES = [
    ("native", "loss"), ("sham", "gradient"), ("relu", "d0"),
    ("pool", "correction"), ("both", "random"),
]


@pytest.mark.parametrize(("mode", "name"), _JET_CASES)
def test_hook_summary_checks_jet_limits(mode: str, name: str) -> None:
    """One representable increment above the relevant jet bound must fail."""
    row, probes = _hook_case()
    summary = pilot.hook_summary([row], probes)

    assert summary["losses_checked"] == row["losses_checked"]
    assert summary["max_loss_error"] == row["max_sham_loss_error"]

    check = row["checks"][mode][name]
    check["error_norm"] = math.nextafter(check["error_norm"], math.inf)
    with pytest.raises(ValueError):
        pilot.hook_summary([row], probes)


@pytest.mark.parametrize("reference", [math.inf, math.nan, -1e-6, False])
def test_hook_summary_rejects_invalid_reference_norms(reference: float) -> None:
    """Reject invalid reference norms even when the measured error is zero."""
    row, probes = _hook_case()
    error = 1e50 if reference == math.inf else 0.0

    for jet in row["checks"].values():
        jet["gradient"].update(reference_norm=reference, error_norm=error)
    with pytest.raises(ValueError):
        pilot.hook_summary([row], probes)


_INVALID_CONTROLS = {
    "empty": lambda row: row.update(losses_checked=0),
    "incomplete": lambda row: row.update(losses_checked=row["losses_checked"] - 1),
    "float count": lambda row: row.update(losses_checked=float(row["losses_checked"])),

    "sham disagreement": lambda row: row.update(max_sham_loss_error=math.nextafter(1e-6, math.inf)),
    "boolean sham error": lambda row: row.update(max_sham_loss_error=False),
    "missing sham": lambda row: row["checks"].pop("sham"),
    "missing product": lambda row: row["checks"]["pool"].pop("random"),

    "boolean loss error": lambda row: row["checks"]["sham"]["loss"].update(error_norm=False),
    "negative error": lambda row: row["checks"]["both"]["d0"].update(error_norm=-1e-6),
    "changed reference": lambda row: row["checks"]["relu"]["correction"].update(reference_norm=4.0),
}


@pytest.mark.parametrize("corrupt", _INVALID_CONTROLS.values(), ids=_INVALID_CONTROLS)
def test_hook_summary_requires_complete_controls(corrupt: Any) -> None:
    """Require every candidate, both rays and the same reference for each intervention."""
    row, probes = _hook_case()
    corrupt(row)

    with pytest.raises(ValueError):
        pilot.hook_summary([row], probes)


_GAINS = [(-0.00011, -1), (-0.0001, 0), (0.0, 0), (0.0001, 0), (0.00011, 1)]


@pytest.mark.parametrize(("gain", "expected"), _GAINS)
def test_rank_uses_a_closed_gain_floor(gain: float, expected: int) -> None:
    """The preference band includes both boundary values."""
    assert pilot._rank(gain, 0.0001) == expected
