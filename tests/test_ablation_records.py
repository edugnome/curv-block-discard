"""Check residual measurements, including rejected and unavailable steps."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from off_block_hessian.analysis import pilot_ablation, residual_ablation
from off_block_hessian.reporting.exports import export_residual_contrasts
from off_block_hessian.reporting.residual_ablation import export_ablation
from tests import residual_records as records


@pytest.fixture
def bundle(tmp_path):
    """Provide independent calibration and final runs for each test."""
    return records.build_bundle(tmp_path)


def _draw_slots():
    """Count the registered scale and pair candidates in one draw."""
    return sum(len(records._labels(arm)) for arm in records.ARMS)


def test_complete_raw_applied_counts_and_seed_hierarchy(bundle):
    """Count each candidate once and distinguish raw changes from fallbacks."""
    original = copy.deepcopy(bundle)
    rows = list(residual_ablation.candidate_rows(bundle))
    summary = residual_ablation.ablation_summary(bundle)
    assert bundle == original

    identities = {
        (r["seed"], r["step"], r["drawset"], r["arm"], r["candidate"]) for r in rows
    }
    expected = len(bundle["states"]) * len(records.DRAWS) * _draw_slots()
    assert len(rows) == len(identities) == expected

    for key in ("counts", "raw_counts", "applied_counts"):
        assert summary[key]["valid"] == expected

    floor = bundle["thresholds"]["gain_floor"]
    unresolved = sum(abs(r["raw_delta_loss"]) <= floor for r in rows)
    fallback = sum(abs(r["applied_gain"]) <= floor for r in rows)

    assert summary["raw_counts"]["unresolved"] == unresolved
    assert summary["applied_counts"]["unresolved"] == fallback
    assert summary["per_seed"]["42"]["primary"]["off"]["raw"]["harm"] == len(records.STEPS)
    assert summary["drawsets"][0]["matched"]["full__off"]["left_minus_right"] < 0


@pytest.mark.parametrize("case", [
    "smoke", "source", "registration_hash", "requested_capture", "environment",
    "threshold", "calibration", "missing_state", "duplicate_state",
    "draw_roster", "candidate_roster", "raw_count", "applied_count",

    "gain", "gate", "geometry_identity", "geometry_receipt", "nan", "action",
])
def test_rejects_inconsistent_measurements(bundle, case):
    """Reject a corrupted identity, measurement, receipt or derived quantity."""
    result = bundle["states"][0]["result"]
    draw = result["drawsets"]["primary"]

    row = draw["measurements"]["arms"]["off"]["alpha_6"]
    if case == "smoke":
        result["phase"] = "smoke"

    elif case == "source":
        result["current_source_sha256"] = "c" * 64
    elif case == "registration_hash":
        result["registration"]["sha256"] = "c" * 64

    elif case == "requested_capture":
        result["requested_capture"] = "/wrong/capture"
    elif case == "environment":
        result["environment_identity"]["sys_prefix"] = "/wrong/env"

    elif case == "threshold":
        result["thresholds"] = {**result["thresholds"], "gain_floor": 1.0}
    elif case == "calibration":
        bundle["calibration"]["smoke_results"]["loading_preflight"]["valid"] = 8

    elif case == "missing_state":
        bundle["states"].pop()
    elif case == "duplicate_state":
        bundle["states"][-1] = copy.deepcopy(bundle["states"][0])

    elif case == "draw_roster":
        result["drawsets"].pop("sensitivity")
    elif case == "candidate_roster":
        draw["measurements"]["arms"]["off"].pop("alpha_6")

    elif case == "raw_count":
        result["raw_counts"]["off"]["valid"] -= 1
    elif case == "applied_count":
        draw["measurements"]["applied_counts"]["off"]["unresolved"] -= 1

    elif case == "gain":
        row["actual_gain"] = row["raw_delta_loss"]
    elif case == "gate":
        row["gates"]["accepted"] = True

    elif case == "geometry_identity":
        draw["factored_geometry"]["registration_sha256"] = "c" * 64
    elif case == "geometry_receipt":
        bundle["states"][0]["geometry_sha256"]["primary"] = "c" * 64

    elif case == "nan":
        row["raw_delta_loss"] = float("nan")
    elif case == "action":
        draw["coverage"]["eta_action"] = 1.0

    if case != "nan":
        records._seal_state_artifacts(bundle)
    with pytest.raises(ValueError):
        residual_ablation.ablation_summary(bundle)


def _fail_state(state, reason):
    """Mark the state and its status record as failed for the same reason."""
    state.update(status="technical_failure", reason=reason)
    state["result"].update(status="technical_failure", technical_error=reason)
    state["result"].pop("thresholds", None)
    state["status_record"] = records._status(state["result"])


def _unattempted(arm):
    """Retain the complete roster on a draw that failed before measurement."""
    fields = ("status", "raw_status", "applied_status")
    statuses = dict.fromkeys(fields, "not_attempted")
    rows = {}

    for label, alpha in records._labels(arm).items():
        kind = "scale" if alpha is not None else "matched_down_only"
        rows[label] = {**statuses, "alpha": alpha, "kind": kind}
    return rows


def test_not_attempted_draw_has_no_geometry_obligation(bundle):
    """Count unattempted draws in the roster even when geometry is absent."""
    state = bundle["states"][0]
    _fail_state(state, "synthetic early failure")

    state["result"].update(
        capture_status="technical_failure", dtype=None, runtime_flags=None
    )

    for draw in state["result"]["drawsets"].values():
        identity = {key: draw[key] for key in ("drawset", "seed", "step", "seeds")}
        draw.clear()
        arms = {arm: _unattempted(arm) for arm in records.ARMS}

        draw.update(
            **identity, status="not_attempted", measurements={"arms": arms},
            not_run_reason="blocked_by_prior_technical_failure",
        )
    state["geometry_sha256"].clear()

    records._recount(state["result"])
    records._seal_state_artifacts(bundle)
    summary = residual_ablation.ablation_summary(bundle)

    assert summary["raw_counts"]["not_attempted"] == len(records.DRAWS) * _draw_slots()
    assert summary["drawsets"][0]["coverage"] is None
    assert summary["per_seed"]["42"]["primary"]["off"]["raw"]["not_attempted"] == 1


def test_overflow_model_retains_finite_raw_loss_but_not_applied_zero(bundle):
    """Mark applied gain as undefined when the model overflows, even if the raw loss is finite."""
    state = bundle["states"][0]
    _fail_state(state, "synthetic model overflow")

    draw = state["result"]["drawsets"]["primary"]
    draw.update(status="technical_failure", technical_error="model overflow")
    row = draw["measurements"]["arms"]["off"]["alpha_6"]

    row.update(
        status="technical_failure",
        applied_status="technical_failure",
        model={"undamped": None, "damped": None, "damping": 0.72, "model_delta": None},
        applied_gain=None,

        applied_direction=None,
        gates_status="unavailable_technical_failure",
        numerical_failures=["model.damped: nonfinite inf"],
        technical_error="model overflow",
    )

    row.pop("gates")
    records._recount(state["result"])
    records._seal_state_artifacts(bundle)
    summary = residual_ablation.ablation_summary(bundle)
    assert summary["raw_counts"]["valid"] == len(bundle["states"]) * len(records.DRAWS) * _draw_slots()

    assert summary["counts"]["technical_failure"] == 1
    assert summary["applied_counts"]["technical_failure"] == 1
    primary = summary["drawsets"][0]["primary"]["off"]
    assert primary["raw_delta_loss"] > 0 and primary["applied_gain"] is None
    assert summary["per_seed"]["42"]["primary"]["off"]["raw"]["harm"] == len(records.STEPS)


def test_undefined_action_and_diagnostic_only_recovery_do_not_become_failures(bundle):
    """Keep a measured step valid when a zero denominator leaves its action fraction undefined."""
    coverage = bundle["states"][0]["result"]["drawsets"]["primary"]["coverage"]
    coverage.update(
        status="zero_denominator",

        numerator=None,
        denominator=0.0,
        eta_action=None,
        orthonormality_error=None,
    )

    records._seal_state_artifacts(bundle)
    summary = residual_ablation.ablation_summary(bundle)
    assert summary["drawsets"][0]["coverage"]["eta_action"] is None


def test_exact_artifact_bytes_and_output_guards(bundle, tmp_path):
    """Reconcile exported counts and reject a changed geometry file before writing."""
    registration = Path(bundle["provenance"]["registration"]["path"])
    thresholds = Path(bundle["registration"]["smoke_calibration"]["thresholds"]["path"])

    runs = {
        (r["seed"], r["step"]): Path(r["path"]) for r in bundle["provenance"]["inputs"]
    }
    output = tmp_path / "export"
    counts = export_ablation(registration, thresholds, runs, output)

    exported = json.loads((output / "results.json").read_text())
    rows = (output / "candidates.jsonl").read_text().splitlines()
    assert counts["states"] == len(exported["states"]) == len(runs)
    assert counts["drawsets"] == len(runs) * len(records.DRAWS)
    assert counts["candidates"] == len(rows) == counts["drawsets"] * _draw_slots()

    geometry = next(iter(runs.values())) / "factored_primary.pt"
    geometry.write_bytes(b"changed bytes, never unpickle")
    with pytest.raises(ValueError):
        export_ablation(registration, thresholds, runs, tmp_path / "never")
    assert not (tmp_path / "never").exists()


def test_bound_smoke_artifact_mutation_is_rejected_before_outputs(bundle, tmp_path):
    """Even a whitespace change invalidates the signed calibration bytes."""
    registration = Path(bundle["provenance"]["registration"]["path"])
    thresholds = Path(bundle["registration"]["smoke_calibration"]["thresholds"]["path"])

    thresholds.write_bytes(thresholds.read_bytes() + b" ")
    runs = {
        (r["seed"], r["step"]): Path(r["path"]) for r in bundle["provenance"]["inputs"]
    }

    with pytest.raises(ValueError):
        export_ablation(registration, thresholds, runs, tmp_path / "never")
    assert not (tmp_path / "never").exists()


def test_incomplete_state_cohort_leaves_no_export(bundle, tmp_path):
    """Reject a missing state before creating an output directory."""
    folder = tmp_path / "reporting" / "residual_ablation_v2"
    folder.mkdir(parents=True)
    bundle["states"].pop()
    (folder / "results.json").write_bytes(records._bytes(bundle))

    output = tmp_path / "out"
    with pytest.raises(ValueError):
        export_residual_contrasts(tmp_path, output)
    assert not output.exists()


def _scalar_geometry_bundle():
    """Generate a complete set of scalar projection and Gram measurements."""
    from itertools import product

    native = {"status": "resolved", "max_entry_error": 1e-5, "eta_action": 0.4}
    factor = {
        "status": "available",

        "raw_columns": 30,
        "retained_columns": 28,
        "gram_spectral_error": 0.0002,

        "gram_eigen_min": 0.9999,
        "gram_eigen_max": 1.0002,
        "gram_condition": 1.0003,
        "map_relative_difference": 0.00025,
    }

    rows = []
    for seed, step, draw in product(records.SEEDS, records.STEPS, records.DRAWS):
        identity = {"seed": seed, "step": step, "drawset": draw}
        rows.append({**identity, "native_screen": native, "represented_factor": factor})
    return {"rows": rows}


def test_relocated_reporting_uses_scalar_bundle_without_original_files(
    bundle, tmp_path, monkeypatch
):
    """Generate tables and contrasts from the relocated scalar bundle alone."""
    from off_block_hessian.reporting.config import DataPaths
    from off_block_hessian.reporting.loader import load

    relocated = tmp_path / "relocated"
    paths = DataPaths(relocated / "reporting")
    path = paths.get("residual_ablation_v2")
    path.parent.mkdir(parents=True)
    path.write_bytes(records._bytes(bundle))

    geometry_path = paths.get("residual_basis_geometry")
    geometry_path.parent.mkdir(parents=True)
    geometry_path.write_bytes(records._bytes(_scalar_geometry_bundle()))
    original_open = Path.open

    def scalar_only_open(self, *args, **kwargs):
        """Reject attempts to read files outside the relocated bundle."""
        if not self.resolve().is_relative_to(relocated):
            pytest.fail(f"reporting opened an original input file: {self}")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", scalar_only_open)
    measurements = load(paths, "residual_ablation_v2")
    geometry = load(paths, "residual_basis_geometry")

    assert residual_ablation.ablation_summary(measurements)["states"] == len(bundle["states"])
    limits = pilot_ablation.basis_extremes(geometry)
    assert limits["gram_min"] <= limits["gram_max"]

    counts = export_residual_contrasts(relocated, relocated / "generated")
    assert counts["matched_full_rest"] == len(bundle["states"]) * len(records.DRAWS)
    assert counts["scale"] == counts["matched_full_rest"] * len(records.GRID)


def test_overflow_baseline_keeps_raw_validity_separate_from_joint_norm_model(bundle):
    """Keep the measured loss when the baseline model and norm overflow."""
    state = bundle["states"][0]
    _fail_state(state, "synthetic baseline overflow")
    draw = state["result"]["drawsets"]["primary"]

    draw.update(status="technical_failure", technical_error="baseline overflow")
    baselines = draw["measurements"]["baselines"]
    baselines.update(
        model_d0=None,
        norm_d0=None,

        status="technical_failure",
        numerical_failures=["model_d0: nonfinite inf", "norm_d0: nonfinite inf"],
    )

    for rows in draw["measurements"]["arms"].values():
        for row in rows.values():
            row.update(
                status="technical_failure",
                applied_status="technical_failure",

                model_baseline=None,
                step_norm=None,
                near_zero_correction=None,
                model={
                    "undamped": None,

                    "damped": None,
                    "damping": None,
                    "model_delta": None,
                },
                applied_gain=None,

                applied_direction=None,
                numerical_failures=list(baselines["numerical_failures"]),
                technical_error="baseline overflow",
                gates_status="unavailable_technical_failure",
            )

            row.pop("gates")
    records._recount(state["result"])
    records._seal_state_artifacts(bundle)
    summary = residual_ablation.ablation_summary(bundle)
    assert summary["raw_counts"]["valid"] == len(bundle["states"]) * len(records.DRAWS) * _draw_slots()

    assert (
        summary["counts"]["technical_failure"]
        == summary["applied_counts"]["technical_failure"]
        == _draw_slots()
    )

    assert (
        summary["drawsets"][0]["matched"]["full__off"]["status"] == "norm_unavailable"
    )


def test_incomplete_raw_grid_is_not_an_oracle_over_the_finite_subset(bundle):
    """Require a complete grid of losses before reporting its minimum."""
    state = bundle["states"][0]
    _fail_state(state, "synthetic partial loss failure")
    draw = state["result"]["drawsets"]["primary"]

    draw.update(status="technical_failure", technical_error="loss failure")
    row = draw["measurements"]["arms"]["off"]["alpha_6"]
    row.update(
        status="technical_failure",
        raw_status="technical_failure",

        applied_status="technical_failure",
        loss=None,
        loss_repeats=[None] * 3,
        raw_delta_loss=None,
        actual_gain=None,

        applied_gain=None,
        applied_direction=None,
        technical_error="nonfinite loss",
        numerical_failures=["loss[0]: nonfinite nan"],
    )

    row.pop("gates")
    draw["measurements"]["loss_interaction"]["alpha_6"] = {
        "status": "technical_unavailable"
    }

    records._recount(state["result"])
    records._seal_state_artifacts(bundle)
    summary = residual_ablation.ablation_summary(bundle)

    assert (
        summary["drawsets"][0]["scale_min"]["off"]["status"]
        == "unavailable_incomplete_raw_grid"
    )
    assert summary["raw_counts"]["technical_failure"] == 1


def test_measured_alpha_zero_loss_variation_is_retained(bundle):
    """Keep measured loss differences even when the correction is exactly zero."""
    import torch

    from off_block_hessian.experiments.residual_ablation import measure_candidates
    d0 = torch.full((6,), 0.1)
    zero = torch.zeros_like(d0)
    solved = {arm: {"delta": zero, "direction": d0} for arm in records.ARMS}
    calls = 0

    def noisy_loss(_direction: torch.Tensor) -> float:
        """Simulate a small repeatability shift after the two baseline triplets."""
        nonlocal calls
        calls += 1

        if calls <= 3:
            return 3.0
        return 2.0 if calls <= 6 else 2.0 + 1e-7

    measured = measure_candidates(
        d0, -d0, zero, lambda _: zero, solved, noisy_loss,
        floor=1e-4, reverse_order_check=True,
    )
    state = bundle["states"][0]

    draw = state["result"]["drawsets"]["primary"]
    draw["measurements"] = measured
    draw["correction_norms"] = dict.fromkeys(records.ARMS, 0.0)
    records._recount(state["result"])
    records._seal_state_artifacts(bundle)

    summary = residual_ablation.ablation_summary(bundle)
    rows = list(residual_ablation.candidate_rows(bundle))
    row = measured["arms"]["full"]["alpha_0"]

    assert len(rows) == summary["raw_counts"]["valid"]
    assert row["correction_norm"] == 0
    assert row["raw_delta_loss"] == pytest.approx(1e-7)

    assert row["strict_sign"] == "harm"
    assert row["interpretation"] == "unresolved_preference"
    assert row["applied_gain"] == 0.0
    assert row["gates"]["accepted"] is False
    assert row["raw_delta_loss"] in [r["raw_delta_loss"] for r in rows]


@pytest.mark.parametrize("field", ["seed", "step"])
def test_state_identities_require_canonical_integers(bundle, field):
    """Reject floats that compare equal to integer state identifiers."""
    state = bundle["states"][0]
    state[field] = float(state[field])

    with pytest.raises(ValueError):
        residual_ablation.validated_ablation(bundle)


def _vary_contrast_repeats(bundle):
    """Give each comparison unique bounds, some reversing the first preference."""
    expected: dict[tuple[int, int, str, float | None], tuple[float, list[float]]] = {}
    for state in bundle["states"]:
        for name, draw in state["result"]["drawsets"].items():
            arms = draw["measurements"]["arms"]

            for i, alpha in enumerate((*records.GRID, None)):
                label = f"alpha_{i}" if alpha is not None else "matched_full__rest"
                full = arms["full"][label]["loss_repeats"]
                rest = arms["rest"][label]["loss"]

                spread = (len(expected) + 1) * 1e-4
                full[1] -= 2 * spread
                full[2] -= spread
                key = state["seed"], state["step"], name, alpha
                expected[key] = full[0] - rest, [full[1] - rest, full[0] - rest]

    records._seal_state_artifacts(bundle)
    return expected


def test_contrast_grid_preserves_repeats_by_state_and_draw(bundle):
    """Use the first losses for preferences and all repeats for the bounds."""
    expected = _vary_contrast_repeats(bundle)
    rows = list(residual_ablation.residual_contrast_rows(bundle))
    for row in rows:
        assert row["status"] == "finite"

        if row["type"] == "matched_full_rest":
            assert "alpha" not in row and "j" not in row
        else:
            assert row["type"] == "scale" and row["alpha"] in records.GRID

        key = row["seed"], row["step"], row["drawset"], row.get("alpha")
        assert (row["y"], row["envelopes"]["y"]) == expected.pop(key)
    assert not expected

    units = [row for row in rows if row.get("alpha") == 1]
    assert any(row["envelopes"]["y"][0] < 0 < row["y"] for row in units)
    summary = residual_ablation.summarise_contrasts(rows)

    for name in records.DRAWS:
        assert summary[name]["all_states"]["total"] == len(bundle["states"])

        for seed in records.SEEDS:
            counts = summary[name][str(seed)]
            assert counts["total"] == counts["off_harm"] == len(records.STEPS)
            assert counts["full_over_rest"] == 0
