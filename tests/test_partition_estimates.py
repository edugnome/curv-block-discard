"""Check paired partition estimates and the simultaneous crossing rule."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from off_block_hessian.reporting.crossing import crossing_summary


def marginal(point):
    """Centre a marginal interval on the given synthetic estimate."""
    return {
        "estimate": point,
        "bootstrap_mc_se": 0.01,

        "percentile_95": [point - 0.02, point + 0.02],
        "half_width": 0.02,
        "descriptive_half_width_target": 0.03,
        "target_met": True,
    }


def _cell(c: dict[str, Any]) -> dict[str, Any]:
    """Set equal diagonal norms and choose full norms for a strict crossing."""
    partitions, pooled = {}, {}

    for name, count, point in (
        ("stage", 6, 1.2),
        ("layer", 22 if c["model"] == "resnet18" else 19, 0.8),
    ):
        diag = [1.0] * count

        full = count * count / point
        pooled[name] = {"diag_sq": diag, "full_sq": full}

        partitions[name] = {
            "S": marginal(point),
            "Phi": marginal(1 - count / full),
            "Phi_sep": marginal(1 - 1 / count),
        }

    screen = {
        key: [value - 0.03, value + 0.03]
        for key, value in (("S_stage", 1.2), ("S_layer", 0.8), ("DeltaS", 0.4))
    }

    return dict(
        c,
        status="complete",
        complete_pairs=30,
        reasons=[],

        crossing="resolved_crossing",
        partitions=partitions,
        pooled_components=pooled,
        DeltaS=marginal(0.4),
        screen_95=screen,

        jackknife={
            p: {"unavailable": "Synthetic renderer fixture"}
            for p in ("stage", "layer", "DeltaS")
        },
    )


def _comparison(cell):
    """The two synthetic batches have identical partition statistics."""
    return {
        "seed": cell["seed"], "model": cell["model"],

        "B1_minus_B0_S": {"stage": 0.0, "layer": 0.0},
        "B1_minus_B0_DeltaS": 0.0,
    }


def _analysis_family(protocol, roster):
    """Pair the stage and layer limits with the corresponding fixed deviations."""
    cells = [_cell(c) for c in roster]
    intervals = [bounds for cell in cells for bounds in cell["screen_95"].values()]
    fixed_sd = [0.01] * len(intervals)

    return {
        "complete": True,
        "statistics": protocol["statistics"],

        "cells": cells,
        "family": {
            "status": "available",

            "metrics": [
                f"{c['id']}:{key}"
                for c in roster
                for key in ("S_stage", "S_layer", "DeltaS")
            ],

            "intervals": intervals,
            "fixed_sd": fixed_sd,

            "critical_value": 3.0,
        },
        "input_comparisons": [_comparison(c) for c in roster if c["batch"] == "B0"],
    }


@pytest.fixture
def crossing() -> dict[str, Any]:
    """Construct a paired cohort with consistent marginal and family intervals."""
    from off_block_hessian.experiments.crossing.measure import ADAPTATION
    from off_block_hessian.experiments.crossing.verify import manifest_contract, roster

    checkpoints = []
    for seed in (42, 43, 44):
        for arch in ("resnet18", "plain_resnet18"):
            name = f"synthetic-{seed}-{arch}"

            checkpoints.append({
                "arch": arch, "seed": seed, "epoch": 300,
                "path": name, "sha256": "0" * 64,
            })

    protocol = manifest_contract("/synthetic/data", checkpoints)
    protocol["adaptation"] = copy.deepcopy(ADAPTATION)
    analysis = _analysis_family(protocol, roster())

    names = (
        "manifest", "analysis", "campaign", "numerical_review",
        "review_integrity", "review_statistics", "routing_clarification",
    )
    references = {key: {"path": f"synthetic-{key}", "sha256": "0" * 64} for key in names}

    return {
        "schema": 1,
        "source_analysis": {
            "manifest_sha256": "0" * 64,

            "campaign_sha256": "0" * 64,
            "metadata_verification": {
                "status": "PASS",

                "errors": [],
                "cell_count": 12,
                "checkpoint_count": 6,
                "stream_count": 720,
            },

            "analysis": analysis,
        },
        "provenance": {
            "references": references,
            "scientific_source_sha256": {"synthetic": "0" * 64},

            "implementation_sha256": {"synthetic": "0" * 64},
            "verification": {
                "metadata": "PASS",

                "independent_numerical_review": "PASS_FOR_NEW_CONDITIONAL_DIAGNOSTIC_EVIDENCE_WITH_REPORTING_CONDITIONS",
                "required_scientific_corrections": [],
                "reporting_conditions": ["Synthetic fixture, not measured evidence"],
            },
            "protocol": protocol,

            "limitations": ["Synthetic fixture only"],
        },
    }


def _analysis(bundle: dict[str, Any]) -> dict[str, Any]:
    """Select the analysis shared by the public and original formats."""
    return bundle["source_analysis"]["analysis"]


def test_synthetic_summary_preserves_all_cells_and_widths(crossing):
    """Summarise the complete family and leave the input observations unchanged."""
    from collections import Counter

    original = copy.deepcopy(crossing)
    summary = crossing_summary(crossing)
    assert crossing == original
    inputs = _analysis(crossing)
    cells = inputs["cells"]

    assert summary["cells"] == cells
    assert summary["resolved"] == Counter(cell["model"] for cell in cells)
    assert summary["unmet_S"] == []

    assert summary["unmet_family"] == []
    widths = [p["S"]["half_width"] for cell in cells for p in cell["partitions"].values()]
    assert summary["S_half_width_range"] == pytest.approx([min(widths), max(widths)])
    assert summary["critical_value"] == inputs["family"]["critical_value"]


_INVALID = [
    "missing_provenance", "missing_hash", "bad_hash", "verification",
    "budget", "batch_indices", "checkpoint_epoch", "checkpoint_roster",
    "incomplete", "missing_cell", "duplicate_cell", "wrong_seed",

    "missing_metric", "nonfinite", "bad_component", "wrong_group_count",
    "point_inconsistent", "missing_endpoint", "nonfinite_endpoint",
    "reversed_endpoint", "wrong_endpoint", "wrong_family_roster",
    "missing_family_sd", "zero_family_sd", "classification", "width_flag",

    "bootstrap_contract", "missing_jackknife", "comparison", "arithmetic",
    "dataset", "adaptation", "missing_protocol",
]


def _invalidate(bundle: dict[str, Any], case: str) -> None:
    """Corrupt one part of a complete crossing record."""
    a = _analysis(bundle)
    cell = a["cells"][0]
    p = bundle["provenance"]

    if case == "missing_provenance":
        del bundle["provenance"]
    elif case == "missing_hash":
        del p["references"]["analysis"]["sha256"]

    elif case == "bad_hash":
        p["references"]["manifest"]["sha256"] = "z" * 64
    elif case == "verification":
        p["verification"]["independent_numerical_review"] = "pending"

    elif case == "budget":
        p["protocol"]["probes"] = 99
    elif case == "batch_indices":
        p["protocol"]["batches"][1]["indices"][0] = 0

    elif case == "checkpoint_epoch":
        p["protocol"]["checkpoints"][0]["epoch"] = 299
    elif case == "checkpoint_roster":
        p["protocol"]["checkpoints"].pop()

    elif case == "incomplete":
        cell["complete_pairs"] = 29
    elif case == "missing_cell":
        a["cells"].pop()

    elif case == "duplicate_cell":
        a["cells"][1] = copy.deepcopy(cell)
    elif case == "wrong_seed":
        cell["seed"] = 99

    elif case == "missing_metric":
        del cell["partitions"]["layer"]["Phi_sep"]
    elif case == "nonfinite":
        cell["partitions"]["layer"]["S"]["estimate"] = math.nan

    elif case == "bad_component":
        cell["pooled_components"]["stage"]["full_sq"] = 0
    elif case == "wrong_group_count":
        cell["pooled_components"]["layer"]["diag_sq"].pop()

    elif case == "point_inconsistent":
        cell["DeltaS"]["estimate"] += 0.1
    elif case == "missing_endpoint":
        del cell["screen_95"]["DeltaS"]

    elif case == "nonfinite_endpoint":
        cell["screen_95"]["S_layer"][1] = math.inf
    elif case == "reversed_endpoint":
        cell["screen_95"]["S_layer"].reverse()

    elif case == "wrong_endpoint":
        cell["screen_95"]["S_layer"][1] += 0.1
    elif case == "wrong_family_roster":
        a["family"]["metrics"].pop()

    elif case == "missing_family_sd":
        a["family"]["fixed_sd"].pop()
    elif case == "zero_family_sd":
        a["family"]["fixed_sd"][0] = 0

    elif case == "classification":
        cell["crossing"] = "unresolved"
    elif case == "width_flag":
        cell["partitions"]["stage"]["S"]["target_met"] = False

    elif case == "bootstrap_contract":
        a["statistics"]["resamples"] = 9999
    elif case == "missing_jackknife":
        del cell["jackknife"]["DeltaS"]

    elif case == "arithmetic":
        p["protocol"]["arithmetic"]["tf32"] = True
    elif case == "dataset":
        p["protocol"]["dataset"]["train"] = True

    elif case == "adaptation":
        p["protocol"]["adaptation"]["exact_draw_replay_claimed"] = True
    elif case == "missing_protocol":
        del p["protocol"]["arithmetic"]

    elif case == "comparison":
        a["input_comparisons"][0]["B1_minus_B0_DeltaS"] += 0.1
    else:
        raise AssertionError(case)


@pytest.mark.parametrize("case", _INVALID)
def test_invalid_crossing_rejected(crossing, case):
    """Detect inconsistent inputs, intervals, classifications and provenance."""
    _invalidate(crossing, case)
    with pytest.raises(ValueError):
        crossing_summary(crossing)


@pytest.mark.parametrize("case", ["missing", "classification", "missing_family_sd"])
def test_incomplete_crossing_leaves_no_output(crossing, case, monkeypatch, tmp_path):
    """Reject absent or corrupt crossing measurements before opening an export."""
    from off_block_hessian.reporting import exports, manifests
    from off_block_hessian.reporting.config import DataPaths

    monkeypatch.setattr(manifests, "INPUTS", ["exp8_crossing_check"])
    path = DataPaths(tmp_path / "reporting").get("exp8_crossing_check")

    if case != "missing":
        _invalidate(crossing, case)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(crossing))

    output = tmp_path / "out"
    with pytest.raises(ValueError):
        exports.export_tables(tmp_path, output)
    assert not output.exists()


def _set_points(bundle, stage, layer):
    """Shift estimates, intervals and batch comparisons together for one cell."""
    a = _analysis(bundle)
    cell = a["cells"][0]

    for partition, point in (("stage", stage), ("layer", layer)):
        pooled = cell["pooled_components"][partition]
        diag = pooled["diag_sq"]
        pooled["full_sq"] = math.fsum(math.sqrt(v) for v in diag) ** 2 / point
        points = {"S": point, "Phi": 1 - math.fsum(diag) / pooled["full_sq"]}

        for metric, value in points.items():
            record = cell["partitions"][partition][metric]
            shift = value - record["estimate"]

            record["estimate"] = value
            record["percentile_95"] = [v + shift for v in record["percentile_95"]]
            record["half_width"] = (
                record["percentile_95"][1] - record["percentile_95"][0]
            ) / 2

    record = cell["DeltaS"]
    shift = stage - layer - record["estimate"]
    record["estimate"] = stage - layer
    record["percentile_95"] = [v + shift for v in record["percentile_95"]]
    record["half_width"] = (record["percentile_95"][1] - record["percentile_95"][0]) / 2

    for i, metric in enumerate(("S_stage", "S_layer", "DeltaS")):
        value = (stage, layer, stage - layer)[i]
        half = a["family"]["critical_value"] * a["family"]["fixed_sd"][i]

        interval = [value - half, value + half]
        cell["screen_95"][metric] = interval
        a["family"]["intervals"][i] = interval.copy()
    other = a["cells"][1]
    comparison = a["input_comparisons"][0]

    comparison["B1_minus_B0_S"] = {
        p: other["partitions"][p]["S"]["estimate"]
        - cell["partitions"][p]["S"]["estimate"]
        for p in ("stage", "layer")
    }

    comparison["B1_minus_B0_DeltaS"] = other["DeltaS"]["estimate"] - record["estimate"]


def test_reverse_crossing_is_retained(crossing):
    """A stage interval below one and layer interval above one reverse the crossing."""
    _set_points(crossing, 0.8, 1.2)
    _analysis(crossing)["cells"][0]["crossing"] = "resolved_reverse_crossing"

    assert (
        crossing_summary(crossing)["cells"][0]["crossing"]
        == "resolved_reverse_crossing"
    )


def test_classification_uses_unrounded_strict_endpoints(crossing):
    """Touching one is unresolved even when a tiny displacement would pass."""
    family = _analysis(crossing)["family"]
    stage = 1 + family["critical_value"] * family["fixed_sd"][0]

    _set_points(crossing, stage, 0.8)
    cell = _analysis(crossing)["cells"][0]
    assert cell["screen_95"]["S_stage"][0] == 1
    cell["crossing"] = "unresolved"
    assert crossing_summary(crossing)["cells"][0]["crossing"] == "unresolved"

    _set_points(crossing, stage + 1e-9, 0.8)
    cell["crossing"] = "resolved_crossing"
    assert crossing_summary(crossing)["cells"][0]["crossing"] == "resolved_crossing"


def test_crossing_limits_need_only_scalar_observations(crossing, monkeypatch):
    """Derive error bars directly from the retained scalar interval endpoints."""
    import builtins

    from off_block_hessian.reporting.figures.article_data import interval

    real_import = builtins.__import__

    def no_scientific_import(name, *args, **kwargs):
        """Disallow array and tensor imports when reading scalar limits."""
        assert name.split(".")[0] not in {"torch", "numpy"}
        return real_import(name, *args, **kwargs)

    def no_file_access(*args, **kwargs):
        """Disallow all new input files when reading scalar limits."""
        raise AssertionError("renderer must use its retained scalar argument only")

    monkeypatch.setattr(builtins, "__import__", no_scientific_import)
    monkeypatch.setattr(Path, "open", no_file_access)

    for cell in crossing_summary(crossing)["cells"]:
        for partition in ("stage", "layer"):
            value, lo, hi, minus, plus = interval(cell, partition)
            assert [lo, hi] == cell["screen_95"][f"S_{partition}"]
            assert (value - minus, value + plus) == pytest.approx((lo, hi))


def test_crossing_figure_rejects_reversed_limits(crossing, tmp_path, monkeypatch):
    """Reject a malformed interval before writing coordinates for its partition."""
    from off_block_hessian.reporting.figures import article_data

    analysis = _analysis(crossing)
    for cell in analysis["cells"]:
        cell["screen_95"]["S_stage"].reverse()

    monkeypatch.setattr(article_data, "crossing", lambda root: analysis)
    output = tmp_path / "missing"
    with pytest.raises(ValueError):
        article_data.export_crossing(tmp_path, output)
    assert not output.exists()
