"""Validate portable observations and protect measurement inputs during export."""

from __future__ import annotations

import copy
import json
import math
from itertools import product

# isort: split

from collections.abc import Iterable, Iterator
from pathlib import Path
from statistics import mean
from typing import Any

import pytest

from off_block_hessian.records import residual_ablation
from off_block_hessian.records.article import Record
from off_block_hessian.reporting import exports, manifests
from off_block_hessian.reporting.residual_ablation import export_ablation
from tests import test_observation_exports as pair_fixtures


def pilot_bundle() -> dict[str, Any]:
    """Generate a complete portable pilot with tied losses accepted by the gate."""
    grid = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
    names = ["original", "gradient_refresh", "curvature_refresh", "both_refresh"]

    names.extend(f"scale_{index}" for index in range(len(grid)))
    candidates: dict[str, dict[str, Any]] = {
        name: {"loss_d0": 1.0, "loss": 1.0, "actual_gain": 0.0} for name in names
    }

    candidates["original"]["original_gates"] = {
        "ratio": True,
        "model": True,
        "loss": True,
        "rejected_by": None,

        "accepted": True,
    }
    row = {
        "native": {
            "candidates": candidates,

            "scale_control": [
                {"alpha": alpha, "candidate": f"scale_{index}", "gain": 0.0}
                for index, alpha in enumerate(grid)
            ],

            "best_scale_gain": 0.0,
            "comparison": {"predicted_endpoint_slope": 0.25, "endpoint_slope": -0.5},
        },

        "interventions": {
            name: {"loss_d0": 1.0, "loss": 1.0, "actual_gain": 0.0}
            for name in ("relu", "pool")
        },
    }

    return {
        "schema": 1,
        "format": "curv-scientific-pilot-v1",
        "thresholds": {
            "schema": 1,

            "tolerances": {"gain_floor": 0.0001},
            "gain_floor": 0.0001,
            "repeatability_error": 0.0,
            "repeats": 3,
        },

        "rows": [
            {**copy.deepcopy(row), "seed": seed, "step": step}
            for seed, step in product((42, 43, 44), (20, 60, 200))
        ],
    }


def test_public_pilot_validates_cohort_and_gain():
    """Reject missing pilot states and gains inconsistent with recorded losses."""
    bundle = pilot_bundle()
    manifests._validate_pilot(bundle)
    missing = copy.deepcopy(bundle)
    missing["rows"].pop()

    with pytest.raises(ValueError):
        manifests._validate_pilot(missing)
    inconsistent = copy.deepcopy(bundle)
    inconsistent["rows"][0]["native"]["candidates"]["original"]["actual_gain"] = 0.125

    with pytest.raises(ValueError):
        manifests._validate_pilot(inconsistent)


def test_missing_author_receipt_is_not_public_format():
    """Only an explicit public format permits omission of the source receipts."""
    bundle = pilot_bundle()
    del bundle["format"]
    bundle["thresholds"]["calibration_capture_sha256"] = "a" * 64

    with pytest.raises((KeyError, ValueError)):
        manifests._validate_pilot(bundle)
    bundle["format"] = "unknown-format"
    with pytest.raises((KeyError, ValueError)):
        manifests._validate_pilot(bundle)


def _component(stream: Record, count: int) -> Record:
    """Distinguish squared norms across replications and partitions."""
    index, partition = stream["replicate"], stream["partition"]
    base = 0.12345678901234566 if partition == "stage" else 0.0625
    offset = index / 1024 if partition == "stage" else (29 - index) / 2048
    diagonal = [base + offset + group / 4096 for group in range(count)]

    full = 3.0 + index / 32 if partition == "stage" else 4.0 - index / 64
    return pair_fixtures.pair_component(stream, diagonal, full)


def pair_rows() -> Iterator[Record]:
    """Generate paired stage and layer components for all registered replicates."""
    models = ("resnet18", "plain_resnet18")
    streams = pair_fixtures.crossing_streams()

    for seed, model, batch in product((42, 43, 44), models, ("B0", "B1")):
        cell = f"s{seed}-{model}-{batch}"
        layers = 22 if model == "resnet18" else 19

        for index in range(30):
            pair = {"schema": 1, "cell": cell, "replicate": index}
            pair["stage"] = _component(streams[cell, index, "stage"], 6)
            pair["layer"] = _component(streams[cell, index, "layer"], layers)

            yield {
                "format": "curv-scientific-crossing-pair-v1",
                "bundle": "exp8_crossing_check",
                "cell": cell,
                "seed": seed,

                "model": model,
                "batch": batch,
                "index": index,
                "observation": pair,
            }


def write_pairs(path: Path, rows: Iterable[Record]) -> None:
    """Serialise the paired observations as JSON Lines."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_public_pairs_retain_identity_and_precision(tmp_path):
    """Preserve every identity and unrounded observation across a JSON round trip."""
    path = tmp_path / "pairs.jsonl"
    rows = list(pair_rows())

    write_pairs(path, rows)
    read = list(exports.public_crossing_pairs(path))
    expected = [{k: v for k, v in row.items() if k != "format"} for row in rows]
    assert read == expected


@pytest.mark.parametrize("defect", ["missing", "duplicate", "partition", "nonfinite", "stream"])
def test_public_pairs_reject_invalid_cohort(tmp_path, defect):
    """Reject incomplete pairs, invalid components and unregistered probe streams."""
    rows = list(pair_rows())

    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[-1] = copy.deepcopy(rows[0])

    elif defect == "partition":
        rows[0]["observation"]["stage"]["partition"] = "layer"

    elif defect == "nonfinite":
        rows[0]["observation"]["stage"]["full_sq"] = float("nan")
    else:
        rows[0]["observation"]["layer"]["stream"]["seed"] ^= 1

    path = tmp_path / "pairs.jsonl"

    write_pairs(path, rows)
    with pytest.raises(ValueError):
        next(exports.public_crossing_pairs(path))


def test_residual_export_rejects_protected_root_overlap(tmp_path):
    """Reject an output within, enclosing or equal to a protected directory."""
    runs = {
        (s, t): tmp_path / f"run-{s}-{t}" for s in (42, 43, 44) for t in (20, 60, 200)
    }
    protected = tmp_path / "protected"

    registration = tmp_path / "registration"
    thresholds = tmp_path / "thresholds"

    for output in (protected, protected / "result", tmp_path):
        with pytest.raises(ValueError):
            export_ablation(
                registration, thresholds, runs, output, protected_root=protected,
            )


def test_residual_export_checks_input_overlap_without_optional_root(tmp_path):
    """The residual export protects input paths by default, with the extra root unset."""
    runs = {
        (s, t): tmp_path / f"run-{s}-{t}" for s in (42, 43, 44) for t in (20, 60, 200)
    }

    output = runs[42, 20] / "output"
    with pytest.raises(ValueError):
        export_ablation(
            tmp_path / "registration", tmp_path / "thresholds", runs, output,
        )


def test_scientific_residual_protocol_rejects_inconsistent_threshold():
    """Require a gain floor of at least ten times the calibration spread."""
    tolerances = {
        "grad_rtol": 1e-4,

        "hvp_rtol": 1e-3,
        "atol": 1e-6,
        "gain_floor": 1e-4,
        "correction_relative_floor": 1e-3,
    }

    registration = {
        "measurement_schema": 2,
        "historical_probe_replay": False,
        "d0_recomputed": False,

        "partition": ["stem", "layer1", "layer2", "layer3", "layer4", "head"],
        "seeds": [42, 43, 44],
        "steps": [20, 60, 200],
        "drawsets": {"primary": [100003, 200003], "sensitivity": [300003, 400003]},
        "alpha_grid": [0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0],

        "lambda": 1.0,
        "coupling_probes": 10,
        "rank": 4,
        "power_iterations": 8,
        "tau": 0.1,

        "max_pairs": 3,
        "norm_ratio": 2.0,
        "tolerances": tolerances,
        "precision": "saved_runtime_float32_no_autocast_change",
        "cohorts": "smoke_and_final_separate;final_remeasures_all_nine_states",

        "capture_roster": [
            {"seed": s, "step": t, "status": "bytes_checked_not_loaded"}
            for s, t in product((42, 43, 44), (20, 60, 200))
        ],
    }

    fixed = {
        "measurement_schema": 2,
        "capture_seed": 42,
        "capture_step": 60,

        "tolerances": tolerances,
        "role": "technical_smoke_only_not_final_data",
        "same_candidate_repeatability_spread": 0.00002,
        "gain_floor": 0.0002,
    }

    residual_ablation._validate_scientific_context(registration, fixed)
    fixed["gain_floor"] = 0.0001
    with pytest.raises(ValueError):
        residual_ablation._validate_scientific_context(registration, fixed)


def test_public_smoke_loading_preflight_requires_roster_and_operations():
    """Require a complete load-only check that preserves every capture."""
    roster = [
        {"seed": seed, "step": step, "status": "bytes_checked_not_loaded"}
        for seed, step in product((42, 43, 44), (20, 60, 200))
    ]

    preflight: dict[str, Any] = {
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

        "entries": [
            {
                "seed": row["seed"],
                "step": row["step"],
                "status": "compatible_loaded",

                "state_preserved": True,
            }
            for row in roster
        ],
    }

    residual_ablation._validate_loading_preflight(preflight, roster)
    for change in ("missing", "identity", "preservation", "flag", "count"):
        bad = copy.deepcopy(preflight)
        if change == "missing":
            bad["entries"].pop()

        elif change == "identity":
            bad["entries"][0]["step"] = 60
        elif change == "preservation":
            bad["entries"][0]["state_preserved"] = False

        elif change == "flag":
            bad["hvp_run"] = True
        else:
            bad["valid"] = 8

        with pytest.raises(ValueError):
            residual_ablation._validate_loading_preflight(bad, roster)


def test_public_granularity_rejects_mixed_author_restore_field():
    """Use portable epoch identifiers alone and reject a local checkpoint directory field."""
    restored = [
        {"experiment": "exp8_a1_long", "seed": seed, "epoch": 300} for seed in (42, 43, 44)
    ]
    meta = {"format": "curv-scientific-granularity-v1", "config": {"restored_from": restored}}

    public: dict[str, Any] = {"meta": meta}
    manifests._validate_granularity_restore(public)
    public["meta"]["config"]["restore_checkpoints_dir"] = ["incorrect"]
    with pytest.raises(ValueError):
        manifests._validate_granularity_restore(public)


def test_paired_pool_rejects_same_factor_rescaling():
    """Changing both squared norms can preserve Phi but must change the pool."""
    rows = list(pair_rows())[:30]
    bundle = _crossing_summary(rows)

    exports.reconcile_crossing_pairs(rows, bundle)
    changed = copy.deepcopy(rows)
    component = changed[0]["observation"]["stage"]
    component["diag_sq"] = [2 * value for value in component["diag_sq"]]
    component["full_sq"] *= 2

    component["diag_frob_returned"] = {
        key: value * math.sqrt(2)
        for key, value in component["diag_frob_returned"].items()
    }
    assert component["phi_returned"] == rows[0]["observation"]["stage"]["phi_returned"]

    with pytest.raises(ValueError):
        exports.reconcile_crossing_pairs(changed, bundle)


def _pooled(rows: list[Record], partition: str) -> Record:
    """Calculate the arithmetic means of the raw squared norms by partition."""
    parts = [row["observation"][partition] for row in rows]
    columns = zip(*(part["diag_sq"] for part in parts), strict=True)
    return {"diag_sq": list(map(mean, columns)), "full_sq": mean(p["full_sq"] for p in parts)}


def _crossing_summary(rows: list[Record]) -> Record:
    """Index the synthetic reporting pools by their cell identities."""
    grouped: dict[str, list[Record]] = {}
    for row in rows:
        grouped.setdefault(row["cell"], []).append(row)

    cells = []
    for cell, group in grouped.items():
        identity = {key: group[0][key] for key in ("seed", "model", "batch")}
        pool = {part: _pooled(group, part) for part in ("stage", "layer")}
        cells.append({"id": cell, **identity, "pooled_components": pool})

    return {"source_analysis": {"analysis": {"cells": cells}}}


def _pair_key(row: Record) -> tuple[str, str, int, str, str, int]:
    """Identify a replicate by its study and all measured cell coordinates."""
    return row["bundle"], row["cell"], row["seed"], row["model"], row["batch"], row["index"]


@pytest.mark.parametrize("source", ["public", "archive"])
def test_export_preserves_both_partitions_for_each_pair(tmp_path, monkeypatch, source):
    """Use the declared format and preserve both measurements for every full key."""
    rows = list(pair_rows())
    crossing = _crossing_summary(rows)

    records = tmp_path / "records"
    records.mkdir()

    public = records / "crossing-pairs.jsonl"
    archive = records / "crossing-primary.tar.gz"
    if source == "public":
        write_pairs(public, rows)
        crossing["format"] = "curv-scientific-crossing-v1"

        archive.write_bytes(b"not a crossing archive")
    else:
        pair_fixtures.write_pair_archive(archive, (row["observation"] for row in rows))
        public.write_bytes(b"not a public crossing record")

    def load_crossing(_):
        """Return just the crossing study with the matching reporting pools."""
        return {"exp8_crossing_check": crossing}

    monkeypatch.setattr(exports, "load_studies", load_crossing)
    output = tmp_path / "output"
    exports.export_tables(tmp_path, output)

    expected = {_pair_key(row): row["observation"] for row in rows}
    with (output / "crossing-pairs.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            assert row["observation"] == expected.pop(_pair_key(row))
    assert not expected
