"""Check receipt integrity and the reuse of verified pilot inputs."""

import itertools

import pytest
import torch

from off_block_hessian.experiments import residual_ablation as pilot
from off_block_hessian.experiments.direction import records
from off_block_hessian.experiments.direction.replay import compare_anchors, replay_order


def test_first_two_and_complete_historical_roster():
    """Visit every available pilot key once after the initial restart checks."""
    order = replay_order()

    expected = set(itertools.product(pilot.SEEDS, pilot.STEPS, pilot.DRAWSETS))
    assert len(order) == len(expected)
    assert set(order) == expected

    seed, _, draw = order[0]
    assert [(s, k) for s, _, k in order[:2]] == [(seed, draw)] * 2
    assert [t for _, t, _ in order[:2]] == sorted(pilot.STEPS)[:2]


def test_check_every_replay_field():
    """Reject drift in either comparison length, the base or the saved gate."""

    receipt = dict(base_loss="1.", loss="1.", original_loss="1.")
    receipt.update(accepted="True", original_accepted="True")
    arms = {"unit": ("full", "rest", "off"), "lower": ("full", "rest")}

    rows = [
        dict(receipt, arm=arm, label=label)
        for label, keys in arms.items()
        for arm in keys
    ]

    losses = dict.fromkeys(("base", "full", "off", "rest", "full_B"), 1.0)
    gates = {a: {"accepted": True} for a in losses if a != "base"}
    assert len(compare_anchors(rows, "rest", losses, gates)) == len(rows)

    for k in losses:
        with pytest.raises(ValueError):
            compare_anchors(rows, "rest", {**losses, k: 1.00011}, gates)

    gates["full_B"]["accepted"] = False
    with pytest.raises(ValueError):
        compare_anchors(rows, "rest", losses, gates)


def test_immutable_receipts(tmp_path):
    """A second write raises FileExistsError and preserves the committed receipt."""
    path = tmp_path / "receipt.json"
    records.atomic_json(path, {"a": 1})

    with pytest.raises(FileExistsError):
        records.atomic_json(path, {"a": 2})
    assert records.read(path) == {"a": 1}


def test_registration_does_not_read_an_external_design(tmp_path):
    """Derive the entire design from the selected training profile alone."""
    job = records.Run(None, tmp_path, torch.device("cpu"))
    design = job.design()
    assert design["training"]["dataset"] == job.profile.dataset
    assert design["batch_size"] * design["steps_per_epoch"] <= job.profile.train_size


def test_source_snapshot_detects_an_edited_file(tmp_path):
    """A committed source receipt binds the byte content of each listed source."""
    from off_block_hessian.experiments.direction.snapshot import check_sources, manifest

    source = tmp_path / "calculation.py"
    source.write_text("x = 2\n")
    spec = manifest(tmp_path, [source])
    check_sources(tmp_path, spec)
    source.write_text("x = 3\n")

    with pytest.raises(ValueError):
        check_sources(tmp_path, spec)
