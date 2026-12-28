"""Checkpoint schedules, seed summaries and checkpoint persistence."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from off_block_hessian.experiments import protocol


def test_checkpoint_epochs() -> None:
    """Resolve named checkpoints, including the initial epoch of an empty run."""
    total = 31
    labels = ["init", "mid", "final"]
    assert protocol.checkpoint_epochs(total, labels) == [0, total // 2, total]

    assert protocol.checkpoint_epochs(0, ["init"]) == [0]


def test_epoch_to_label() -> None:
    """Use canonical checkpoint names when an epoch has one."""
    assert protocol.epoch_to_label(0, 30) == "init"
    assert protocol.epoch_to_label(15, 30) == "mid"
    assert protocol.epoch_to_label(30, 30) == "final"
    assert protocol.epoch_to_label(7, 30) == "7", "any other epoch is its own decimal string"

    assert protocol.epoch_to_label(0, 0) == "init"


def test_checkpoint_epochs_numeric_labels() -> None:
    """Accept numeric epochs, including the run boundaries."""
    assert protocol.checkpoint_epochs(300, ["10", "150", "299"]) == [10, 150, 299]
    assert protocol.checkpoint_epochs(300, ["0", "300"]) == [0, 300], (
        "the boundary epochs too"
    )


def test_checkpoint_epochs_mixed_named_and_numeric() -> None:
    """Preserve request order when labels mix names and numbers."""
    assert protocol.checkpoint_epochs(300, ["init", "25", "final"]) == [0, 25, 300]

    assert protocol.checkpoint_epochs(300, ["25", "mid", "final"]) == [
        25,
        150,
        300,
    ], "the order given, not sorted by epoch"


def test_checkpoint_epochs_rejects_an_unknown_label() -> None:
    """Reject checkpoint labels outside the recognised names and numeric epochs."""
    with pytest.raises(ValueError):
        protocol.checkpoint_epochs(300, ["bogus"])


def test_checkpoint_epochs_rejects_an_out_of_range_epoch() -> None:
    """Reject requests after the end of the run."""
    with pytest.raises(ValueError):
        protocol.checkpoint_epochs(300, ["301"])


def test_checkpoint_epochs_rejects_two_labels_on_the_same_epoch() -> None:
    """Reject distinct aliases that resolve to the same snapshot."""
    with pytest.raises(ValueError):
        protocol.checkpoint_epochs(300, ["mid", "150"])
    with pytest.raises(ValueError):
        protocol.checkpoint_epochs(300, ["0", "init"])


def test_epoch_to_label_round_trips_checkpoint_epochs() -> None:
    """Labels round-trip except when a numeric alias has a canonical name."""
    total = 300
    labels = ["init", "mid", "final", "10", "25", "299"]
    epochs = protocol.checkpoint_epochs(total, labels)

    for label, epoch in zip(labels, epochs, strict=True):
        expected = label if label in ("init", "mid", "final") else str(epoch)
        assert protocol.epoch_to_label(epoch, total) == expected

    for numeric_label, named in (("0", "init"), ("150", "mid"), ("300", "final")):
        (epoch,) = protocol.checkpoint_epochs(total, [numeric_label])
        assert protocol.epoch_to_label(epoch, total) == named


def test_sample_hessian_batch_takes_first_examples_on_device() -> None:
    """Sample the first inputs and labels together across loader batches."""
    xs = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    ys = torch.arange(10)
    loader = DataLoader(TensorDataset(xs, ys), batch_size=4, shuffle=False)

    x_batch, y_batch = protocol.sample_hessian_batch(loader, 6, torch.device("cpu"))

    assert x_batch.shape == (6, 2) and y_batch.shape == (6,), "batch_size examples"
    assert torch.equal(x_batch, xs[:6]), "the first examples, not a shuffled sample"
    assert torch.equal(y_batch, ys[:6])

    assert x_batch.device == torch.device("cpu") and y_batch.device == torch.device(
        "cpu"
    ), "moved to the requested device"


def test_mean_std_finite() -> None:
    """Check population spread for several seeds and for one seed."""
    values = [1.0, 2.0, 3.0]
    result = protocol.mean_std(values)
    assert math.isclose(result["mean"], statistics.mean(values))
    assert math.isclose(result["std"], statistics.pstdev(values))

    singleton = protocol.mean_std([1.0])
    assert singleton == {"mean": 1.0, "std": 0.0}


def test_mean_std_non_finite_propagates_mean_and_nans_the_spread() -> None:
    """Non-finite inputs make the population spread undefined."""
    cases = [([math.inf, 1.0], math.inf), ([math.inf, math.inf], math.inf)]
    cases.extend([([math.nan, 1.0], math.nan), ([math.inf, -math.inf], math.nan)])

    for values, expected_mean in cases:
        result = protocol.mean_std(values)

        if math.isnan(expected_mean):
            assert math.isnan(result["mean"]), f"{values} must give a NaN mean"
        else:
            assert result["mean"] == expected_mean, f"{values} must propagate the mean"

        assert math.isnan(result["std"]), f"{values} must leave the spread undefined"


def test_mean_std_empty() -> None:
    """An empty seed list gives NaN for both mean and spread."""
    result = protocol.mean_std([])
    assert math.isnan(result["mean"]) and math.isnan(result["std"])


def test_checkpoints_land_on_disk_and_are_recorded_relative_to_the_bundle(
    tmp_path: Path,
) -> None:
    """A moved run can still find and read the snapshots it recorded."""
    states = {0: {"w": torch.ones(3)}, 30: {"w": torch.zeros(3)}}
    original = tmp_path / "run"

    paths = protocol.save_checkpoints(states, original, arch="model", seed=42)
    moved = original.rename(tmp_path / "moved")
    assert {int(epoch) for epoch in paths} == states.keys()

    for epoch, path in paths.items():
        assert not Path(path).is_absolute()
        loaded = torch.load(moved / path, weights_only=True)
        torch.testing.assert_close(loaded, states[int(epoch)])


def test_load_checkpoints_reads_back_what_save_checkpoints_wrote(
    tmp_path: Path,
) -> None:
    """Reload every requested snapshot onto CPU with unchanged tensors."""
    states = {0: {"w": torch.ones(3)}, 30: {"w": torch.zeros(3)}}
    protocol.save_checkpoints(states, tmp_path, arch="resnet18", seed=42)

    loaded = protocol.load_checkpoints(
        tmp_path, arch="resnet18", seed=42, epochs=[0, 30]
    )

    assert set(loaded) == {0, 30}
    torch.testing.assert_close(loaded[0]["w"], states[0]["w"])
    torch.testing.assert_close(loaded[30]["w"], states[30]["w"])
    assert loaded[0]["w"].device == torch.device("cpu"), "restored onto the CPU"


def test_load_checkpoints_accepts_unsorted_epochs(tmp_path: Path) -> None:
    """Unsorted epoch requests still return their corresponding snapshots."""

    states = {0: {"w": torch.zeros(1)}, 5: {"w": torch.ones(1)}}
    protocol.save_checkpoints(states, tmp_path, arch="resnet18", seed=1)

    loaded = protocol.load_checkpoints(tmp_path, arch="resnet18", seed=1, epochs=[5, 0])
    torch.testing.assert_close(loaded[5]["w"], torch.ones(1))
    torch.testing.assert_close(loaded[0]["w"], torch.zeros(1))


def test_load_checkpoints_raises_a_clear_error_for_a_missing_checkpoint(
    tmp_path: Path,
) -> None:
    """Raise a file error if any requested checkpoint is missing."""

    protocol.save_checkpoints(
        {0: {"w": torch.ones(3)}}, tmp_path, arch="resnet18", seed=42
    )
    with pytest.raises(FileNotFoundError):
        protocol.load_checkpoints(tmp_path, arch="resnet18", seed=42, epochs=[0, 30])
