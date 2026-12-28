"""Stratification and local image loading for Stanford Cars."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torchvision.transforms as T
from PIL import Image

from off_block_hessian.experiments.data import (  # noqa: E402
    _StanfordCarsSplit,
    _stratified_split,
)


def test_stratified_split_deterministic_and_covers_classes() -> None:
    """Both splits cover every supported class and are reproducible by seed."""
    labels = [c for c in range(5) for _ in range(8)]  # Eight samples per class.
    train_idx, val_idx = _stratified_split(labels, val_fraction=0.25, seed=0)

    # Every image belongs to exactly one split.
    assert set(train_idx).isdisjoint(val_idx), "splits overlap"
    assert sorted(train_idx + val_idx) == list(range(len(labels))), "not a partition"

    # Stratification preserves every class in both splits.
    train_classes = {labels[i] for i in train_idx}
    val_classes = {labels[i] for i in val_idx}
    assert train_classes == set(range(5)), f"train missing classes: {train_classes}"
    assert val_classes == set(range(5)), f"val missing classes: {val_classes}"

    # A quarter of each class goes to the validation set.
    for c in range(5):
        n_val_c = sum(1 for i in val_idx if labels[i] == c)
        assert n_val_c == 2, f"class {c}: expected 2 val, got {n_val_c}"

    # determinism: same seed -> identical split; different seed -> different split
    assert _stratified_split(labels, 0.25, 0) == (
        train_idx,
        val_idx,
    ), "non-deterministic"
    assert _stratified_split(labels, 0.25, 1) != (train_idx, val_idx), "seed ignored"


def test_stratified_split_singleton_class_stays_in_train() -> None:
    """A singleton stays in training while the other class contributes validation data."""
    labels = [0, 0, 0, 0, 1]  # class 1 has a single sample
    train_idx, val_idx = _stratified_split(labels, val_fraction=0.5, seed=0)
    assert 4 in train_idx and 4 not in val_idx, "singleton class must stay in train"
    assert all(labels[i] == 0 for i in val_idx), "only class 0 can populate val here"

    assert len(val_idx) >= 1, "majority class must still contribute a val sample"


def test_stanford_cars_split_loads_image_and_label(tmp_path: Path) -> None:
    """Dataset access decodes and transforms the image while retaining its label."""
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (40, 30), color=(123, 50, 200)).save(img_path)
    transform = T.Compose([T.Resize((32, 32)), T.ToTensor()])

    ds = _StanfordCarsSplit([(str(img_path), 7)], transform)
    assert len(ds) == 1
    image, label = ds[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 32, 32)

    assert label == 7


def test_cars_root_env_override(monkeypatch, tmp_path) -> None:
    """A configured directory is used directly, but a missing path is an error."""
    from off_block_hessian.experiments.data import _CARS_ROOT_ENV, _cars_root

    monkeypatch.setenv(_CARS_ROOT_ENV, str(tmp_path))
    assert _cars_root() == str(tmp_path)
    monkeypatch.setenv(_CARS_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        _cars_root()
