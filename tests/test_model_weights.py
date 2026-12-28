"""Pretrained models use local weights unless downloads are explicitly enabled."""

from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlparse

import pytest
import torch
import torchvision.models as tv_models

from off_block_hessian.experiments.models import SegmentedResNet50


@pytest.fixture
def cache_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Provide a private weights cache with downloads disabled."""
    root = tmp_path / "hub"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(root))
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", raising=False)

    return root


@pytest.fixture
def backbone(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace weight loading with a local synthetic backbone."""
    builder = Mock(side_effect=lambda **kwargs: tv_models.resnet18(weights=None))
    monkeypatch.setattr(tv_models, "resnet50", builder)
    return builder


def test_pretrained_requires_local_weights_without_opt_in(
    cache_root: Path, backbone: Mock
) -> None:
    """Fail before model construction when the cache is cold and downloads are disabled."""
    with pytest.raises(FileNotFoundError):
        SegmentedResNet50(num_classes=3)

    backbone.assert_not_called()
    assert not cache_root.exists()


def test_pretrained_uses_existing_cache_without_download_permission(
    cache_root: Path, backbone: Mock
) -> None:
    """An existing cache permits pretrained construction offline."""
    weights = tv_models.ResNet50_Weights.IMAGENET1K_V2
    filename = Path(urlparse(weights.url).path).name

    checkpoint = cache_root / "checkpoints" / filename
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    model = SegmentedResNet50(num_classes=3)
    backbone.assert_called_once_with(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)

    assert model._base.fc.out_features == 3


def test_pretrained_allows_explicit_download_opt_in(
    monkeypatch: pytest.MonkeyPatch, cache_root: Path, backbone: Mock
) -> None:
    """Explicit permission permits pretrained construction with a cold cache."""
    monkeypatch.setenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", "1")
    model = SegmentedResNet50(num_classes=3)

    backbone.assert_called_once_with(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
    assert model._base.fc.out_features == 3
    assert not cache_root.exists()
