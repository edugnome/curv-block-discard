"""Re-partitioning a model's parameters for a Phi granularity sweep."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torchvision.models.resnet import Bottleneck

from off_block_hessian.experiments.models import SegmentedResNet18, SegmentedResNet50
from off_block_hessian.experiments.regroup import LEVELS, Regrouped


@pytest.fixture
def resnet18() -> SegmentedResNet18:
    """Construct a network of basic residual blocks."""
    return SegmentedResNet18(num_classes=10)


@pytest.fixture
def resnet50() -> SegmentedResNet50:
    """Construct a bottleneck ResNet from random initial weights."""
    return SegmentedResNet50(num_classes=10, pretrained=False)


def _params(groups: dict[str, list[nn.Parameter]]) -> list[int]:
    """Collect sorted, identity-based parameter references."""
    return sorted(id(p) for ps in groups.values() for p in ps)


@pytest.mark.parametrize("level", LEVELS)
def test_every_level_is_a_partition_of_the_trainable_parameters(
    level: str, resnet18: SegmentedResNet18
) -> None:
    """Each level assigns every trainable parameter to exactly one group."""
    groups = Regrouped(resnet18, level).get_param_groups()

    flat = _params(groups)
    assert len(flat) == len(set(flat)), "a parameter appears in two groups"
    expected = sorted(id(p) for p in resnet18.parameters() if p.requires_grad)
    assert flat == expected


def test_stage_reproduces_the_model_s_own_grouping(resnet18: SegmentedResNet18) -> None:
    """The stage level preserves the original groups and their coordinates."""
    restored = Regrouped(resnet18, "stage").get_param_groups()
    original = resnet18.get_param_groups()
    assert list(restored) == list(original)

    for name in original:
        assert list(map(id, restored[name])) == list(map(id, original[name]))


def test_layer_is_the_kfac_granularity(resnet18: SegmentedResNet18) -> None:
    """Every convolution and linear module has an exact layer group."""
    groups = Regrouped(resnet18, "layer").get_param_groups()

    for name, module in resnet18.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            expected = sorted(id(p) for p in module.parameters())
            assert _params({name: groups[name]}) == expected


def test_an_unknown_level_is_rejected(resnet18: SegmentedResNet18) -> None:
    """Reject granularity names outside the supported levels."""
    with pytest.raises(ValueError):
        Regrouped(resnet18, "nosuch")


def test_the_adapter_is_transparent_to_the_forward_pass(
    resnet18: SegmentedResNet18,
) -> None:
    """Regrouping preserves the output of the forward pass."""
    x = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(Regrouped(resnet18, "layer")(x), resnet18(x))


@pytest.mark.parametrize("level", LEVELS)
def test_every_level_partitions_a_bottleneck_backbone_into_at_least_two_groups(
    level: str, resnet50: SegmentedResNet50
) -> None:
    """Each level partitions the Bottleneck backbone into at least two disjoint groups."""
    groups = Regrouped(resnet50, level).get_param_groups()

    assert len(groups) >= 2, f"{level!r} did not partition the Bottleneck backbone"
    flat = _params(groups)
    assert len(flat) == len(set(flat)), "a parameter appears in two groups"
    expected = sorted(id(p) for p in resnet50.parameters() if p.requires_grad)
    assert flat == expected


def test_block_on_resnet50_yields_one_group_per_bottleneck(
    resnet50: SegmentedResNet50,
) -> None:
    """A residual block group contains all parameters of its matching subtree."""

    groups = Regrouped(resnet50, "block").get_param_groups()

    for name, module in resnet50.named_modules():
        if isinstance(module, Bottleneck):
            expected = sorted(id(p) for p in module.parameters())
            assert _params({name: groups[name]}) == expected


class _NoResidualBlocks(nn.Module):
    """A two-layer linear model with zero residual blocks."""

    def __init__(self) -> None:
        """Give each of the two linear layers its own trainable parameters."""
        super().__init__()
        self.fc1 = nn.Linear(4, 4)
        self.fc2 = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the two linear maps sequentially."""
        return self.fc2(self.fc1(x))

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Offer a valid stage-level grouping of the two maps."""
        return {"fc1": list(self.fc1.parameters()), "fc2": list(self.fc2.parameters())}


def test_a_level_whose_leaf_class_matches_nothing_is_rejected() -> None:
    """Reject block granularity when the entire model would fall into the remainder."""
    with pytest.raises(ValueError):
        Regrouped(_NoResidualBlocks(), "block")
