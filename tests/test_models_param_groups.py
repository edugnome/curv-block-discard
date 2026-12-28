"""Parameter partitions and forward segments of the image classifiers."""

from __future__ import annotations

from itertools import combinations

import torch
import torch.nn as nn

from off_block_hessian.experiments import models
from off_block_hessian.hessian.param_space import ParamBlockEstimator


def _assert_partitions(model: models.SegmentedResNet18) -> None:
    """Every parameter is assigned once and every segment has a group."""
    groups = model.get_param_groups()
    assert len(groups) == len(model.get_segments())

    grouped = [p for ps in groups.values() for p in ps]
    grouped_ids = {id(p) for p in grouped}
    all_ids = {id(p) for p in model.parameters()}
    assert len(grouped_ids) == len(grouped), "a parameter appears in two groups"
    assert grouped_ids == all_ids, "groups must partition the model parameters exactly"


def test_param_groups_partition_resnet18() -> None:
    """Partition a standard BasicBlock backbone."""
    _assert_partitions(models.SegmentedResNet18(num_classes=10))


def test_param_groups_partition_resnet50() -> None:
    """Partition a Bottleneck backbone with the requested classifier size."""
    model = models.SegmentedResNet50(num_classes=10, pretrained=False)
    _assert_partitions(model)

    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10), "ResNet-50 shape mismatch"


def test_resnet18_is_param_grouped_model_for_curvature() -> None:
    """Hessian-vector products span the partition and coupling covers every pair."""
    torch.manual_seed(0)
    model = models.SegmentedResNet18(num_classes=4)
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(2, 3, 32, 32)
    y = torch.randint(0, 4, (2,))

    total = sum(p.numel() for p in model.parameters())
    cur = ParamBlockEstimator(model, loss_fn, n_probes=1).curvature(x, y)

    assert not cur.flat_grad.requires_grad, "flat_grad must be detached"
    assert cur.flat_grad.numel() == total, "flat_grad must span all parameters"

    hv = cur.hvp(torch.randn(total))
    assert hv.shape == (total,), "hvp must return a full-parameter vector"
    assert torch.isfinite(hv).all(), "hvp must be finite"

    coupling = cur.coupling()
    expected_pairs = list(combinations(model.get_param_groups(), 2))
    assert list(coupling.keys()) == expected_pairs, "coupling pairs/order wrong"


def test_param_groups_partition_plain_resnet18() -> None:
    """Removing skips preserves a complete parameter partition."""
    _assert_partitions(models.SegmentedPlainResNet18(num_classes=10))


def test_param_groups_partition_resnet34() -> None:
    """Adding residual blocks preserves a complete parameter partition."""
    _assert_partitions(models.SegmentedResNet34(num_classes=10))


def test_wide_resnet18_partition_shape_and_scaling() -> None:
    """Widening hidden layers increases the parameter count and preserves the output shape."""
    counts = {}
    for width in (0.5, 1.0, 2.0):
        model = models.SegmentedWideResNet18(num_classes=10, width_mult=width)
        _assert_partitions(model)

        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10), f"shape at {width}x"
        counts[width] = sum(p.numel() for p in model.parameters())
    assert counts[0.5] < counts[1.0] < counts[2.0], "width must scale capacity"
    tv_count = sum(p.numel() for p in models.SegmentedResNet18(num_classes=10).parameters())
    assert counts[1.0] == tv_count, "width 1.0 must reproduce standard ResNet-18 widths"


def test_resnet_groups_match_parameter_use_in_each_segment() -> None:
    """Align groups with executed segments, regardless of module count."""
    model = models.SegmentedResNet18(num_classes=3).eval()
    observed: set[int] = set()

    def record(module: nn.Module, _inputs, _output) -> None:
        """Record parameters of each module reached by a segment."""
        observed.update(id(p) for p in module.parameters(recurse=False))

    handles = [m.register_forward_hook(record) for m in model.modules()]
    try:
        x = torch.randn(2, 3, 32, 32)
        segments = model.get_segments()

        for segment, group in zip(
            segments, model.get_param_groups().values(), strict=True
        ):
            observed.clear()
            x = segment(x)

            assert observed == {id(p) for p in group}
    finally:
        for handle in handles:
            handle.remove()


def test_segmented_mlp_param_groups() -> None:
    """An MLP group contains exactly the parameters of its linear layer."""
    model = models.SegmentedMLP(in_dim=16, hidden=16, depth=2, num_classes=4)
    groups = model.get_param_groups()
    modules = [*model.blocks, model.head]

    for params, module in zip(groups.values(), modules, strict=True):
        assert [id(p) for p in params] == [id(p) for p in module.parameters()]

    grouped = [p for ps in groups.values() for p in ps]
    grouped_ids = {id(p) for p in grouped}
    assert len(grouped_ids) == len(grouped), "a parameter appears in two groups"
    assert grouped_ids == {id(p) for p in model.parameters()}, "groups must partition"
    assert model(torch.randn(3, 16)).shape == (3, 4), "forward maps (B, in) -> (B, cls)"
