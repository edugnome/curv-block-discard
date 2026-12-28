"""Compare pilot structures and training weights independently of file metadata."""

import pytest
import torch

from off_block_hessian.experiments.auxiliary_tensors import compare


def test_match_nested_buffers_without_matching_metadata(tmp_path):
    """The same weights can have different run identifiers and a changed mask."""
    left, right = tmp_path / "a.pt", tmp_path / "b.pt"
    mask = torch.tensor([True, False])
    torch.save(dict(block=[torch.ones(2), mask], stamp=4), left)
    torch.save(dict(stamp=5, block=[torch.ones(2), ~mask]), right)

    report = compare(left, right)
    assert report["values"] == 4
    assert report["exact_values"] == 2
    assert report["l2_error"] == pytest.approx(2**0.5)


def test_reject_different_layers_or_missing_values(tmp_path):
    """Reject a tensor comparison when the layer inventories differ."""
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save({"stem": torch.ones(3)}, a)
    torch.save({"head": torch.ones(3)}, b)

    with pytest.raises(ValueError):
        compare(a, b)
