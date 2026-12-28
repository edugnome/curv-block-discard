"""Check sample identity and epoch boundaries in reconstructed inputs."""

from typing import Any

import pytest
import torch

from off_block_hessian.experiments.regenerate_batches import (
    construction_batches,
    same_batch,
)


class Loader:
    """Use a different deterministic order in each epoch."""

    def __init__(self):
        """Start at the beginning of the first epoch."""
        self.epoch = 0
        self.ids = []

    def __iter__(self):
        """Update the sample IDs as each batch is delivered."""
        self.epoch += 1

        for i in range(3):
            value = 10 * self.epoch + i
            self.ids[:] = [value]
            yield torch.tensor([value]), torch.tensor([0])


def test_construction_uses_global_pre_update_index():
    """Keep global batch indices across epochs and snapshot IDs at each requested index."""
    batches = list(construction_batches(Loader(), [0, 2, 3, 7]))
    assert [step for step, *_ in batches] == [0, 2, 3, 7]
    assert [ids for _, ids, _, _ in batches] == [[10], [12], [20], [31]]
    assert all(ids == x.tolist() for _, ids, x, _ in batches)


@pytest.mark.parametrize("field", ["ids", "x", "y", "file_sha256"])
def test_recreated_batch_includes_order_labels_and_pixels(field):
    """Batch identity covers ordered sample IDs, pixels, class labels and file hashes."""
    sample: dict[str, Any] = dict(ids=[1, 2], x=torch.tensor([1, 2]), y=torch.tensor([3, 4]))
    sample["file_sha256"] = ["first", "second"]
    assert same_batch(sample, sample)

    changed = sample.copy()
    v = changed[field]
    changed[field] = v.flip(0) if torch.is_tensor(v) else v[::-1]
    assert not same_batch(sample, changed)
