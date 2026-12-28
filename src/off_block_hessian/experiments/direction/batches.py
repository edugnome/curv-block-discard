"""Shared fine-grained training stream and disjoint, reproducible transfer batches."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import data
from off_block_hessian.experiments.config import DirectionProfile

from . import require


def key(seed: int, step: int, suffix: str, dataset: str = "cars") -> int:
    """Derive a deterministic seed for a transfer draw or image transform."""
    return int.from_bytes(
        hashlib.sha256(f"{dataset}|{seed}|{step}|B|{suffix}".encode()).digest()[:8],
        "big",
    )


def check_ids(ids: list[int], hashes: dict[int, str], n: int) -> None:
    """Require distinct training IDs and distinct source image contents."""

    require(
        len(ids) == len(set(ids)) == n and set(ids) <= hashes.keys(),
        "duplicate or invalid IDs",
    )
    require(len({hashes[i] for i in ids}) == n, "duplicate file contents")


def choose(
    seed: int,
    step: int,
    train: list[int],
    a: list[int],

    hashes: dict[int, str],
    *,
    skipped: list[int] | None = None,
    dataset: str = "cars",
) -> list[int]:
    """Sample distinct training IDs and file contents for B, excluding those used on A."""

    check_ids(a, hashes, 64)
    require(set(a) <= set(train), "A outside training split")
    ordered = sorted(set(train) - set(a))
    require(set(ordered) <= hashes.keys(), "Training IDs are missing image checksums")

    rng = np.random.Generator(np.random.PCG64(key(seed, step, "indices", dataset)))
    seen = {hashes[i] for i in a}
    b: list[int] = []
    while len(b) < 256:
        remaining = 256 - len(b)

        require(
            len(ordered) >= remaining, "Too few distinct training images for transfer"
        )
        draw = rng.choice(ordered, size=remaining, replace=False).tolist()

        for i in draw:
            if hashes[i] in seen:
                if skipped is not None:
                    skipped.append(i)
                continue

            seen.add(hashes[i])
            b.append(i)
        if len(b) < 256:
            ordered = sorted(set(ordered) - set(draw))

    check_ids(a + b, hashes, 320)
    return b


@contextmanager
def augmentation(
    seed: int, step: int, image_id: int, dataset: str = "cars"
) -> Iterator[None]:
    """Seed the transform for one image and restore the training random streams on exit."""

    # The original torchvision transforms consume the CPU torch RNG only.
    v = key(seed, step, f"aug|{image_id}", dataset)
    py = random.getstate()
    npstate = np.random.get_state()

    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(v)
            random.seed(v)

            np.random.seed(v % (2**32))
            yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)


class TrainingPool:
    """Share one training index map across A, B and readback."""

    def __init__(self, root: Path, profile: DirectionProfile) -> None:
        """Load the profile’s training and validation membership with stable sample IDs."""
        self.profile = profile
        self.samples: dict[int, tuple[str, int]]

        if profile.data_key == "cars":
            raw = data._load_cars_train_samples(str(root))
            require(len(raw) == 8144, "Cars train annotations")
            self.samples = dict(enumerate(raw))

            self.train, self.val = data._stratified_split(
                [label for _, label in raw], 0.2, 0
            )
        else:
            self.samples = data.load_cub_train_samples(root)

            self.train = list(self.samples)
            self.val = []
        self.labels = {i: label for i, (_, label) in self.samples.items()}

        size_ok = len(self.train) == profile.train_size
        disjoint = not set(self.train) & set(self.val)
        classes = set(range(profile.num_classes))

        require(
            size_ok and disjoint and {self.labels[i] for i in self.train} == classes,
            "training split",
        )

        self.positions = {idx: i for i, idx in enumerate(self.train)}
        self.ordered = [self.samples[i] for i in self.train]
        transform = data._cars_transforms(224, train=True)
        self.images = data.ImagePathSplit(self.ordered, transform)

    def __len__(self) -> int:
        """Return the number of images in the training split."""
        return len(self.train)

    def transfer_ids(
        self,
        seed: int,
        step: int,
        ids: list[int],

        hashes: dict[int, str],
        skipped: list[int],
    ) -> list[int]:
        """Draw the transfer IDs for a captured construction batch."""

        dataset = self.profile.data_key
        return choose(
            seed, step, self.train, ids, hashes, dataset=dataset, skipped=skipped
        )

    def check_batch(self, batch: dict, ids: list[int], hashes: dict[int, str]) -> None:
        """Check tensor shape, labels, membership and file hashes against the index."""
        check_ids(ids, hashes, 64)
        require(ids == batch["ids"] and set(ids) <= set(self.train), "ID round trip")

        x = batch["x"]
        shape_ok = x.shape == (64, 3, 224, 224) and x.dtype == torch.float32

        require(
            shape_ok and batch["y"].tolist() == [self.labels[i] for i in ids],
            "batch shape/labels",
        )

        cd._finite(x)
        expected = [hashes[i] for i in ids]
        recorded = batch["file_sha256"]
        sources = (Path(self.samples[i][0]) for i in ids)

        require(
            expected == recorded == [cd.file_sha256(p) for p in sources],
            "source image hash mismatch",
        )

    def other_batch(
        self, seed: int, step: int, ids: list[int], hashes: dict[int, str]
    ) -> dict:
        """Apply the training transform to selected transfer images in draw order."""
        xs = []

        for i in ids:
            with augmentation(seed, step, i, self.profile.data_key):
                xs.append(self.images[self.positions[i]][0])

        x, y = torch.stack(xs), torch.tensor([self.labels[i] for i in ids])
        return dict(x=x, y=y, ids=ids, file_sha256=[hashes[i] for i in ids])


class TrackedLoader:
    """Publish the IDs carried by the batch actually yielded to training."""

    def __init__(self, pool: TrainingPool) -> None:
        """Create the shuffled training loader and retain IDs alongside images."""

        sampling = dict(batch_size=64, image_size=224, num_workers=2)
        self.loader = data.image_train_loader(
            pool.ordered, pool.train, **sampling, augment=True, with_train_ids=True
        )

        self.ids: list[int] = []
        require(len(self.loader) == pool.profile.steps_per_epoch, "steps per epoch")

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield training tensors and expose the IDs of the just-delivered batch."""
        for x, y, ids in self.loader:
            self.ids = ids.tolist()
            yield x, y
