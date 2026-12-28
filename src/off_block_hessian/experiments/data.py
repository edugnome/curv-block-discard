"""Load synthetic and image classification data for the experiments."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .utils import downloads_allowed

DATASET_NUM_CLASSES = {
    "stanford_cars": 196,
    "cifar10": 10,
    "cifar100": 100,

    "imagenet32": 1001,  # The Hugging Face mirror reserves class 0 for the background.
    "synthetic": 10,
}


def get_synthetic_classification_loaders(
    batch_size: int,
    *,
    in_dim: int = 64,
    num_classes: int = 10,

    n_train: int = 8192,
    n_val: int = 2048,
    label_noise: float = 0.15,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Generate Gaussian inputs labelled by a seeded two-layer random teacher.

    Label noise gives the loss a positive floor and can sustain output-gradient
    covariance as the model fits.
    """

    gen = torch.Generator().manual_seed(seed)
    hidden = 2 * in_dim
    w1 = torch.randn(in_dim, hidden, generator=gen)
    w2 = torch.randn(hidden, num_classes, generator=gen)

    def _make(n: int) -> TensorDataset:
        """Draw one split from the same teacher and random stream."""
        x = torch.randn(n, in_dim, generator=gen)
        y = (torch.tanh(x @ w1) @ w2).argmax(dim=1)
        if label_noise > 0:
            flip = torch.rand(n, generator=gen) < label_noise

            noise = torch.randint(0, num_classes, (n,), generator=gen)
            y = torch.where(flip, noise, y)
        return TensorDataset(x, y)

    train_loader = DataLoader(
        _make(n_train), batch_size=batch_size, shuffle=True, drop_last=True
    )

    val_loader = DataLoader(_make(n_val), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


_CIFAR_FLAT_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
_CIFAR10_STATS = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
_CIFAR100_STATS = ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))


def _small_image_transforms(
    stats: tuple[tuple[float, ...], tuple[float, ...]], *, augment: bool
) -> T.Compose:
    """Optionally crop and flip 32-pixel images before channel normalisation."""

    transforms = (
        [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] if augment else []
    )
    transforms.extend([T.ToTensor(), T.Normalize(*stats)])
    return T.Compose(transforms)


def _cifar_loaders(
    dataset: Callable[..., Dataset], batch_size: int, data_root: str,
    stats: tuple[tuple[float, ...], tuple[float, ...]], *, augment: bool,
) -> tuple[DataLoader, DataLoader]:
    """Build both splits; only the training loader shuffles or augments samples."""

    if data_root == "./data":
        data_root = os.environ.get("OFF_BLOCK_HESSIAN_DATA_ROOT", data_root)

    train_transform = _small_image_transforms(stats, augment=augment)
    val_transform = (
        _small_image_transforms(stats, augment=False) if augment else train_transform
    )

    splits = []
    download = downloads_allowed()
    for train, transform in ((True, train_transform), (False, val_transform)):
        splits.append(dataset(data_root, train=train, download=download, transform=transform))

    loaders = []

    for train, split in zip((True, False), splits, strict=True):
        loader = DataLoader(
            split, batch_size=batch_size, shuffle=train,
            num_workers=2, pin_memory=augment,
        )

        loaders.append(loader)

    return loaders[0], loaders[1]


def get_cifar10_loaders(
    batch_size: int, data_root: str = "./data"
) -> tuple[DataLoader, DataLoader]:
    """Load CIFAR-10 with a fixed transform that scales each channel to [-1, 1]."""

    return _cifar_loaders(
        torchvision.datasets.CIFAR10, batch_size, data_root, _CIFAR_FLAT_STATS, augment=False
    )


def get_cifar100_loaders(
    batch_size: int, data_root: str = "./data"
) -> tuple[DataLoader, DataLoader]:
    """Load CIFAR-100 with a fixed transform that scales each channel to [-1, 1]."""

    return _cifar_loaders(
        torchvision.datasets.CIFAR100, batch_size, data_root, _CIFAR_FLAT_STATS, augment=False
    )


def get_cifar10_image_loaders(
    batch_size: int, data_root: str = "./data"
) -> tuple[DataLoader, DataLoader]:
    """Load channel-normalised CIFAR-10 with training crops and flips."""

    return _cifar_loaders(
        torchvision.datasets.CIFAR10, batch_size, data_root, _CIFAR10_STATS, augment=True
    )


def get_cifar100_image_loaders(
    batch_size: int, data_root: str = "./data"
) -> tuple[DataLoader, DataLoader]:
    """Load channel-normalised CIFAR-100 with training crops and flips."""

    return _cifar_loaders(
        torchvision.datasets.CIFAR100, batch_size, data_root, _CIFAR100_STATS, augment=True
    )


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CARS_KAGGLE_ID = "eduardo4jesus/stanford-cars-dataset"
_CARS_ROOT_ENV = "OFF_BLOCK_HESSIAN_CARS_ROOT"


def _cars_root() -> str:
    """Use an explicit local Cars mirror; network access requires an opt-in."""
    root = os.environ.get(_CARS_ROOT_ENV)
    if root:
        if not os.path.isdir(root):
            raise FileNotFoundError(f"{_CARS_ROOT_ENV}={root!r} is not a directory")

        return root

    if not downloads_allowed():
        raise FileNotFoundError(
            f"Set {_CARS_ROOT_ENV} to an existing Stanford Cars mirror. "
            "Automatic dataset downloads are disabled."
        )

    import kagglehub

    return str(kagglehub.dataset_download(_CARS_KAGGLE_ID))


def _cars_transforms(image_size: int, *, train: bool) -> T.Compose:
    """Use mild training crops or a centre crop with ImageNet normalisation."""
    if train:
        crop = T.RandomResizedCrop(image_size, scale=(0.5, 1.0))
        spatial = [crop, T.RandomHorizontalFlip()]

    else:
        resize = int(round(image_size * 256 / 224))
        spatial = [T.Resize(resize), T.CenterCrop(image_size)]

    return T.Compose(
        [*spatial, T.ToTensor(), T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD)]
    )


def _stratified_split(
    labels: list[int], val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split each class with a seeded shuffle, keeping singletons in training.

    Non-singleton classes contribute at least one sample to each split.
    """

    import random
    from math import ceil

    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        by_class.setdefault(label, []).append(idx)

    rng = random.Random(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []

    for label in sorted(by_class):
        idxs = by_class[label][:]
        rng.shuffle(idxs)
        n = len(idxs)

        if n <= 1:
            train_idx.extend(idxs)
            continue

        n_val = min(max(1, ceil(val_fraction * n)), n - 1)
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


class ImagePathSplit(Dataset):
    """A (path, label) list with a transform; loads RGB images lazily via PIL."""

    def __init__(self, samples: list[tuple[str, int]], transform: T.Compose) -> None:
        """Keep the split paths and the transform applied on access."""
        self._samples = samples
        self._transform = transform

    def __len__(self) -> int:
        """Count the selected image paths."""
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load the indexed photograph and its class from the annotated split."""
        path, label = self._samples[index]
        with Image.open(path) as img:
            image = self._transform(img.convert("RGB"))
        return image, label


_StanfordCarsSplit = ImagePathSplit


class _WithSourceIDs(Dataset):
    """Keep the pre-split annotation index attached through shuffle and prefetch."""

    def __init__(self, split: ImagePathSplit, source_ids: list[int]) -> None:
        """Pair each row of the split with its original annotation ID."""
        self.split = split
        self.source_ids = source_ids

    def __len__(self) -> int:
        """Use the size of the underlying split before attaching identifiers."""
        return len(self.split)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        """Return the transformed sample with its original annotation ID."""
        x, y = self.split[index]
        return x, y, self.source_ids[index]


def _load_cars_train_samples(root: str) -> list[tuple[str, int]]:
    """Parse `cars_train_annos.mat` into [(image_path, label)] with labels in [0, 195]."""
    import scipy.io as sio

    annos_path = os.path.join(root, "car_devkit", "devkit", "cars_train_annos.mat")
    images_dir = os.path.join(root, "cars_train", "cars_train")

    if not os.path.isfile(annos_path) or not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"Unexpected Stanford Cars layout under {root!r}; expected "
            "car_devkit/devkit/cars_train_annos.mat and cars_train/cars_train/."
        )

    annotations = sio.loadmat(annos_path)["annotations"][0]

    samples: list[tuple[str, int]] = []
    for record in annotations:
        fname = str(record["fname"][0])
        label = int(record["class"][0, 0]) - 1  # MATLAB class labels start at one.
        samples.append((os.path.join(images_dir, fname), label))

    return samples


def _cub_column(path: Path) -> dict[int, str]:
    """Index each metadata column by the official image ID for joins."""
    fields: dict[int, str] = {}
    for row in path.read_text(encoding="utf-8").splitlines():
        key, value = row.split(maxsplit=1)
        idx = int(key)

        if idx <= 0 or idx in fields:
            raise ValueError(f"Invalid or repeated image ID in {path.name}")
        fields[idx] = value.strip()

    return fields


def _cub_annotations(root: Path) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """Align image names, class labels and split flags by annotation ID."""
    names = _cub_column(root / "images.txt")
    targets = _cub_column(root / "image_class_labels.txt")
    split = _cub_column(root / "train_test_split.txt")

    if not names or names.keys() != targets.keys() or names.keys() != split.keys():
        raise ValueError("Inconsistent CUB annotation IDs")

    if len(set(names.values())) != len(names) or not set(split.values()) <= {"0", "1"}:
        raise ValueError("Duplicate CUB filenames or invalid split flags")
    return names, targets, split


def load_cub_train_samples(root: Path) -> dict[int, tuple[str, int]]:
    """Read official CUB-200-2011 training images by ID, with zero-based labels."""
    names, targets, split = _cub_annotations(root)
    images = (root / "images").resolve()
    train = {}

    for idx, filename in sorted(names.items()):
        label, rel = _cub_image_path(idx, filename, targets[idx])
        if split[idx] != "1":
            continue

        path = images / rel
        if not path.resolve().is_relative_to(images) or not path.is_file():
            raise ValueError(f"Invalid CUB training file at ID {idx}")
        train[idx] = (str(path), label - 1)

    return train


def _cub_image_path(idx: int, filename: str, target: str) -> tuple[int, Path]:
    """Validate the annotated class and the path within its class directory."""
    label = int(target)
    rel = Path(filename)

    safe_relative = (
        len(rel.parts) == 2 and not rel.is_absolute() and ".." not in rel.parts
    )

    if not 1 <= label <= 200 or not safe_relative:
        raise ValueError(f"Invalid CUB filename or label at ID {idx}")

    if rel.suffix.lower() != ".jpg" or not rel.parts[0].startswith(f"{label:03d}."):
        raise ValueError(f"Invalid CUB filename or label at ID {idx}")

    return label, rel


def _large_image_loader(
    dataset: Dataset, batch_size: int, *, train: bool, num_workers: int
) -> DataLoader:
    """Request pinned batches and drop incomplete training batches only."""

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=train,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0, drop_last=train,
    )


def image_train_loader(
    samples: list[tuple[str, int]], source_ids: list[int],
    *, batch_size: int, image_size: int,

    augment: bool, num_workers: int, with_train_ids: bool,
) -> DataLoader:
    """Build a shuffled image loader that can carry original annotation IDs."""
    if len(samples) != len(source_ids):
        raise ValueError("Training IDs do not align with images")
    train_ds = ImagePathSplit(samples, _cars_transforms(image_size, train=augment))

    dataset = _WithSourceIDs(train_ds, source_ids) if with_train_ids else train_ds
    return _large_image_loader(dataset, batch_size, train=True, num_workers=num_workers)


def get_stanford_cars_loaders(
    batch_size: int, *, image_size: int = 224, augment: bool = True,
    val_fraction: float = 0.2, num_workers: int = 4,
    seed: int = 0, with_train_ids: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Load Stanford Cars with a stratified holdout from its labelled training data.

    Use a local mirror specified by ``OFF_BLOCK_HESSIAN_CARS_ROOT`` or explicitly
    enable downloads. ``with_train_ids`` appends each training sample's zero-based
    annotation index and preserves the split and sampler.
    """

    samples = _load_cars_train_samples(_cars_root())
    labels = [label for _, label in samples]
    train_idx, val_idx = _stratified_split(labels, val_fraction, seed)

    train_loader = image_train_loader(
        [samples[i] for i in train_idx], train_idx,
        batch_size=batch_size, image_size=image_size, augment=augment,
        num_workers=num_workers, with_train_ids=with_train_ids,
    )

    val_ds = ImagePathSplit(
        [samples[i] for i in val_idx], _cars_transforms(image_size, train=False)
    )
    val_loader = _large_image_loader(val_ds, batch_size, train=False, num_workers=num_workers)
    return train_loader, val_loader


_IMAGENET32_HF_ID = "benjamin-paine/imagenet-1k-32x32"


def _imagenet32_transforms(*, train: bool) -> T.Compose:
    """Normalise downsampled ImageNet images, with training augmentation if requested."""
    return _small_image_transforms((_IMAGENET_MEAN, _IMAGENET_STD), augment=train)


def _decode_local_image(
    record: dict[str, Any], decode: Callable[..., Image.Image]
) -> Image.Image:
    """Reject non-local references before passing the record to the image decoder."""

    from datasets.utils.file_utils import is_local_path

    path = record["path"]
    if record["bytes"] is None and path is not None and not is_local_path(path):
        raise ValueError(f"Cached ImageNet-32 sample points to remote image {path!r}")
    return decode(record)


class _HFImageClassification(Dataset):
    """Expose an image classification split with lazy RGB decoding and transforms."""

    def __init__(
        self, split: Any, transform: T.Compose, *, cached_only: bool = False
    ) -> None:
        """Wrap a split, deferring its image-availability check until access."""
        self._decode_cached: Callable[..., Image.Image] | None = None

        if cached_only:
            feature = split.features["image"]
            self._decode_cached = feature.decode_example
            split = split.cast_column("image", replace(feature, decode=False))

        self._split = split
        self._transform = transform

    def __len__(self) -> int:
        """Count examples in the cached ImageNet split."""
        return len(self._split)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Decode an RGB image and return its transformed tensor and label."""
        record = self._split[index]
        image = record["image"]
        if self._decode_cached is not None:
            image = _decode_local_image(image, self._decode_cached)

        return self._transform(image.convert("RGB")), int(record["label"])


def _load_imagenet32(*, cached_only: bool) -> Any:
    """Open the prepared dataset cache or explicitly enable Hub discovery."""

    try:
        from datasets import load_dataset
        from datasets.packaged_modules.cache.cache import Cache
    except ImportError as exc:
        raise ImportError("ImageNet-32 requires the Hugging Face datasets package.") from exc

    if not cached_only:
        return load_dataset(_IMAGENET32_HF_ID)

    # Hub discovery checks repository metadata before falling back to this cache.
    builder = Cache(
        repo_id=_IMAGENET32_HF_ID, dataset_name=_IMAGENET32_HF_ID.rsplit("/", 1)[1],
        version="auto", hash="auto",
    )
    return builder.as_dataset()


def get_imagenet32_loaders(
    batch_size: int, *, augment: bool = True, num_workers: int = 4
) -> tuple[DataLoader, DataLoader]:
    """Load the labelled train and validation splits of the gated ImageNet-32 mirror.

    The label space includes background at index zero. With downloads explicitly
    enabled, authenticate using the Hub's standard token configuration.
    """
    cached_only = not downloads_allowed()
    dataset = _load_imagenet32(cached_only=cached_only)

    train_ds = _HFImageClassification(
        dataset["train"], _imagenet32_transforms(train=augment), cached_only=cached_only
    )
    train_loader = _large_image_loader(train_ds, batch_size, train=True, num_workers=num_workers)

    val_ds = _HFImageClassification(
        dataset["validation"], _imagenet32_transforms(train=False), cached_only=cached_only
    )
    val_loader = _large_image_loader(val_ds, batch_size, train=False, num_workers=num_workers)
    return train_loader, val_loader
