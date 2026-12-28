"""Compare discarded Hessian mass across ResNet architectures and checkpoints.

The CIFAR and ImageNet-32 profiles compare trained networks. On Stanford Cars
we measure a pretrained backbone with a new classifier before fine-tuning.
Phi depends on the partition as well as on the weights and diagonal norms.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from . import data, models, protocol
from .cli import Experiment, override
from .config import Exp8Config

# isort: split

from .arguments import IMAGE_PROFILES
from .data import get_cifar100_image_loaders
from .models import SegmentedResNet18

# isort: split

from .phi import measure_phi, measure_phi_and_diag_frob, profile_statistics
from .provenance import META_KEY, provenance
from .regroup import Regrouped
from .training import Trainer
from .utils import set_seed

logger = logging.getLogger(__name__)
_SPLIT_SEED = 0


def _build_loaders(cfg: Exp8Config) -> tuple[DataLoader, DataLoader]:
    """Use the same train and validation split for every architecture and seed."""
    size = cfg.training.batch_size
    if cfg.dataset == "cifar100":
        return get_cifar100_image_loaders(size)

    if cfg.dataset == "cifar10":
        return data.get_cifar10_image_loaders(size)
    if cfg.dataset == "imagenet32":
        return data.get_imagenet32_loaders(size, num_workers=cfg.num_workers)

    if cfg.dataset == "stanford_cars":
        split: dict[str, Any] = {"num_workers": cfg.num_workers, "seed": _SPLIT_SEED}
        return data.get_stanford_cars_loaders(
            size, image_size=cfg.image_size, augment=False, **split
        )

    raise ValueError(f"unknown dataset {cfg.dataset!r}")


def _build_model(cfg: Exp8Config, arch: str) -> SegmentedResNet18:
    """Construct the requested stage partition, scaling all widths for wide models."""
    if cfg.pretrained and arch != "resnet50":
        raise ValueError(f"pretrained weights require 'resnet50', got {arch!r}")

    classes = cfg.num_classes
    if arch == "resnet50":
        return models.SegmentedResNet50(num_classes=classes, pretrained=cfg.pretrained)
    if arch == "resnet34":
        return models.SegmentedResNet34(num_classes=classes)

    if arch == "plain_resnet18":
        return models.SegmentedPlainResNet18(num_classes=classes)
    if arch == "resnet18":
        return SegmentedResNet18(num_classes=classes)

    if arch.startswith("resnet18_w"):
        width = float(arch.removeprefix("resnet18_w"))
        return models.SegmentedWideResNet18(num_classes=classes, width_mult=width)

    raise ValueError(f"unknown arch {arch!r}")


def _checkpoint_statistics(seeds: dict[str, Any]) -> dict[str, Any]:
    """Retain the measurements and summarise a checkpoint across seeds."""
    reports = list(seeds.values())
    phi = [r["phi"] for r in reports]
    accuracy = [r["test_acc"] for r in reports]

    summary: dict[str, Any] = {
        "phi_mean": float(np.mean(phi)),
        "phi_std": float(np.std(phi)),
        **profile_statistics(reports),
    }

    summary["test_acc_mean"] = float(np.mean(accuracy))
    summary["test_acc_std"] = float(np.std(accuracy))
    summary["n_seeds"] = len(reports)
    summary["seeds"] = seeds
    return summary


def aggregate(raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Keep architectures and checkpoints separate when averaging over seeds."""
    return {
        arch: {label: _checkpoint_statistics(seeds) for label, seeds in epochs.items()}
        for arch, epochs in raw.items()
    }


def _measure_checkpoint(
    cfg: Exp8Config,
    device: torch.device,

    trainer: Trainer,
    model: SegmentedResNet18,
    state: dict[str, Tensor],
    val_loader: DataLoader,

    *,
    seed: int,
    ckpt_paths: dict[str, str],
) -> dict[str, Any]:
    """Measure one validation batch at the restored weights and running statistics."""

    trainer.restore(state)
    model.to(device)
    model.eval()

    x, y = protocol.sample_hessian_batch(val_loader, cfg.hessian_batch_size, device)
    loss = trainer.loss_fn
    report = measure_phi(model, x, y, loss, cfg.n_probes, with_rank1=cfg.with_rank1)
    report["test_acc"] = trainer.evaluate(val_loader)["test_acc"]

    if cfg.save_checkpoints:
        report["checkpoints"] = ckpt_paths

    if cfg.probe_sweep:
        # The sweep shares a stream independent of the preceding measurement.
        gen = torch.Generator(device=device).manual_seed(seed)
        estimates = {}

        for count in cfg.probe_sweep:
            estimates[str(count)] = measure_phi(
                model, x, y, loss, count, generator=gen
            )["phi"]

        report["phi_by_probes"] = estimates

    if cfg.granularity:
        # Reuse the measured stage partition; omit the pair field for finer partitions.
        levels = [level for level in cfg.granularity if level != "stage"]
        profiles = {}
        for level in levels:
            grouped = Regrouped(model, level)

            profiles[level] = measure_phi_and_diag_frob(
                grouped, x, y, loss, cfg.n_probes
            )

        report["phi_by_granularity"] = {k: v["phi"] for k, v in profiles.items()}
        report["diag_frob_by_granularity"] = {
            k: v["diag_frob"] for k, v in profiles.items()
        }

    return report


class Exp8Runner:
    """Measure the same checkpoint profiles after training or loading saved weights."""

    def __init__(self, config: Exp8Config, device: torch.device) -> None:
        """Choose architectures, checkpoint schedule and measurement device."""
        self._cfg = config
        self._device = device

    def _checkpoints(
        self, trainer: Trainer, arch: str, seed: int
    ) -> dict[int, dict[str, Tensor]]:
        """Read saved checkpoints or train with a fresh loader for this seed."""
        cfg = self._cfg
        epochs = protocol.checkpoint_epochs(cfg.training.epochs, cfg.checkpoint_epochs)

        if cfg.restore_checkpoints_dir is not None:
            root = Path(cfg.restore_checkpoints_dir)
            logger.info("Restoring checkpoints from %s", root)
            return protocol.load_checkpoints(root, arch=arch, seed=seed, epochs=epochs)

        # Start fresh workers to isolate the augmentation state of each seed.
        train_loader, _ = _build_loaders(cfg)
        return trainer.train(train_loader, checkpoint_epochs=epochs)

    def _run_seed(self, arch: str, seed: int, val_loader: DataLoader) -> dict[str, Any]:
        """Measure the requested checkpoints for one initialisation."""
        cfg = self._cfg
        set_seed(seed, deterministic=cfg.training.deterministic)

        model = _build_model(cfg, arch)
        trainer = Trainer(model, cfg.training, self._device)
        states = self._checkpoints(trainer, arch, seed)

        paths: dict[str, str] = {}
        if cfg.save_checkpoints:
            paths = protocol.save_checkpoints(
                states, Path(cfg.output_dir), arch=arch, seed=seed
            )

        run = cfg, self._device, trainer, model
        reports = {}
        for epoch, state in states.items():
            label = protocol.epoch_to_label(epoch, cfg.training.epochs)

            reports[label] = _measure_checkpoint(
                *run, state, val_loader, seed=seed, ckpt_paths=paths
            )

        return reports

    def run(self) -> dict[str, Any]:
        """Share the validation split and summarise each architecture and checkpoint."""
        _, val_loader = _build_loaders(self._cfg)
        raw: dict[str, dict[str, Any]] = {arch: {} for arch in self._cfg.archs}

        for arch in self._cfg.archs:
            for seed in self._cfg.training.seeds:
                logger.info("Architecture %s, seed %d", arch, seed)
                reports = self._run_seed(arch, seed, val_loader)

                for label, report in reports.items():
                    raw[arch].setdefault(label, {})[f"seed_{seed}"] = report

        return {META_KEY: provenance(self._cfg, experiment="exp8"), **aggregate(raw)}


def build_config(args: argparse.Namespace) -> Exp8Config:
    """Apply explicit overrides and match the classifier size to the dataset."""
    base = IMAGE_PROFILES[args.profile]()
    schedule = ("epochs", "seeds", "batch_size", "max_steps")
    training = override(base.training, **{k: getattr(args, k) for k in schedule})

    model = ("dataset", "archs", "num_workers", "checkpoint_epochs")
    probes = ("n_probes", "hessian_batch_size", "probe_sweep", "granularity")
    fields = {k: getattr(args, k) for k in model + probes}
    if args.dataset is not None:
        fields["num_classes"] = data.DATASET_NUM_CLASSES[args.dataset]

    fields["output_dir"] = args.output_dir or f"results/exp8_{args.profile}"
    fields["restore_checkpoints_dir"] = args.restore_checkpoints_dir
    fields["save_checkpoints"] = args.save_checkpoints
    fields["with_rank1"] = args.with_rank1
    return override(base, training=training, **fields)


SPEC = Experiment(
    name="exp8",

    build_config=build_config,
    run=Exp8Runner,
    default_output_dir=lambda args: f"results/exp8_{args.profile}",
)
