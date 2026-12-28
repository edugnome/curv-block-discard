"""Compare the spectra of the Hessian and its diagonal blocks on CIFAR-10.

For plain and residual MLPs, diagonalise the full activation Hessian and its
blocks in float64. For ResNet-18, estimate the extremes of the parameter
Hessian by Lanczos and its squared Frobenius norm by Hutchinson probes.
The damped condition number is infinite when the smallest shifted eigenvalue
is non-positive. Only the exact spectra give the negative eigenvalue fraction.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from itertools import combinations_with_replacement
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from off_block_hessian.hessian import ExactBlockHessian, ParamBlockEstimator, spectrum
from off_block_hessian.hessian.param_space import ParamGroupedModel
from off_block_hessian.hessian.types import LayerID

from . import data, protocol
from .cli import Experiment, override
from .config import Exp10Config, TrainingConfig
from .models import PlainMLP, ResidualMLP, SegmentedResNet18
from .training import Trainer

# isort: split

from .utils import deterministic_mode, set_seed

logger = logging.getLogger(__name__)
_MLP_ARCHS = {"plain": PlainMLP, "residual": ResidualMLP}
_RESNET_ARCH = "resnet18"

LoaderFactory = Callable[[str], tuple[DataLoader, DataLoader]]
Measurement = Callable[[nn.Module, Tensor, Tensor, nn.Module], dict[str, Any]]
Loss = Callable[[Tensor, Tensor], Tensor]


def _ranges(sizes: dict[LayerID, int]) -> dict[LayerID, slice]:
    """Assign contiguous coordinates in the supplied layer order."""
    ranges = {}
    offset = 0

    for name, size in sizes.items():
        ranges[name] = slice(offset, offset + size)
        offset += size
    return ranges


def assemble_activation_hessian(
    model: PlainMLP | ResidualMLP, x: Tensor, y: Tensor, loss_fn: Loss
) -> tuple[Tensor, dict[LayerID, slice]]:
    """Compute each upper block once and symmetrise to remove float32 round-off."""
    names = model.get_layer_names()
    pairs = list(combinations_with_replacement(names, 2))

    result = ExactBlockHessian(model, loss_fn).compute_all_blocks(x, y, pairs)
    sizes = {name: result.layer_dims[name] for name in names}
    ranges = _ranges(sizes)
    dim = sum(sizes.values())
    matrix = torch.zeros(dim, dim, dtype=torch.float64)

    for v, w in pairs:
        block = result.blocks[(v, w)].matrix.detach().to("cpu", torch.float64)
        matrix[ranges[v], ranges[w]] = block
        if w != v:
            matrix[ranges[w], ranges[v]] = block.T

    return (matrix + matrix.T) / 2, ranges


def exact_conditioning(
    model: PlainMLP | ResidualMLP,
    x: Tensor,
    y: Tensor,

    loss_fn: Loss,
    lambdas: list[float],
    *,
    neg_tol: float,
) -> dict[str, Any]:
    """Keep the full spectrum and summarise each diagonal activation block."""

    with deterministic_mode():
        matrix, ranges = assemble_activation_hessian(model, x, y, loss_fn)

    eigenvalues = torch.linalg.eigvalsh(matrix)
    full = spectrum.conditioning_from_spectrum(eigenvalues, lambdas, neg_tol=neg_tol)
    full["eigenvalues"] = eigenvalues.tolist()

    blocks = {}
    for name, span in ranges.items():
        values = torch.linalg.eigvalsh(matrix[span, span])

        blocks[name] = spectrum.conditioning_from_spectrum(
            values, lambdas, neg_tol=neg_tol
        )
    return {"full": full, "blocks": blocks}


def _block_ranges(groups: dict[LayerID, list[nn.Parameter]]) -> dict[LayerID, slice]:
    """Locate the parameter blocks in the estimator's flat vector."""
    return _ranges({v: sum(p.numel() for p in params) for v, params in groups.items()})


def _block_hvp(
    hvp: spectrum.HVPClosure, block: slice, total_dim: int
) -> spectrum.HVPClosure:
    """Restrict the full Hessian product to a diagonal parameter block."""

    def action(z: Tensor) -> Tensor:
        """Embed the local vector, multiply, and select the same coordinates."""
        full = torch.zeros(total_dim, device=z.device, dtype=z.dtype)
        full[block] = z
        return hvp(full)[block]

    return action


def matrix_free_block_conditioning(
    model: ParamGroupedModel,
    x: Tensor,

    y: Tensor,
    loss_fn: Loss,
    lambdas: list[float],

    *,
    n_lanczos_iter: int,
    n_probes: int,
    seed: int,
) -> dict[str, Any]:
    """Use one gradient graph and probe stream for the full operator then its blocks."""

    with deterministic_mode():
        curvature = ParamBlockEstimator(model, loss_fn).curvature(x, y)
        total_dim = curvature.flat_grad.numel()
        device = curvature.flat_grad.device
        generator = torch.Generator(device=device).manual_seed(seed)

        budgets: dict[str, Any] = {"n_iter": n_lanczos_iter, "n_probes": n_probes}
        budgets.update(device=device, generator=generator)

        full = spectrum.matrix_free_conditioning(
            curvature.hvp, total_dim, lambdas, **budgets
        )

        blocks = {}
        for name, span in _block_ranges(model.get_param_groups()).items():
            action = _block_hvp(curvature.hvp, span, total_dim)

            dim = span.stop - span.start
            blocks[name] = spectrum.matrix_free_conditioning(
                action, dim, lambdas, **budgets
            )

    return {"full": full, "blocks": blocks}


def _aggregate_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Average scalar diagnostics by damping, leaving spectra in the seed records."""
    aggregated: dict[str, Any] = {}

    for key, ref in records[0].items():
        if isinstance(ref, dict):
            aggregated[key] = {
                k: protocol.mean_std([r[key][k] for r in records]) for k in ref
            }

        elif isinstance(ref, (int, float)):
            aggregated[key] = protocol.mean_std([r[key] for r in records])

    return aggregated


def _checkpoint_statistics(seeds: dict[str, Any]) -> dict[str, Any]:
    """Compare the full operator and matching blocks across initialisations."""
    reports = list(seeds.values())

    accuracy = [r["test_acc"] for r in reports]
    blocks = {
        block: _aggregate_record([r["blocks"][block] for r in reports])
        for block in reports[0]["blocks"]
    }

    summary: dict[str, Any] = {
        "full": _aggregate_record([r["full"] for r in reports]),
        "blocks": blocks,
    }

    summary["test_acc_mean"] = float(np.mean(accuracy))
    summary["test_acc_std"] = float(np.std(accuracy))
    summary["n_seeds"] = len(reports)
    summary["seeds"] = seeds
    return summary


def _aggregate(raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarise the spectra at each measured checkpoint within an architecture."""
    return {
        arch: {label: _checkpoint_statistics(seeds) for label, seeds in epochs.items()}
        for arch, epochs in raw.items()
    }


class Exp10Runner:
    """Measure exact activation spectra or matrix-free parameter spectra."""

    def __init__(
        self,
        config: Exp10Config,
        device: torch.device,

        *,
        loaders: LoaderFactory | None = None,
    ) -> None:
        """Default to the CIFAR-10 loaders and accept a custom loader factory."""

        self._cfg = config
        self._device = device
        self._loaders: LoaderFactory = loaders or self._cifar10_loaders

    def run(self) -> dict[str, Any]:
        """Return the selected measurements and their common spectral settings."""
        spectral = ("lambdas", "n_lanczos_iter", "n_probes", "neg_tol")
        settings = spectral + ("hessian_batch_size", "depth", "width")
        meta = {k: getattr(self._cfg, k) for k in settings}
        meta["lambdas"] = list(self._cfg.lambdas)

        results: dict[str, Any] = {"meta": meta}
        runners = {"mlp": self._run_mlp, _RESNET_ARCH: self._run_resnet}
        for part in self._cfg.parts:
            if part not in runners:
                raise ValueError(f"unknown part {part!r}; expected 'mlp' or 'resnet18'")

            logger.info("Measuring %s spectra", part)
            results[part] = runners[part]()
        return results

    def _run_mlp(self) -> dict[str, Any]:
        """Use the same seed schedule for plain and residual MLPs."""
        cfg = self._cfg
        loaders = self._loaders("mlp")
        raw: dict[str, dict[str, Any]] = {arch: {} for arch in _MLP_ARCHS}

        def measure(model: nn.Module, x: Tensor, y: Tensor, loss_fn: nn.Module) -> dict:
            """Diagonalise the activation Hessian of this checkpoint."""
            assert isinstance(model, (PlainMLP, ResidualMLP))
            return exact_conditioning(
                model, x, y, loss_fn, cfg.lambdas, neg_tol=cfg.neg_tol
            )

        for seed in cfg.mlp_training.seeds:
            for arch, model_cls in _MLP_ARCHS.items():
                logger.info("Architecture %s, seed %d", arch, seed)
                set_seed(seed, deterministic=cfg.mlp_training.deterministic)

                kwargs: dict[str, Any] = {"width": cfg.width, "depth": cfg.depth}
                if model_cls is PlainMLP:
                    kwargs["use_layernorm"] = cfg.use_layernorm
                model = model_cls(**kwargs)

                records = self._train_and_measure(
                    model, cfg.mlp_training, *loaders, measure
                )
                for ckpt, record in records.items():
                    raw[arch].setdefault(ckpt, {})[f"seed_{seed}"] = record

        return _aggregate(raw)

    def _run_resnet(self) -> dict[str, Any]:
        """Start the probe stream afresh at each checkpoint of a given seed."""
        cfg = self._cfg
        loaders = self._loaders(_RESNET_ARCH)
        raw: dict[str, dict[str, Any]] = {_RESNET_ARCH: {}}

        for seed in cfg.resnet_training.seeds:
            logger.info("Architecture %s, seed %d", _RESNET_ARCH, seed)
            set_seed(seed, deterministic=cfg.resnet_training.deterministic)
            model = SegmentedResNet18(num_classes=10)

            def measure(
                model: nn.Module, x: Tensor, y: Tensor, loss_fn: nn.Module, seed=seed
            ) -> dict:
                """Estimate the spectrum using the trajectory's seed."""

                assert isinstance(model, SegmentedResNet18)

                budgets = {
                    "n_lanczos_iter": cfg.n_lanczos_iter,
                    "n_probes": cfg.n_probes,
                }

                return matrix_free_block_conditioning(
                    model, x, y, loss_fn, cfg.lambdas, seed=seed, **budgets
                )

            records = self._train_and_measure(
                model, cfg.resnet_training, *loaders, measure
            )
            for ckpt, record in records.items():
                raw[_RESNET_ARCH].setdefault(ckpt, {})[f"seed_{seed}"] = record

        return _aggregate(raw)

    def _train_and_measure(
        self,
        model: nn.Module,
        training: TrainingConfig,

        train_loader: DataLoader,
        val_loader: DataLoader,
        measure: Measurement,
    ) -> dict[str, Any]:
        """Restore each checkpoint before measuring on the validation batch."""

        cfg = self._cfg
        trainer = Trainer(model, training, self._device)
        epochs = protocol.checkpoint_epochs(training.epochs, cfg.checkpoint_epochs)
        checkpoints = trainer.train(train_loader, checkpoint_epochs=epochs)

        records = {}
        for epoch, state in checkpoints.items():
            trainer.restore(state)
            model.to(self._device)
            model.eval()

            x, y = protocol.sample_hessian_batch(
                val_loader, cfg.hessian_batch_size, self._device
            )

            record = measure(model, x, y, trainer.loss_fn)
            record["test_acc"] = trainer.evaluate(val_loader)["test_acc"]
            records[protocol.epoch_to_label(epoch, training.epochs)] = record

        return records

    def _cifar10_loaders(self, part: str) -> tuple[DataLoader, DataLoader]:
        """Use flattened images for MLPs and augmented images for ResNet-18."""
        if part == "mlp":
            return data.get_cifar10_loaders(self._cfg.mlp_training.batch_size)
        if part == _RESNET_ARCH:
            return data.get_cifar10_image_loaders(self._cfg.resnet_training.batch_size)

        raise ValueError(f"unknown part {part!r}")


def build_config(args: argparse.Namespace) -> Exp10Config:
    """Apply common training overrides to each architecture’s own defaults."""
    base = Exp10Config()
    schedule = {k: getattr(args, k) for k in ("seeds", "epochs", "max_steps")}

    model = ("depth", "width", "hessian_batch_size")
    spectral = ("lambdas", "n_lanczos_iter", "n_probes")

    options = {k: getattr(args, k) for k in model + spectral}
    options["mlp_training"] = override(base.mlp_training, **schedule)
    options["resnet_training"] = override(base.resnet_training, **schedule)
    return override(base, parts=args.part, **options)


SPEC = Experiment(
    name="exp10",

    build_config=build_config,
    run=Exp10Runner,
    default_output_dir=lambda args: "results/exp10",
)
