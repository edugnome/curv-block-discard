"""Deterministic backend settings and the global training step budget."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from off_block_hessian.experiments.config import TrainingConfig
from off_block_hessian.experiments.data import get_synthetic_classification_loaders
from off_block_hessian.experiments.training import StepCtx, Trainer
from off_block_hessian.experiments.utils import deterministic_mode, set_seed

_DEVICE = torch.device("cpu")


def _determinism_flags() -> tuple[bool, bool, bool]:
    """Read the algorithm and cuDNN determinism settings."""
    cudnn = torch.backends.cudnn
    return torch.are_deterministic_algorithms_enabled(), cudnn.deterministic, cudnn.benchmark


def _set_determinism_flags(flags: tuple[bool, bool, bool]) -> None:
    """Set the three backend flags as one test fixture state."""
    algorithms, cudnn_deterministic, cudnn_benchmark = flags
    torch.use_deterministic_algorithms(algorithms)
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark


def test_deterministic_mode_restores_state() -> None:
    """The context enables deterministic kernels and restores its enclosing settings."""
    saved = _determinism_flags()

    try:
        _set_determinism_flags((False, False, True))
        with deterministic_mode():
            assert _determinism_flags() == (True, True, False)

        assert _determinism_flags() == (False, False, True)
    finally:
        _set_determinism_flags(saved)


def test_set_seed_without_deterministic_keeps_flags() -> None:
    """Preserve backend settings when seeding with deterministic=False."""
    saved = _determinism_flags()

    try:
        _set_determinism_flags((False, False, True))
        set_seed(0, deterministic=False)

        assert _determinism_flags() == (False, False, True)

        set_seed(0)

        assert _determinism_flags() == (True, True, False)
    finally:
        _set_determinism_flags(saved)


def test_max_steps_stops_training() -> None:
    """A spent step budget still allows the current epoch callback to run."""
    torch.manual_seed(0)
    train_loader, _ = get_synthetic_classification_loaders(
        16, in_dim=8, num_classes=3, n_train=64, n_val=16
    )

    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 3))
    cfg = TrainingConfig(
        lr=0.1, epochs=3, optimizer="sgd", scheduler="none", max_steps=6
    )

    steps: list[int] = []
    epochs_ended: list[int] = []

    def hook(ctx: StepCtx) -> None:
        """Record the step delivered to each minibatch hook."""
        steps.append(ctx.step)

    trainer = Trainer(model, cfg, _DEVICE, step_hook=hook)
    trainer.train(train_loader, checkpoint_epochs=[], on_epoch_end=epochs_ended.append)

    assert cfg.max_steps is not None
    assert steps == list(range(cfg.max_steps))
    assert trainer.step_count == cfg.max_steps

    last_epoch = math.ceil(cfg.max_steps / len(train_loader))
    assert epochs_ended == list(range(1, last_epoch + 1))
