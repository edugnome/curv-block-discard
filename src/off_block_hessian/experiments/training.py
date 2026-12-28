"""Train models and capture checkpoints for curvature measurements."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .config import TrainingConfig


@dataclass(frozen=True)
class StepCtx:
    """The live model and device minibatch for a hook that owns the update.

    ``step`` is the zero-based minibatch index across the training run.
    """

    model: nn.Module
    x: Tensor
    y: Tensor
    step: int
    device: torch.device


class Trainer:
    """Train a model with a built-in optimiser or a step hook."""

    def __init__(
        self, model: nn.Module, config: TrainingConfig, device: torch.device,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        step_hook: Callable[[StepCtx], None] | None = None,

        loss_fn: nn.Module | None = None,
    ) -> None:
        """Configure the optimiser, optional hook and classification loss."""

        self._model = model.to(device)
        self._config = config
        self._device = device
        self._loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()
        self._step_hook = step_hook

        self._step = 0

        self._optimizer = optimizer
        if optimizer is None and step_hook is None:
            self._optimizer = _make_optimizer(model, config)

        self._scheduler = None
        if self._optimizer is not None and config.scheduler == "cosine":
            self._scheduler = CosineAnnealingLR(self._optimizer, T_max=config.epochs)

    @property
    def loss_fn(self) -> nn.Module:
        """Return the criterion shared by training and evaluation."""
        return self._loss_fn

    @property
    def step_count(self) -> int:
        """Return the number of completed minibatch updates."""
        return self._step

    def train(
        self, train_loader: Iterable[tuple[Tensor, Tensor]],
        checkpoint_epochs: list[int] | None = None,
        *, on_epoch_end: Callable[[int], None] | None = None,
    ) -> dict[int, dict[str, Tensor]]:
        """Train and return CPU snapshots keyed by epoch.

        Epoch zero is the initial model. The default checkpoints are zero, the integer
        midpoint and ``epochs - 1``. The epoch callback receives the one-based epoch
        number after the scheduler step and snapshot. Exhausting the step budget still
        completes that epoch's bookkeeping.
        """

        epochs = self._config.epochs
        if checkpoint_epochs is None:
            checkpoint_epochs = [0, epochs // 2, epochs - 1]

        checkpoints: dict[int, dict[str, Tensor]] = {}

        if 0 in checkpoint_epochs:
            checkpoints[0] = self._snapshot()

        for epoch in range(epochs):
            self._train_epoch(train_loader)
            if self._scheduler is not None:
                self._scheduler.step()

            ep_num = epoch + 1
            if ep_num in checkpoint_epochs:
                checkpoints[ep_num] = self._snapshot()
            if on_epoch_end is not None:
                on_epoch_end(ep_num)

            if self._budget_exhausted():
                break

        # A requested final snapshot is still available after a budget stop.
        if epochs in checkpoint_epochs and epochs not in checkpoints:
            checkpoints[epochs] = self._snapshot()

        return checkpoints

    def restore(self, state_dict: dict[str, Tensor]) -> None:
        """Restore the model parameters and buffers from a snapshot."""
        self._model.load_state_dict(state_dict)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Return sample-weighted accuracy and loss on the supplied split."""

        self._model.eval()
        total_loss = 0.0
        correct = 0
        n = 0

        for x, y in loader:
            x, y = x.to(self._device), y.to(self._device)
            logits = self._model(x)
            loss = self._loss_fn(logits, y)

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += x.size(0)

        return {
            "test_acc": correct / max(n, 1),
            "test_loss": total_loss / max(n, 1),
        }

    def _budget_exhausted(self) -> bool:
        """True once the optional ``max_steps`` budget has been spent."""
        max_steps = self._config.max_steps
        return max_steps is not None and self._step >= max_steps

    def _train_epoch(self, loader: Iterable[tuple[Tensor, Tensor]]) -> None:
        """Process one epoch, stopping at the global minibatch budget."""
        self._model.train()
        for x, y in loader:
            if self._budget_exhausted():
                return

            self._update_batch(x.to(self._device), y.to(self._device))

            self._step += 1

    def _update_batch(self, x: Tensor, y: Tensor) -> None:
        """Dispatch the device minibatch to the built-in update or the step hook."""
        if self._step_hook is None:
            self._optimizer_step(x, y)
            return

        ctx = StepCtx(model=self._model, x=x, y=y, step=self._step, device=self._device)
        self._step_hook(ctx)

    def _optimizer_step(self, x: Tensor, y: Tensor) -> None:
        """Backpropagate, clip the gradient and take the built-in update."""
        assert self._optimizer is not None
        self._optimizer.zero_grad()
        loss = self._loss_fn(self._model(x), y)
        loss.backward()

        clip_grad_norm_(self._model.parameters(), max_norm=1.0)
        self._optimizer.step()

    def _snapshot(self) -> dict[str, Tensor]:
        """Clone the current state onto CPU for later measurements."""
        return {
            k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()
        }


def _make_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Construct the configured built-in SGD or Adam optimiser."""
    params = model.parameters()
    lr, decay = config.lr, config.weight_decay
    if config.optimizer == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=config.momentum, weight_decay=decay)

    return torch.optim.Adam(params, lr=lr, weight_decay=decay)
