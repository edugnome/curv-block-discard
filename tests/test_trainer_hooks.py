"""Minibatch updates from the built-in optimiser or a user hook."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from off_block_hessian.experiments.config import TrainingConfig  # noqa: E402
from off_block_hessian.experiments.training import StepCtx, Trainer  # noqa: E402

_DEVICE = torch.device("cpu")


def _tiny_setup(seed: int = 0) -> tuple[nn.Module, DataLoader]:
    """Provide a seeded classifier and a small minibatch stream."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    x = torch.randn(12, 4)
    y = torch.randint(0, 3, (12,))

    loader = DataLoader(TensorDataset(x, y), batch_size=4)  # Three minibatches per epoch.
    return model, loader


def _flat(model: nn.Module) -> torch.Tensor:
    """Concatenate detached model parameters into a flat vector."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _cfg() -> TrainingConfig:
    """Use one training epoch at a constant learning rate."""
    return TrainingConfig(lr=0.1, epochs=1, optimizer="sgd", scheduler="none")


def test_default_optimizer_trains() -> None:
    """The built-in update moves trainable parameters."""
    model, loader = _tiny_setup()
    before = _flat(model).clone()
    trainer = Trainer(model, _cfg(), _DEVICE)
    trainer.train(loader, checkpoint_epochs=[1])

    assert not torch.allclose(before, _flat(model)), "default SGD must update params"


def test_injected_optimizer_is_used() -> None:
    """A zero learning rate in the injected optimiser leaves weights unchanged."""
    model, loader = _tiny_setup()
    # The injected optimiser uses lr=0, whereas the configured SGD uses lr=0.1.
    # Unchanged parameters confirm that the injected optimiser owns the update.
    injected = torch.optim.SGD(model.parameters(), lr=0.0)
    before = _flat(model).clone()
    trainer = Trainer(model, _cfg(), _DEVICE, optimizer=injected)

    trainer.train(loader, checkpoint_epochs=[1])
    assert torch.allclose(before, _flat(model)), "injected lr=0 must freeze params"


def test_step_hook_owns_update() -> None:
    """The hook receives each minibatch and supplies the only update."""
    model, loader = _tiny_setup()
    first_param = next(iter(model.parameters()))
    delta = 0.01
    seen: list[StepCtx] = []

    def hook(ctx: StepCtx) -> None:
        """Record the hook context and apply a known displacement."""
        seen.append(ctx)
        with torch.no_grad():
            first_param.add_(delta)

    before_first = first_param.detach().clone()
    trainer = Trainer(model, _cfg(), _DEVICE, step_hook=hook)
    trainer.train(loader, checkpoint_epochs=[1])

    assert [c.step for c in seen] == list(range(len(loader)))
    assert all(c.model is model for c in seen), "ctx.model must be the trained model"
    assert all(c.x.shape == (4, 4) and c.y.shape == (4,) for c in seen), (
        "ctx batch shapes wrong"
    )

    # The hook adds delta once per minibatch and accounts for the entire change.
    assert torch.allclose(first_param.detach(), before_first + len(loader) * delta), (
        "hook update not applied"
    )
