"""Sample curvature batches and store and restore measured checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from off_block_hessian.analysis.statistics import checkpoint_epochs as checkpoint_epochs
from off_block_hessian.analysis.statistics import mean_std as mean_std


def epoch_to_label(epoch: int, total: int) -> str:
    """Name an epoch using the canonical checkpoint labels or its decimal number."""
    if epoch == 0:
        return "init"
    if epoch == total:
        return "final"

    if epoch == total // 2:
        return "mid"
    return str(epoch)


def sample_hessian_batch(
    loader: DataLoader, batch_size: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Take the first ``batch_size`` validation examples in loader order."""
    xs, ys = [], []
    n = 0

    for x, y in loader:
        xs.append(x)
        ys.append(y)
        n += x.size(0)

        if n >= batch_size:
            break

    x_cat = torch.cat(xs)[:batch_size].to(device)
    y_cat = torch.cat(ys)[:batch_size].to(device)
    return x_cat, y_cat


def checkpoint_filename(arch: str, seed: int, epoch: int) -> str:
    """Return the filename that identifies a checkpoint within its run."""
    return f"{arch}_seed{seed}_ep{epoch}.pt"


def save_checkpoints(
    states: dict[int, dict[str, Tensor]], output_dir: Path, *, arch: str, seed: int
) -> dict[str, str]:
    """Store snapshots and return their paths relative to the run output directory."""

    target = output_dir / "checkpoints"
    target.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    for epoch, state in sorted(states.items()):
        name = checkpoint_filename(arch, seed, epoch)
        with (target / name).open("xb") as stream:
            torch.save(state, stream)
        paths[str(epoch)] = f"checkpoints/{name}"

    return paths


def load_checkpoints(
    checkpoints_dir: Path, *, arch: str, seed: int, epochs: list[int]
) -> dict[int, dict[str, Tensor]]:
    """Restore all requested snapshots to CPU from the run output directory.

    ``checkpoints_dir`` is the parent of the ``checkpoints`` subdirectory.
    Raise ``FileNotFoundError`` for the first missing snapshot.
    """
    target = checkpoints_dir / "checkpoints"
    states: dict[int, dict[str, Tensor]] = {}

    for epoch in epochs:
        path = target / checkpoint_filename(arch, seed, epoch)
        if not path.is_file():
            snapshot = f"arch={arch!r} seed={seed} epoch={epoch}"
            hint = "Use the run output directory that contains checkpoints/."

            raise FileNotFoundError(f"No checkpoint for {snapshot} at {path}. {hint}")

        states[epoch] = torch.load(path, map_location="cpu", weights_only=True)

    return states
