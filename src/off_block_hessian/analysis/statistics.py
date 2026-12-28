"""Summaries across seeds and resolution of checkpoint labels."""

from __future__ import annotations

import math

import numpy as np


def _resolve_epoch(label: str, named: dict[str, int], total_epochs: int) -> int:
    """Resolve a named checkpoint or a numeric epoch within the run."""
    if label in named:
        return named[label]

    if not label.isdigit():
        raise ValueError(f"unknown checkpoint label {label!r}")

    epoch = int(label)
    if not 0 <= epoch <= total_epochs:
        raise ValueError(f"checkpoint epoch {epoch} is outside 0..{total_epochs}")

    return epoch


def checkpoint_epochs(total_epochs: int, labels: list[str]) -> list[int]:
    """Resolve unique checkpoint labels in the supplied order.

    The names ``init``, ``mid`` and ``final`` denote epoch zero, the integer midpoint
    and the last epoch. Numeric labels must lie within the run. Unknown or repeated
    epochs are errors, even when two different labels resolve to the same epoch.
    """
    named = {"init": 0, "mid": total_epochs // 2, "final": total_epochs}
    seen: dict[int, str] = {}

    for label in labels:
        epoch = _resolve_epoch(label, named, total_epochs)
        if epoch in seen:
            raise ValueError(f"labels {seen[epoch]!r} and {label!r} both resolve to epoch {epoch}")

        seen[epoch] = label

    return list(seen)


def mean_std(values: list[float]) -> dict[str, float]:
    """Return the mean and population standard deviation across seeds.

    Non-finite values propagate to the mean and leave the spread undefined (NaN).
    """
    arr = np.asarray(values, dtype=float)
    if np.all(np.isfinite(arr)):
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    with np.errstate(invalid="ignore"):
        mean = float(arr.mean())

    return {"mean": mean, "std": math.nan}
