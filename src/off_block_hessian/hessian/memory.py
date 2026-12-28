"""Track CUDA allocation peaks across nested measurements on the same device."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch

_run_peak: dict[int, int] = {}
_open: list[tuple[int, list[int]]] = []


def _index(device: torch.device) -> int:
    """Resolve an unnumbered CUDA device to the current device index."""
    return torch.cuda.current_device() if device.index is None else device.index


@contextmanager
def measure_peak(device: torch.device) -> Iterator[list[int]]:
    """Write the transient peak in bytes to the yielded cell on exit.

    Subtract the allocation at entry to measure the transient increase over
    resident tensors. On other devices the cell stays zero.
    """

    result = [0]
    if device.type != "cuda":
        yield result
        return

    index = _index(device)
    counter = torch.cuda.max_memory_allocated(device)
    _run_peak[index] = max(_run_peak.get(index, 0), counter)

    # A reset also erases the live peak for every enclosing measurement.
    for outer_index, cell in _open:
        if outer_index == index:
            cell[0] = max(cell[0], counter)

    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    cell = [base]
    _open.append((index, cell))

    try:
        yield result
    finally:
        _open.pop()

        peak = max(cell[0], torch.cuda.max_memory_allocated(device))
        result[0] = max(0, peak - base)


def run_peak_allocated(device: torch.device) -> int:
    """Combine the current allocation peak with those recorded before resets."""
    if device.type != "cuda":
        return 0

    return max(
        _run_peak.get(_index(device), 0), torch.cuda.max_memory_allocated(device)
    )
