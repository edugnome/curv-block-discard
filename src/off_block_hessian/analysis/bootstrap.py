"""Percentile intervals for seed means and refresh-level medians."""

import math
from collections.abc import Iterator, Sequence

import numpy as np

from off_block_hessian.records.article import Record

N_BOOT = 10_000
RNG_SEED = 0
_BATCH_SIZE = 200


def seed_number(name: str) -> tuple[int, str]:
    """Sort seed labels by numeric suffix, with non-numeric labels last."""
    _, _, number = name.partition("_")
    return (int(number), name) if number.isdigit() else (2**63 - 1, name)


def sorted_seeds(seeds: Record) -> list[tuple[str, Record]]:
    """Fix the stratum order independently of the order of the input runs."""
    return sorted(seeds.items(), key=lambda item: seed_number(item[0]))


def batches(n: int, size: int = _BATCH_SIZE) -> Iterator[tuple[int, int]]:
    """Bound the memory used by resampled records and their rank matrices."""
    for start in range(0, n, size):
        yield start, min(size, n - start)


def percentile_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Take equal tails of the finite replicates, excluding undefined statistics."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan, math.nan

    tail = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    return float(lo), float(hi)


def mean_interval(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """Resample paired differences across seeds, keeping each pair intact."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_boot, values.size))
    return percentile_ci(values[indices].mean(axis=1))


def stratified_medians(
    strata: Sequence[np.ndarray], n_boot: int, seed: int
) -> np.ndarray:
    """Resample within each non-empty seed, then take one median across all records.

    Draw each seed's whole batch before the next seed. Changing the batch size
    changes which draws belong to a replicate when several seeds contribute.
    """
    rng = np.random.default_rng(seed)
    medians = np.empty(n_boot)

    for start, size in batches(n_boot):
        samples = [s[rng.integers(0, s.size, size=(size, s.size))] for s in strata]
        records = np.concatenate(samples, axis=1)
        medians[start : start + size] = np.median(records, axis=1)

    return medians
