"""Aggregate measured eigenvalue diagnostics across independent seeds."""

import statistics

import pytest
import torch

from off_block_hessian.experiments.conditioning import _aggregate
from off_block_hessian.hessian.spectrum import conditioning_from_spectrum


def test_conditioning_aggregation_uses_per_seed_spectra() -> None:
    """Compare seed-level maxima and negative fractions with direct calculations."""
    spectra = {"seed_1": [-0.5, 0.0, 1.0, 4.0], "seed_2": [-2.0, -1.0, 3.0, 12.0]}
    seeds = {}
    for key, values in spectra.items():
        full = conditioning_from_spectrum(torch.tensor(values), [0.1])

        seeds[key] = dict(full=full, blocks={}, test_acc=0.5)
    entry = _aggregate({"network": {"init": seeds}})["network"]["init"]
    assert entry["n_seeds"] == len(spectra)
    maxima = [max(values) for values in spectra.values()]

    stats = entry["full"]["lambda_max"]
    assert stats["mean"] == pytest.approx(statistics.mean(maxima))
    assert stats["std"] == pytest.approx(statistics.pstdev(maxima))
    fractions = [sum(x < 0 for x in v) / len(v) for v in spectra.values()]
    assert entry["full"]["neg_frac"]["mean"] == pytest.approx(statistics.mean(fractions))

    for key, values in spectra.items():
        assert entry["seeds"][key]["full"]["lambda_max"] == max(values)
