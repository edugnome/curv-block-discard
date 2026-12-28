"""Check which observations stay together in resampling and matching."""

import statistics

import numpy as np
import pytest
from scipy.stats import spearmanr

from off_block_hessian.analysis import architecture_statistics as architecture
from off_block_hessian.analysis.correlation import spearman_coupling_eps
from off_block_hessian.analysis.training_statistics import gap_closed
from off_block_hessian.records.article import Record


def test_constant_seed_gaps_have_no_within_seed_uncertainty() -> None:
    """Unequal strata keep their sizes even when their centres differ."""
    strata = [[0.25] * 2, [0.75] * 3, [1.25] * 5]
    seeds = {}

    for i, values in enumerate(strata):
        rows = [dict(m_kfac=0, m_overlay=-v, m_newton=-1) for v in values]
        seeds[f"seed_{i}"] = dict(model_decrease=rows)

    expected = statistics.median(v for values in strata for v in values)
    result = gap_closed(dict(seeds=seeds), n_boot=128)
    assert result["ci_low"] == result["median"] == result["ci_high"] == expected


def _refresh(coupling: np.ndarray, action: np.ndarray) -> Record:
    """Store the two measurements of each directed pair in one refresh."""
    values = zip(coupling, action, strict=True)
    pairs = {f"a->{i}": dict(coupling=c, eps=e) for i, (c, e) in enumerate(values)}
    return dict(pairs=pairs)


@pytest.mark.parametrize("second_size", [8, 11])
def test_record_bootstrap_carries_all_directed_pairs(second_size: int) -> None:
    """Two records give just three possible rank correlations under resampling."""
    rng = np.random.default_rng(16)
    samples = [rng.random((2, n)) for n in (8, second_size)]

    records = [_refresh(c, e) for c, e in samples]
    method = dict(seeds={"seed_1": dict(cross_term=records)})

    pooled = np.concatenate(samples, axis=1)
    possible = [spearmanr(*sample).statistic for sample in [*samples, pooled]]
    result = spearman_coupling_eps(method, n_boot=256)

    assert result["rho"] == pytest.approx(spearmanr(*pooled).statistic)
    assert result["ci_low"] == pytest.approx(min(possible))
    assert result["ci_high"] == pytest.approx(max(possible))


def test_accuracy_ties_keep_first_candidate_and_weight_seeds_equally() -> None:
    """Count the reused match in both pairs, then give the two seed means equal weight."""
    low = dict(test_acc=0.25, phi=0.125)
    mid = dict(test_acc=0.50, phi=0.25)
    high = dict(test_acc=0.75, phi=0.50)

    first = dict(seeds={"seed_1": low, "seed_2": high})
    residual = dict(init=first, final=dict(seeds={"seed_1": high}))
    both = dict(seeds={"seed_1": mid, "seed_2": mid})
    plain = dict(init=both, mid=both, final=dict(seeds={"seed_1": mid}))

    study = dict(resnet18=residual, plain_resnet18=plain)
    tolerance = mid["test_acc"] - low["test_acc"]
    result = architecture.accuracy_matched_delta_phi(study, tol=tolerance)
    expected = statistics.mean([low["phi"], high["phi"]]) - mid["phi"]

    assert result["n_pairs"] == len(both["seeds"]) + len(plain["final"]["seeds"])
    assert result["mean"] == pytest.approx(expected)
