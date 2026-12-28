"""Reference values for the off-block share Phi of the squared Hessian norm.

Block sizes give a reference for equal mean squared entries. The measured
profile of diagonal norms gives a different reference: a sharp upper bound
for a positive semidefinite Hessian. For arbitrary indefinite Hessians, both
values serve only as references. A rank-one matrix attains the profile bound.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def _scaled_profile(x: Sequence[float] | Mapping[str, float]) -> list[float]:
    """Remove the common scale before squaring finite, non-negative weights."""
    values = list(x.values()) if isinstance(x, Mapping) else list(x)
    if not any(values) or any(v < 0 or not math.isfinite(v) for v in values):
        raise ValueError("a finite non-negative profile of positive mass is required")

    # A power-of-two scale preserves the significands of the measured norms.
    _, exponent = math.frexp(max(values))
    return [math.ldexp(v, -exponent) for v in values]


def _profile_masses(x: Sequence[float]) -> tuple[float, float]:
    """Sum the diagonal and all entries of the outer product x xᵀ."""
    return sum(float(v) ** 2 for v in x), float(sum(x)) ** 2


def _one_minus_ratio(x: Sequence[float]) -> float:
    """Return the off-diagonal fraction of the total mass in x xᵀ."""
    diagonal, total = _profile_masses(x)
    return 1.0 - diagonal / total


def phi_null(group_sizes: Sequence[int]) -> float:
    """Return the fraction of matrix entries outside the diagonal blocks."""
    if not group_sizes:
        raise ValueError("phi_null needs a non-empty list of group sizes")
    if any(p <= 0 for p in group_sizes):
        raise ValueError("every group size must be positive")

    return _one_minus_ratio(group_sizes)


def phi_sep(block_norms: Sequence[float] | Mapping[str, float]) -> float:
    """Return 1 − sum(a_v²) / sum(a_v)² for a_v = ||H_vv||_F.

    Supply unsquared norms with a positive sum. Pairwise equality
    ||H_vw||_F² = a_v a_w implies equality of this reference and Phi. For
    an indefinite Hessian, equal totals can also arise from cancellation.
    """
    return _one_minus_ratio(_scaled_profile(block_norms))


def n_eff(block_norms: Sequence[float] | Mapping[str, float]) -> float:
    """Count effective groups as (sum x_v)² / sum x_v² for a non-zero profile.

    Use the norms ||H_vv||_F for phi_sep or the group sizes for phi_null.
    In either case the reference fraction equals 1 − 1 / n_eff(x).
    """
    diagonal, total = _profile_masses(_scaled_profile(block_norms))
    return total / diagonal


def n_eff_squared_norms(block_norms: Sequence[float] | Mapping[str, float]) -> float:
    """Count effective groups by their shares of the squared diagonal norm.

    Supply unsquared norms a_v = ||H_vv||_F. The squared weights give the count
    (sum a_v²)² / sum a_v⁴. The phi_sep reference uses the unsquared weights.
    """
    norms = _scaled_profile(block_norms)
    diagonal, total = _profile_masses([v**2 for v in norms])
    return total / diagonal


def phi_rank1(vector: Tensor, group_sizes: Sequence[int]) -> float:
    """Compute Phi for a rank-one matrix with the given eigenvector.

    Normalise the flat vector in FP64, then calculate 1 − sum_v ||u_v||⁴
    in group order. The non-zero eigenvalue cancels from the ratio.
    """
    if vector.ndim != 1:
        raise ValueError(f"expected a flat vector, got shape {tuple(vector.shape)}")

    if int(vector.numel()) != sum(group_sizes):
        raise ValueError(
            f"vector of {int(vector.numel())} entries does not match "
            f"{sum(group_sizes)} grouped parameters"
        )

    u = vector.double()
    u = u / u.norm()
    out = 0.0
    start = 0

    for p in group_sizes:
        out += float(u[start : start + p].pow(2).sum()) ** 2
        start += p
    return 1.0 - out
