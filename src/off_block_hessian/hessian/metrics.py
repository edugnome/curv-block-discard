"""Frobenius norms, normalised coupling and stable rank of Hessian blocks."""

from __future__ import annotations

import math

from .types import HessianBlock


def compute_resonance(block: HessianBlock) -> float:
    """Measure the size of the block by its Frobenius norm."""
    return block.frobenius_norm


def compute_coupling(
    block_vw: HessianBlock, block_vv: HessianBlock, block_ww: HessianBlock
) -> float:
    """Scale the cross-block norm by the geometric mean of the diagonal norms."""

    return coupling_from_norms(
        block_vw.frobenius_norm, block_vv.frobenius_norm, block_ww.frobenius_norm
    )


def coupling_from_norms(norm_vw: float, norm_vv: float, norm_ww: float) -> float:
    """Return normalised coupling, or NaN for a near-zero denominator.

    For H = XᵀX, Cauchy–Schwarz applied to X_v X_vᵀ and X_w X_wᵀ gives
    ||H_vw||_F² ≤ ||H_vv||_F ||H_ww||_F. Retain larger observed ratios: they can
    reflect indefiniteness with exact norms or noise with estimated norms.
    """
    denom = (norm_vv * norm_ww) ** 0.5
    if denom < 1e-12:
        return math.nan
    return norm_vw / denom


def compute_dimension(block: HessianBlock) -> float:
    """Return the stable rank ||H_vw||_F² / ||H_vw||_2²."""
    return block.stable_rank
