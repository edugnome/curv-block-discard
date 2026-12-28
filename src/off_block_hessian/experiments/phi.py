"""Measure the fraction of squared Hessian norm outside the diagonal blocks.

Phi = 1 - sum_v ||H_vv||_F² / ||H||_F². The caller chooses the model mode
and the minibatch. All probes use deterministic kernels.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch.nn as nn
from torch import Generator, Tensor

from off_block_hessian.hessian import ParamBlockEstimator, ParamGroupedModel
from off_block_hessian.hessian.phi_baselines import phi_rank1
from off_block_hessian.hessian.spectrum import DEFAULT_LANCZOS_ITER, extreme_ritz
from off_block_hessian.hessian.types import PhiReport

from .protocol import mean_std
from .utils import deterministic_mode


def group_sizes_of(model: ParamGroupedModel) -> list[int]:
    """Count parameters in the group order used by the diagonal norms and Ritz vector."""
    return [sum(p.numel() for p in ps) for ps in model.get_param_groups().values()]


def measure_phi(
    model: ParamGroupedModel,
    x: Tensor,
    y: Tensor,

    loss_fn: nn.Module,
    n_probes: int,
    *,
    with_rank1: bool = False,

    n_lanczos_iter: int = DEFAULT_LANCZOS_ITER,
    generator: Generator | None = None,
    coupling_pairs: Iterable[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Estimate Phi, diagonal norms and pairwise coupling on one minibatch.

    By default the squared norm sums all blocks, counting off-diagonal pairs
    twice. Specifying pairs switches the denominator to independent probes of
    the full Hessian. The optional generator controls Hutchinson probes only.

    The rank-one reference uses the approximate leading eigenvector. The reported
    extreme is the largest measured Rayleigh or Ritz value and can differ from
    the quotient of that direction.
    """

    with deterministic_mode():
        estimator = ParamBlockEstimator(
            model, loss_fn, n_probes=n_probes, generator=generator
        )

        report = estimator.estimate_phi_report(x, y, coupling_pairs=coupling_pairs)
        out = phi_report_to_dict(report)
        sizes = group_sizes_of(model)
        out["group_sizes"] = sizes

        if with_rank1:
            cur = estimator.curvature(x, y)

            dim, device = cur.flat_grad.numel(), cur.flat_grad.device
            ritz = extreme_ritz(
                cur.hvp, dim, n_lanczos_iter, device, with_eigenvector=True
            )

            assert ritz.eigenvector is not None
            out["phi_rank1"] = phi_rank1(ritz.eigenvector, sizes)
            out["lambda_max"] = ritz.lambda_max

    return out


def measure_phi_only(
    model: ParamGroupedModel,
    x: Tensor,
    y: Tensor,

    loss_fn: nn.Module,
    n_probes: int,
    *,
    generator: Generator | None = None,
) -> float:
    """Estimate Phi using only independent full and block-diagonal probes."""

    with deterministic_mode():
        estimator = ParamBlockEstimator(
            model, loss_fn, n_probes=n_probes, generator=generator
        )
        return estimator.estimate_phi(x, y)


def measure_phi_and_diag_frob(
    model: ParamGroupedModel,
    x: Tensor,
    y: Tensor,

    loss_fn: nn.Module,
    n_probes: int,
    *,
    generator: Generator | None = None,
) -> dict[str, Any]:
    """Measure Phi and the diagonal norms using full and block-diagonal probes.

    For a_v = ||H_vv||_F and Phi != 1, the estimated full squared norm is
    sum_v a_v² / (1 - Phi). The diagonal profile also gives the separable
    reference 1 - sum_v a_v² / (sum_v a_v)² when the sum is non-zero.
    """

    with deterministic_mode():
        estimator = ParamBlockEstimator(
            model, loss_fn, n_probes=n_probes, generator=generator
        )
        report = estimator.estimate_phi_report(x, y, coupling_pairs=[])

    return _phi_and_diag_frob_to_dict(report)


def _phi_and_diag_frob_to_dict(report: PhiReport) -> dict[str, Any]:
    """Copy the diagonal profile in parameter order."""
    return {"phi": report.phi, "diag_frob": dict(report.diag_frob)}


def phi_report_to_dict(report: PhiReport) -> dict[str, Any]:
    """Encode each ordered pair as a single JSON key."""
    return {
        **_phi_and_diag_frob_to_dict(report),
        "coupling": {f"{v}->{w}": c for (v, w), c in report.coupling.items()},
    }


def profile_statistics(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise diagonal norms and pairwise couplings for one fixed partition."""
    summary: dict[str, Any] = {}

    for field in ("diag_frob", "coupling"):
        summary[field] = {
            key: mean_std([r[field][key] for r in reports]) for key in reports[0][field]
        }

    return summary
