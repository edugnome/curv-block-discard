"""Conditioning of a symmetric block or full Hessian.

Dense spectra give the algebraic extremes directly. For a matrix-free
operator, Lanczos estimates both ends from a short recurrence.
This avoids the slow convergence of shifted power iteration when a large
negative eigenvalue forces a shift much larger than the positive extreme.

In exact arithmetic the largest Ritz value approaches the maximum from
below and the smallest approaches the minimum from above. In finite precision
local reorthogonalisation can leave repeated Ritz values. Residuals quantify
accuracy of individual Ritz pairs. Spectral coverage is a separate question.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._estimators import HVPClosure, hutchinson_frob_sq

if TYPE_CHECKING:
    import torch
    from torch import Tensor

__all__ = ["DEFAULT_LANCZOS_ITER", "DEFAULT_RITZ_REFINE", "ExtremeRitz", "HVPClosure"]
__all__ += ["conditioning_from_extremes", "conditioning_from_spectrum"]
__all__ += ["extreme_eigenvalues", "extreme_ritz", "hutchinson_frob_sq", "lambda_key"]
__all__ += ["lambda_max_eigenpair", "lambda_max_power", "lambda_min_power"]
__all__ += ["lanczos_tridiagonal", "matrix_free_conditioning", "spectral_norm_power"]

_ZERO_NORM_TOL = 1e-12
_BREAKDOWN_REL_TOL = 1e-10
_RITZ_REL_TOL = 1e-2
DEFAULT_LANCZOS_ITER = 60
DEFAULT_RITZ_REFINE = 10


def lambda_key(lam: float) -> str:
    """Format a damping value as a key for a conditioning record."""
    return f"{lam:g}"


def _unit_direction(v: Tensor, dim: int) -> Tensor:
    """Normalise a non-zero direction, rescaling if the norm underflows or overflows."""
    if dim < 1 or v.numel() != dim:
        raise ValueError("a direction must have exactly dim entries and dim must be positive")

    flat = v.reshape(-1)
    norm = flat.norm()
    if not _ZERO_NORM_TOL < norm.item() < math.inf:
        scale = flat.abs().max().item()

        if not 0.0 < scale < math.inf:
            raise ValueError("a direction must be finite and non-zero")
        flat = flat / scale
        norm = flat.norm()
    return flat / norm


def _unit_start(
    dim: int, device: torch.device, generator: torch.Generator | None
) -> Tensor:
    """Normalise a Gaussian start vector on the operator device."""
    import torch

    v = torch.randn(dim, device=device, generator=generator)
    return _unit_direction(v, dim)


def spectral_norm_power(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    generator: torch.Generator | None = None,
) -> float:
    """Estimate the spectral norm from the last product norm, or zero on breakdown."""

    import torch

    v = _unit_start(dim, device, generator)
    nrm = torch.zeros((), device=device)
    for _ in range(n_iter):
        av = hvp(v).reshape(-1)
        nrm = av.norm()

        if nrm < _ZERO_NORM_TOL:
            return 0.0
        v = av / nrm
    return nrm.item()


def _rayleigh_power(
    op: HVPClosure, dim: int, n_iter: int, device: torch.device,
    generator: torch.Generator | None, unit_start: Tensor | None = None,
) -> tuple[float, Tensor]:
    """Return the last Rayleigh quotient and the unit vector it produces.

    The returned vector is one power step ahead of the quotient. For a positive
    semidefinite operator the quotients are non-decreasing in exact arithmetic.
    A supplied unit direction replaces the random draw.
    """

    v = _unit_start(dim, device, generator) if unit_start is None else unit_start
    rq = 0.0
    for _ in range(n_iter):
        bv = op(v).reshape(-1)
        rq = v.dot(bv).item()

        nrm = bv.norm()
        if nrm < _ZERO_NORM_TOL:
            return 0.0, v
        v = bv / nrm
    return rq, v


def lambda_max_power(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    shift: float, generator: torch.Generator | None = None,
) -> float:
    """Estimate the largest algebraic eigenvalue by shifting A before iteration.

    A shift of at least ||A||₂ makes the shifted matrix positive semidefinite.
    A smaller shift may leave a negative eigenvalue dominant in magnitude.
    """

    return lambda_max_eigenpair(
        hvp, dim, n_iter, device, shift=shift, generator=generator
    )[0]


def lambda_max_eigenpair(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    shift: float, generator: torch.Generator | None = None,
) -> tuple[float, Tensor]:
    """Return the shifted power estimate and the final unit direction.

    The eigenvalue estimate uses the Rayleigh quotient of the preceding
    iterate, with the shift subtracted.
    """

    def shifted(z: Tensor) -> Tensor:
        """Apply A + shift I by adding the scaled input to A z."""
        return hvp(z).reshape(-1) + shift * z

    rq, v = _rayleigh_power(shifted, dim, n_iter, device, generator)
    return rq - shift, v


def lambda_min_power(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    shift: float, generator: torch.Generator | None = None,
) -> float:
    """Estimate the minimum as shift − λ_max(shift I − A)."""

    def reflected(z: Tensor) -> Tensor:
        """Reverse the order of the algebraic eigenvalues."""
        return shift * z - hvp(z).reshape(-1)

    return shift - _rayleigh_power(reflected, dim, n_iter, device, generator)[0]


@dataclass(frozen=True)
class ExtremeRitz:
    """Extreme Ritz values and estimates including the candidate directions.

    The residuals and convergence flag refer to the unadjusted Ritz pairs.
    ``quotients`` follows the order of the supplied candidates. The optional
    unit vector has its own measured quotient, which can differ from the
    reported maximum. ``n_hvp`` counts actual operator applications, including
    reconstruction and refinement up to any early breakdown.
    """

    lambda_max: float
    lambda_min: float
    sigma: float

    ritz_max: float
    ritz_min: float
    residual_max: float
    residual_min: float
    converged: bool

    n_iter_used: int
    n_hvp: int
    quotients: tuple[float, ...] = ()
    eigenvector: Tensor | None = None
    eigenvector_quotient: float | None = None


def _lanczos_recurrence(
    hvp: HVPClosure, q1: Tensor, n_iter: int, *,
    weights: Sequence[float] | None = None,
) -> tuple[list[float], list[float], Tensor | None]:
    """Build the diagonal and subdiagonal of a symmetric Lanczos projection.

    Keep only the current and previous basis vectors for reorthogonalisation.
    The product buffer is consumed in place. Stop when the residual norm is
    negligible relative to the largest coefficient or below the absolute limit.
    The subdiagonal ends before the final beta, which is the residual coefficient.

    With weights from a first pass, sum the weighted basis vectors as they
    are regenerated, ending as soon as the last vector enters the sum.
    """

    import torch

    alpha: list[float] = []
    beta: list[float] = []
    coefficients = list(weights) if weights is not None else []
    combination = torch.zeros_like(q1) if weights is not None else None

    scale = 0.0
    q_prev: Tensor | None = None
    q = q1
    beta_prev = 0.0

    for j in range(n_iter):
        if combination is not None:
            if j >= len(coefficients):
                break
            combination.add_(q, alpha=coefficients[j])

            if j + 1 >= len(coefficients):
                break

        w = hvp(q).reshape(-1)
        # An identity action can return the basis vector itself, needed for replay.
        if w.requires_grad or w.data_ptr() == q.data_ptr():
            w = w.detach().clone()

        if q_prev is not None:
            w.sub_(q_prev, alpha=beta_prev)
        a = q.dot(w).item()
        w.sub_(q, alpha=a)

        # Only the last two basis vectors are available for reorthogonalisation.
        w.sub_(q, alpha=q.dot(w).item())
        if q_prev is not None:
            w.sub_(q_prev, alpha=q_prev.dot(w).item())
        b = w.norm().item()

        alpha.append(a)
        beta.append(b)
        scale = max(scale, abs(a), b)
        if b <= max(_ZERO_NORM_TOL, _BREAKDOWN_REL_TOL * scale):
            break

        q_prev, q, beta_prev = q, w / b, b

    return alpha, beta, combination


def _lanczos_projection(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device,
    generator: torch.Generator | None, start: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Retain the exact first basis vector alongside the projected coefficients.

    Even one more normalisation in either pass can change the Krylov basis
    substantially in finite precision.
    """

    import torch

    if start is None:
        q1 = _unit_start(dim, device, generator)
    else:
        q1 = _unit_direction(start, dim)

    alpha, beta, _ = _lanczos_recurrence(hvp, q1, max(1, min(n_iter, dim)))

    return (
        q1,
        torch.tensor(alpha, dtype=torch.float64),
        torch.tensor(beta, dtype=torch.float64),
    )


def lanczos_tridiagonal(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    generator: torch.Generator | None = None,
    start: Tensor | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Return FP64 coefficients and the number of completed Lanczos steps.

    Normalise a finite non-zero start or draw one, and take at most ``dim`` steps.
    The last beta is the residual coefficient; the others form the subdiagonal.
    The recurrence uses the basis vectors' dtype; the returned coefficients use FP64.
    """

    _, alpha, beta = _lanczos_projection(hvp, dim, n_iter, device, generator, start)
    return alpha, beta, alpha.numel()


def _tridiagonal_eigh(alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor]:
    """Diagonalise the projected matrix in FP64, in ascending eigenvalue order."""
    import torch

    m = alpha.numel()
    t = torch.diag(alpha)

    if m > 1:
        idx = torch.arange(m - 1)
        sub = beta[: m - 1]
        t[idx, idx + 1] = sub
        t[idx + 1, idx] = sub

    values, vectors = torch.linalg.eigh(t)
    return values, vectors


def _rayleigh(hvp: HVPClosure, v: Tensor) -> float:
    """Measure vᵀAv / vᵀv, retaining the actual norm after normalisation."""
    return v.dot(hvp(v).reshape(-1)).item() / v.dot(v).item()


def _candidate_bounds(
    hvp: HVPClosure, dim: int, candidates: Sequence[Tensor] | None,
    maximum: float, minimum: float,
) -> tuple[float, float, Tensor | None, tuple[float, ...]]:
    """Extend both Ritz bounds, retaining only a candidate that improves the maximum."""

    best = None
    quotients = []
    for v in candidates or ():
        unit = _unit_direction(v, dim)
        quotient = _rayleigh(hvp, unit)

        quotients.append(quotient)
        if quotient > maximum:
            maximum, best = quotient, unit
        minimum = min(minimum, quotient)
    return maximum, minimum, best, tuple(quotients)


def extreme_ritz(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    generator: torch.Generator | None = None,
    candidates: Sequence[Tensor] | None = None,

    with_eigenvector: bool = False, n_refine: int = DEFAULT_RITZ_REFINE,
    rel_tol: float = _RITZ_REL_TOL, start: Tensor | None = None,
) -> ExtremeRitz:
    """Estimate both ends of a symmetric spectrum in one Lanczos run.

    The residual estimates β_m |y_m| use the last component of each projected
    eigenvector. Candidate Rayleigh quotients extend the reported interval if
    they fall outside it. A supplied ``start`` avoids a random draw. A Rayleigh
    quotient requires a finite non-zero vector; invalid starts or candidates
    raise ``ValueError``.

    To return a direction, replay the recurrence for the largest Ritz value
    or use the best candidate if its quotient was larger. Refine the direction
    by shifted power iteration and include its measured quotient in the maximum.
    The shift uses the Lanczos estimate of the spectral norm and is heuristic.
    """

    n_hvp = 0

    def apply(v: Tensor) -> Tensor:
        """Count products actually evaluated, even if an iteration stops early."""
        nonlocal n_hvp
        n_hvp += 1
        return hvp(v)

    q1, alpha, beta = _lanczos_projection(apply, dim, n_iter, device, generator, start)
    used = alpha.numel()
    values, vectors = _tridiagonal_eigh(alpha, beta)

    ritz_max, ritz_min = values[-1].item(), values[0].item()
    beta_m = beta[-1].item()

    residual_max = beta_m * abs(vectors[-1, -1].item())
    residual_min = beta_m * abs(vectors[-1, 0].item())
    converged = residual_max <= rel_tol * max(
        abs(ritz_max), 1.0
    ) and residual_min <= rel_tol * max(abs(ritz_min), 1.0)

    lam_max, lam_min, best, quotients = _candidate_bounds(
        apply, dim, candidates, ritz_max, ritz_min
    )
    eigenvector: Tensor | None = None
    eig_quotient: float | None = None

    if with_eigenvector:
        eigenvector = best
        if eigenvector is None:
            eigenvector = _unit_direction(_reconstruct(apply, q1, vectors[:, -1]), dim)

        if n_refine > 0:
            shift = max(abs(lam_max), abs(lam_min))
            polished, eigenvector = _refine(apply, eigenvector, shift, n_refine)
            lam_max = max(lam_max, polished - shift)

        eig_quotient = _rayleigh(apply, eigenvector)
        lam_max = max(lam_max, eig_quotient)

    extremes = lam_max, lam_min, max(abs(lam_max), abs(lam_min))
    projection = ritz_max, ritz_min, residual_max, residual_min
    direction = quotients, eigenvector, eig_quotient
    return ExtremeRitz(*extremes, *projection, bool(converged), used, n_hvp, *direction)


def _reconstruct(hvp: HVPClosure, start: Tensor, weights: Tensor) -> Tensor:
    """Replay the Lanczos recurrence and accumulate the top Ritz direction as it proceeds."""
    _, _, combination = _lanczos_recurrence(
        hvp, start, weights.numel(), weights=weights.tolist()
    )

    assert combination is not None
    return combination if combination.norm().item() > _ZERO_NORM_TOL else start


def _refine(
    hvp: HVPClosure, seed: Tensor, shift: float, n_refine: int
) -> tuple[float, Tensor]:
    """Apply power steps from the reconstructed vector or the best candidate."""

    def shifted(z: Tensor) -> Tensor:
        """Shift by the largest estimated absolute eigenvalue."""
        return hvp(z).reshape(-1) + shift * z

    return _rayleigh_power(
        shifted, seed.numel(), n_refine, seed.device, None, unit_start=seed
    )


def extreme_eigenvalues(
    hvp: HVPClosure, dim: int, n_iter: int, device: torch.device, *,
    generator: torch.Generator | None = None,
) -> tuple[float, float, float]:
    """Return the estimated spectral norm, largest and smallest eigenvalues."""

    ritz = extreme_ritz(hvp, dim, n_iter, device, generator=generator)
    return ritz.sigma, ritz.lambda_max, ritz.lambda_min


def conditioning_from_extremes(
    lambda_max: float, lambda_min: float, sigma: float,
    frob_sq: float, lambdas: Sequence[float],
) -> dict[str, Any]:
    """Compute stable rank and the condition number for each damping value.

    Report infinity if the shifted minimum is non-positive, and NaN for the
    stable rank when the spectral norm is negligible.
    """

    kappa: dict[str, float] = {}
    for lam in lambdas:
        denom = lambda_min + lam
        kappa[lambda_key(lam)] = (lambda_max + lam) / denom if denom > 0 else math.inf
    stable_rank = frob_sq / sigma**2 if sigma > _ZERO_NORM_TOL else math.nan

    record: dict[str, Any] = {
        "lambda_max": float(lambda_max),
        "lambda_min": float(lambda_min),
        "sigma": float(sigma),
    }

    record.update(frob_sq=float(frob_sq), kappa=kappa, stable_rank=float(stable_rank))
    return record


def conditioning_from_spectrum(
    eigenvalues: Tensor, lambdas: Sequence[float], *, neg_tol: float = 1e-8
) -> dict[str, Any]:
    """Summarise the full spectrum in FP64.

    Count an eigenvalue as negative only below −neg_tol times the largest
    absolute eigenvalue. The negative fraction of a zero spectrum is zero.
    """

    import torch

    e = eigenvalues.detach().reshape(-1).to(torch.float64)
    if e.numel() == 0:
        raise ValueError("empty spectrum")

    sigma = e.abs().max().item()
    record = conditioning_from_extremes(
        e.max().item(), e.min().item(), sigma, (e**2).sum().item(), lambdas
    )

    record["neg_frac"] = (
        (e < -neg_tol * sigma).double().mean().item() if sigma > 0 else 0.0
    )
    return record


def matrix_free_conditioning(
    hvp: HVPClosure, dim: int, lambdas: Sequence[float], *,
    n_iter: int = DEFAULT_LANCZOS_ITER, n_probes: int, device: torch.device,
    generator: torch.Generator | None = None, candidates: Sequence[Tensor] | None = None,
) -> dict[str, Any]:
    """Combine Lanczos extremes with a Hutchinson estimate of ||A||_F².

    The residuals and step count describe the Lanczos run. The fraction of
    negative eigenvalues is reported as unavailable; it requires the full spectrum.
    """

    ritz = extreme_ritz(
        hvp, dim, n_iter, device, generator=generator, candidates=candidates
    )

    frob_sq = hutchinson_frob_sq(hvp, dim, n_probes, device, generator=generator)
    record = conditioning_from_extremes(
        ritz.lambda_max, ritz.lambda_min, ritz.sigma, frob_sq, lambdas
    )

    record["n_iter_used"] = ritz.n_iter_used
    record["residual_max"] = ritz.residual_max
    record["residual_min"] = ritz.residual_min
    record["converged"] = ritz.converged
    return record
