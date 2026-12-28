"""Matrix-free norm estimates for rectangular Hessian blocks."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch import Tensor

HVPClosure = Callable[["Tensor"], "Tensor"]
_ZERO_NORM_TOL = 1e-12


def rademacher_signs(
    shape: tuple[int, ...], device: torch.device,
    generator: torch.Generator | None, dtype: torch.dtype | None = None,
) -> Tensor:
    """Draw independent unit signs, returning FP32 unless a dtype is specified.

    Mapping int8 bits to signs in place needs only one extra byte per entry
    while converting the probe to the gradient dtype.
    """
    import torch

    bits = torch.randint(
        0, 2, shape, dtype=torch.int8, device=device, generator=generator
    )
    return bits.mul_(2).sub_(1).to(torch.float32 if dtype is None else dtype)


def _rademacher(
    dim: int, device: torch.device, generator: torch.Generator | None
) -> Tensor:
    """Draw one flat sign vector in the domain of the operator."""
    return rademacher_signs((dim,), device, generator)


def rademacher_batch(
    n: int, dim: int, device: torch.device, generator: torch.Generator | None = None
) -> Tensor:
    """Draw all n rows together; changing the call shape can change the CUDA stream."""
    return rademacher_signs((n, dim), device, generator)


def hutchinson_frob_sq(
    hvp: HVPClosure, dim: int, n_probes: int, device: torch.device,
    *, generator: torch.Generator | None = None,
) -> float:
    """Estimate ||H||_F² as the mean of ||H z||² for independent sign vectors z."""
    import torch

    frob_sq = torch.zeros((), device=device)
    for _ in range(n_probes):
        z = _rademacher(dim, device, generator)
        hz = hvp(z)
        frob_sq = frob_sq + (hz**2).sum()

    return (frob_sq / n_probes).item()


def power_iteration_spectral_sq(
    hvp: HVPClosure, hvp_adj: HVPClosure, dim: int, n_iter: int,
    device: torch.device, *, generator: torch.Generator | None = None,
) -> float:
    """Estimate the squared largest singular value by power iteration on HᵀH.

    The start vector has ``dim`` entries in the domain of H. The adjoint
    maps products back to this domain. A vanishing iterate gives zero.
    """
    import torch

    v = torch.randn(dim, device=device, generator=generator)
    v = v / v.norm()

    for _ in range(n_iter):
        w = hvp(v)
        v_new = hvp_adj(w)
        nrm = v_new.reshape(-1).norm()

        if nrm < _ZERO_NORM_TOL:
            return 0.0
        v = (v_new / nrm).reshape(-1)

    hv = hvp(v)
    return (hv**2).sum().item()
