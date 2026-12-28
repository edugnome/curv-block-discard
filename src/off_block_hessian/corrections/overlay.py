"""Correct a K-FAC or EKFAC step in a joint subspace of selected block pairs.

The residual g + H d₀ + λ d₀ includes both the off-block Hessian action and
within-block differences between the damped Hessian and the preconditioner.
Pairs can share a block, so their directions enter a single reduced solve.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Generator, Tensor

from off_block_hessian.hessian.types import LayerID

from .damping import Damping
from .types import HessianOracle as HVP
from .types import Pair

PairRule = Literal["coupling", "mass"]
BlockColumns = tuple[tuple[slice, Tensor], ...]

_RANK_REVEAL_TOL = 1e-8
_GRAM_NULL_REL_TOL = 1e-5


def _embed(values: Tensor, sl: slice, dim: int) -> Tensor:
    """Extend a block vector by zeros in the other parameter groups."""
    col = torch.zeros(dim, device=values.device, dtype=values.dtype)
    col[sl] = values
    return col


def _apply_cols(op: Callable[[Tensor], Tensor], cols: Tensor) -> Tensor:
    """Apply a vector operator to the columns in their original order."""
    return torch.stack([op(cols[:, j]) for j in range(cols.shape[1])], dim=1)


def _project(columns: BlockColumns, x: Tensor) -> Tensor:
    """Compute Cᵀ x from the non-zero row ranges of the raw columns."""
    return torch.cat([a.t() @ x[sl] for sl, a in columns])


def _lift(columns: BlockColumns, c: Tensor, dim: int) -> Tensor:
    """Sum C c into the flat parameter vector, including repeated blocks."""
    out = c.new_zeros(dim)
    offset = 0

    for sl, a in columns:
        m = a.shape[1]
        out[sl] += a @ c[offset : offset + m]
        offset += m
    return out


def _native_gram(columns: BlockColumns, norms: Tensor) -> Tensor:
    """Compute Cᵀ C for repeated or disjoint parameter blocks in the step dtype.

    For basis construction, form each block product in the step dtype before
    converting it to double precision. The separate diagnostic forms the
    products from the stored factors in FP64.
    """

    k = norms.numel()
    gram = torch.zeros(k, k, dtype=torch.float64, device=norms.device)
    offsets = [0]
    for _, a in columns:
        offsets.append(offsets[-1] + a.shape[1])

    for i, (sl_i, a_i) in enumerate(columns):
        rows = slice(offsets[i], offsets[i + 1])
        for j, (sl_j, a_j) in enumerate(columns):
            if j < i or sl_j != sl_i:
                continue

            cols = slice(offsets[j], offsets[j + 1])
            block = (a_i.t() @ a_j).double()
            gram[rows, cols] = block
            gram[cols, rows] = block.t()
    return gram


def _orthonormalizing_transform(columns: BlockColumns) -> Tensor | None:
    """Find T for U = C T, or return None for an unresolved basis.

    Normalise the columns before rank selection. The same slice of the base
    step may occur in several pairs, producing null directions in the Gram.
    Store the small transform T and represent U implicitly.
    """
    norms = torch.cat([a.norm(dim=0) for _, a in columns]).double()
    scale = torch.where(norms > _RANK_REVEAL_TOL, 1.0 / norms, torch.zeros_like(norms))
    if not scale.any():
        return None

    gram = scale[:, None] * _native_gram(columns, norms) * scale[None, :]
    lam, vecs = torch.linalg.eigh(gram)
    keep = lam > _GRAM_NULL_REL_TOL * lam[-1]
    if not keep.any():
        return None

    transform = scale[:, None] * vecs[:, keep] / lam[keep].sqrt()
    return transform.to(columns[0][1].dtype)


def _reduced_hessian(
    columns: BlockColumns, transform: Tensor, dim: int, hvp: HVP
) -> Tensor:
    """Form the symmetric part of Uᵀ H U from successive sparse-basis products."""

    k = transform.shape[1]
    eye = torch.eye(k, dtype=transform.dtype, device=transform.device)
    products = []

    for j in range(k):
        coefficients = transform @ eye[:, j]
        projected = _project(columns, hvp(_lift(columns, coefficients, dim)))
        products.append(transform.t() @ projected)

    reduced = torch.stack(products, dim=1)
    return 0.5 * (reduced + reduced.t())


@dataclass(frozen=True)
class OverlaySubspace:
    """Basis U = C T and eigenpairs of the reduced Hessian at the last refresh.

    Each entry in ``columns`` holds a parameter slice and the non-zero rows
    of one group of columns in C. The transform maps retained coefficients
    to raw coefficients. Orthogonality in the induced metric is approximate
    after conversion back to the step dtype.
    """

    pairs: tuple[Pair, ...]
    columns: BlockColumns
    transform: Tensor
    dim: int

    eigenvalues: Tensor
    eigenvectors: Tensor

    def project(self, x: Tensor) -> Tensor:
        """Return the direct inner products Uᵀ x with the stored basis columns."""
        return self.transform.t() @ _project(self.columns, x)

    def lift(self, c: Tensor) -> Tensor:
        """Map retained coefficients to U c in parameter space."""
        return _lift(self.columns, self.transform @ c, self.dim)

    @property
    def basis(self) -> Tensor:
        """Materialise U for small systems; the step uses the sparse factors."""
        k = self.transform.shape[1]
        eye = torch.eye(k, dtype=self.transform.dtype, device=self.transform.device)
        return torch.stack([self.lift(eye[:, j]) for j in range(k)], dim=1)

    @property
    def reduced(self) -> Tensor:
        """Reconstruct the signed reduced Hessian, before damping."""
        v = self.eigenvectors
        return (v * self.eigenvalues) @ v.t()


@dataclass(frozen=True)
class CoupleFacOverlay:
    """Build a joint basis and apply a saddle-free reduced Newton correction.

    ``rank`` limits the singular directions per side of each pair. The shared
    damping value shifts the absolute reduced eigenvalues. In K-FAC it enters
    the Kronecker factors instead.
    """

    rank: int = 2
    n_power_iter: int = 8
    damping: float | Damping = 1e-2
    max_pairs: int | None = None

    def select(self, coupling: dict[Pair, float], tau: float) -> list[Pair]:
        """Select pairs strictly above tau, strongest first, preserving ties."""
        flagged = (pair for pair, c in coupling.items() if c > tau)
        ordered = sorted(flagged, key=coupling.__getitem__, reverse=True)
        return ordered[: self.max_pairs]

    def select_mass(self, offdiag_sq: dict[Pair, float]) -> list[Pair]:
        """Rank all pairs by merge gain, twice the squared block norm, up to the pair limit."""
        if any(not math.isfinite(x) or x < 0 for x in offdiag_sq.values()):
            raise ValueError("invalid squared block norm")

        ordered = sorted(offdiag_sq, key=offdiag_sq.__getitem__, reverse=True)
        return ordered[: self.max_pairs]

    def build(
        self, d0: Tensor, hvp: HVP, block_ranges: dict[LayerID, slice],
        selected: list[Pair], *, generator: Generator | None = None,
    ) -> OverlaySubspace | None:
        """Combine base-step slices and singular directions for all selected pairs.

        Each pair of effective rank r costs (2 n_iter + 1) r Hessian products.
        The reduced Hessian needs one more per retained column. Return None
        for an empty selection or a zero-rank basis.
        """

        if not selected:
            return None
        dim = d0.numel()
        columns: list[tuple[slice, Tensor]] = []

        for v, w in selected:
            sv, sw = block_ranges[v], block_ranges[w]
            left, right = self._cross_singular(d0, hvp, sv, sw, generator)
            columns.append((sv, torch.cat([d0[sv, None], left], dim=1)))
            columns.append((sw, torch.cat([d0[sw, None], right], dim=1)))

        raw = tuple(columns)
        transform = _orthonormalizing_transform(raw)
        if transform is None:
            return None

        reduced = _reduced_hessian(raw, transform, dim, hvp)
        values, vectors = torch.linalg.eigh(reduced)
        return OverlaySubspace(tuple(selected), raw, transform, dim, values, vectors)

    def correct(
        self, grad: Tensor, d0: Tensor, hd0: Tensor, subspace: OverlaySubspace | None
    ) -> Tensor:
        """Correct d₀ using the current H d₀ and cached factors, or return d₀ itself."""
        if subspace is None:
            return d0

        residual = grad + hd0 + float(self.damping) * d0
        return d0 + self._reduced_newton(subspace, residual)

    def _cross_singular(
        self, ref: Tensor, hvp: HVP, sv: slice, sw: slice, generator: Generator | None
    ) -> tuple[Tensor, Tensor]:
        """Approximate the leading left and right singular spaces of H[v, w]."""

        dim = ref.numel()
        d_v, d_w = ref[sv].numel(), ref[sw].numel()
        r = min(self.rank, d_v, d_w)
        if r <= 0:
            return ref.new_zeros(d_v, 0), ref.new_zeros(d_w, 0)

        def matvec(z_w: Tensor) -> Tensor:
            """Apply H[v, w] by restricting a full Hessian product to v."""
            return hvp(_embed(z_w, sw, dim))[sv]

        def rmatvec(z_v: Tensor) -> Tensor:
            """Apply the transpose block using Hessian symmetry."""
            return hvp(_embed(z_v, sv, dim))[sw]

        right = torch.randn(
            d_w, r, device=ref.device, dtype=ref.dtype, generator=generator
        )
        right, _ = torch.linalg.qr(right)

        for _ in range(self.n_power_iter):
            left, _ = torch.linalg.qr(_apply_cols(matvec, right))
            right, _ = torch.linalg.qr(_apply_cols(rmatvec, left))
        left, _ = torch.linalg.qr(_apply_cols(matvec, right))
        return left, right

    def _reduced_newton(self, subspace: OverlaySubspace, residual: Tensor) -> Tensor:
        """Lift −V diag(1 / (|λᵢ| + damping)) Vᵀ Uᵀ r into parameter space.

        Absolute curvature keeps each coefficient opposed to its residual
        component even for negative eigenvalues (Dauphin et al., 2014).
        """
        return self.solve_projected(subspace, subspace.project(residual))

    def solve_projected(self, subspace: OverlaySubspace, projection: Tensor) -> Tensor:
        """Apply the same inverse when only the residual projection survives."""
        lam, vecs = subspace.eigenvalues, subspace.eigenvectors
        if projection.shape != lam.shape:
            raise ValueError("Residual projection has the wrong dimension")

        inv_curvature = 1.0 / (lam.abs() + float(self.damping))
        c = -(vecs @ (inv_curvature * (vecs.t() @ projection)))
        return subspace.lift(c)
