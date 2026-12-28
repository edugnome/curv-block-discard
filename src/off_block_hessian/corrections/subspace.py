"""Geometry of a block-sparse basis U = C T and its two-norm control.

The correction uses the stored basis. Only the diagnostic and the Euclidean
control use orthonormal coordinates. Both work in double precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .overlay import BlockColumns, OverlaySubspace

_CHUNK = 65536
ERRORS = ("norm_control_relerr", "norm_displacement_relerr", "outside_U_relerr")


def require(ok: bool, message: str) -> None:
    """Reject an invalid factor or an unresolved geometric constraint."""
    if not ok:
        raise ValueError(message)


def sym(x: Tensor) -> Tensor:
    """Remove round-off asymmetry before a symmetric eigensolve."""
    return (x + x.T) * 0.5


def _column_ranges(columns: BlockColumns) -> list[slice]:
    """Locate each block in the concatenation of the raw columns."""
    ranges = []
    offset = 0

    for rows, block in columns:
        require(0 <= rows.start < rows.stop, f"invalid block extent: {rows}")
        height = rows.stop - rows.start
        valid = block.ndim == 2 and block.shape[0] == height and block.shape[1] > 0
        require(valid, f"invalid block shape {tuple(block.shape)} for {rows}")

        stop = offset + block.shape[1]
        ranges.append(slice(offset, stop))
        offset = stop

    require(bool(ranges), "empty column set")
    return ranges


def gram_matrix(
    columns: BlockColumns, transform: Tensor, chunk: int = _CHUNK, *, fused: bool = True
) -> Tensor:
    """Form Tᵀ Cᵀ C T from intersecting row ranges of the sparse factors for U.

    The saved-factor diagnostic rounds each chunk product before addition.
    The control accumulates directly with addmm, which can round differently.
    """

    ranges = _column_ranges(columns)
    width = ranges[-1].stop
    require(chunk > 0, "Gram chunk size must be positive")

    shape = transform.shape
    valid = transform.ndim == 2 and shape[0] == width and shape[1] > 0
    require(valid, f"expected a {width}-row transform of positive rank, got {shape}")
    raw = transform.new_zeros((width, width), dtype=torch.float64)

    for i, (si, ci) in enumerate(columns):
        for j in range(i, len(columns)):
            sj, cj = columns[j]
            start, stop = max(si.start, sj.start), min(si.stop, sj.stop)

            if start >= stop:
                continue
            block = raw[ranges[i], ranges[j]]
            product = block if fused else torch.zeros_like(block)

            for a in range(start, stop, chunk):
                b = min(stop, a + chunk)
                left = ci[a - si.start : b - si.start].double()
                right = cj[a - sj.start : b - sj.start].double()

                if fused:
                    product.addmm_(left.T, right)
                else:
                    product += left.T @ right

            if not fused:
                block.copy_(product)
            if i != j or not fused:
                raw[ranges[j], ranges[i]] = product.T

    t = transform.double()
    return sym(t.T @ raw @ t)


@dataclass
class Reduced:
    """Sparse basis and reduced inverse, with chunked double-precision products."""

    columns: BlockColumns
    dim: int
    transform: Tensor
    inverse: Tensor

    def project(self, r: Tensor) -> Tensor:
        """Return Uᵀ r, including contributions from overlapping blocks."""
        vals = []
        for sl, mat in self.columns:
            total = self.transform.new_zeros(mat.shape[1])
            v = r[sl]

            for j in range(0, len(v), _CHUNK):
                part = slice(j, j + _CHUNK)
                total += mat[part].double().T @ v[part].double()
            vals.append(total)

        return self.transform.T @ torch.cat(vals)

    def lift(self, c: Tensor) -> Tensor:
        """Accumulate U c in the original parameter layout."""
        z = self.transform @ c
        out = c.new_zeros(self.dim)
        offset = 0

        for sl, mat in self.columns:
            part = out[sl]
            coef = z[offset : offset + mat.shape[1]]

            for j in range(0, len(part), _CHUNK):
                rows = slice(j, j + _CHUNK)
                part[rows] += mat[rows].double() @ coef
            offset += mat.shape[1]

        return out


@dataclass(frozen=True)
class _Metric:
    """Gram matrix of the retained columns and its ordered eigenpairs."""

    gram: Tensor
    values: Tensor
    vectors: Tensor

    @property
    def eye(self) -> Tensor:
        """Identity in the retained coordinates, on the same device as the basis."""
        return torch.eye(
            len(self.values), device=self.gram.device, dtype=self.gram.dtype
        )

    @property
    def max_error(self) -> float:
        """Return the largest absolute entry of G − I."""
        return float((self.gram - self.eye).abs().max())


def _metric(space: OverlaySubspace, *, fused: bool) -> _Metric:
    """Check the factor dimensions and diagonalise the represented Gram matrix."""
    require(space.dim > 0, "invalid column dimension")
    require(all(sl.stop <= space.dim for sl, _ in space.columns), "invalid block end")

    gram = gram_matrix(space.columns, space.transform, fused=fused)
    rank = len(gram)
    values, vectors = space.eigenvalues, space.eigenvectors
    valid = values.shape == (rank,) and vectors.shape == gram.shape
    require(valid, f"invalid eigenfactor shape for rank {rank}")

    values, vectors = torch.linalg.eigh(gram)
    return _Metric(gram, values, vectors)


@dataclass(frozen=True)
class _Maps:
    """Signed quadratic and unit-damped inverse maps in the two coordinate systems."""

    signed: Tensor
    saved: Tensor
    white: Tensor
    root: Tensor
    invroot: Tensor

    def relative_difference(self) -> float | None:
        """Compare both maps in orthonormal coordinates, relative to the saved map."""
        represented = self.root @ self.saved @ self.root
        denominator = torch.linalg.matrix_norm(represented, ord=2).item()
        if not math.isfinite(denominator) or denominator == 0:
            return None

        difference = torch.linalg.matrix_norm(represented - self.white, ord=2)
        return float(difference / denominator)


def _maps(space: OverlaySubspace, metric: _Metric) -> _Maps:
    """Whiten the signed form before applying the absolute-value damping rule."""
    e, u = metric.values, metric.vectors
    invroot = (u * e.rsqrt()) @ u.T
    root = (u * e.sqrt()) @ u.T

    # Preserve the map used for the step even when the stored eigenvectors are
    # only approximately orthogonal; re-diagonalisation would change that map.
    v, lam = space.eigenvectors.double(), space.eigenvalues.double()
    signed = (v * lam) @ v.T
    saved = (v * (lam.abs() + 1.0).reciprocal()) @ v.T

    reduced = sym(invroot @ signed @ invroot)
    values, vectors = torch.linalg.eigh(reduced)
    white = (vectors * (values.abs() + 1.0).reciprocal()) @ vectors.T
    return _Maps(signed, saved, white, root, invroot)


def represented_geometry(space: OverlaySubspace) -> dict[str, Any]:
    """Diagnose the full stored basis and flag a non-positive Gram eigenvalue.

    In orthonormal coordinates, divide the spectral norm of the map difference
    by the spectral norm of the stored map. This is an operator diagnostic.
    """
    metric = _metric(space, fused=False)
    eig = metric.values
    out: dict[str, Any] = {"status": "available"}
    out["raw_columns"], out["retained_columns"] = space.transform.shape

    out["gram_eigen_min"] = eig[0].item()
    out["gram_eigen_max"] = eig[-1].item()
    out["gram_max_entry_error"] = metric.max_error
    out["gram_spectral_error"] = (eig - 1).abs().max().item()

    out["gram_condition"] = None
    out["map_relative_difference"] = None
    if eig[0] <= 0:
        out["status"] = "nonpositive_gram"
        return out

    out["gram_condition"] = (eig[-1] / eig[0]).item()
    difference = _maps(space, metric).relative_difference()
    out["map_relative_difference"] = difference
    if difference is None:
        out["status"] = "undefined_map_denominator"

    return out


def _cholesky_error(metric: _Metric, maps: _Maps) -> float:
    """Check symmetric whitening against an independent triangular change of basis."""
    lower = torch.linalg.cholesky(metric.gram)
    w = torch.linalg.solve_triangular(lower.T, metric.eye, upper=True)
    values, vectors = torch.linalg.eigh(sym(w.T @ maps.signed @ w))

    # The bases differ by a rotation. Compare kernels in the original coordinates.
    z = w @ vectors
    other = (z * (values.abs() + 1.0).reciprocal()) @ z.T
    kernel = maps.invroot @ maps.white @ maps.invroot
    norm = torch.linalg.matrix_norm
    return float(norm(other - kernel, ord=2) / norm(kernel, ord=2))


def rebuild(space: OverlaySubspace) -> tuple[Reduced, Reduced, dict[str, float]]:
    """Recover the stored and whitened operators; require a positive definite Gram."""
    metric = _metric(space, fused=True)
    e = metric.values
    require(bool(torch.isfinite(e).all()) and float(e.min()) > 0, "nonpositive Gram")

    maps = _maps(space, metric)
    t = space.transform.double()
    stored = Reduced(space.columns, space.dim, t, maps.saved)
    white = Reduced(space.columns, space.dim, t @ maps.invroot, maps.white)

    discrepancy = _cholesky_error(metric, maps)
    difference = maps.relative_difference()
    if difference is None:
        raise ValueError("nonfinite map")

    diagnostics = {
        "rank": len(e),
        "min_eig": float(e[0]),
        "max_eig": float(e[-1]),
    }

    error = maps.invroot @ metric.gram @ maps.invroot - metric.eye
    diagnostics["gram_before"] = metric.max_error
    diagnostics["gram_after"] = float(error.abs().max())
    diagnostics["cholesky_relative_error"] = discrepancy
    diagnostics["relative_map_difference"] = difference

    require(all(math.isfinite(x) for x in diagnostics.values()), "nonfinite map")
    return stored, white, diagnostics


class Degenerate(ValueError):
    """A direction is unresolved under the constraints at the given precision."""


def control(
    z: ArrayLike, f: ArrayLike, b: ArrayLike, d_norm: float, threshold: float = 1e-8
) -> tuple[np.ndarray, str]:
    """Find the closest vector to b with the norm and axial projection of f.

    The axis z is the orthogonal projection of the base step d. Matching the
    projection and the correction norm also matches the length of d + f.
    """

    z, f, b = [np.asarray(t, dtype=np.float64) for t in (z, f, b)]
    same_shape = z.shape == f.shape == b.shape and z.ndim == 1
    finite = all(np.isfinite(t).all() for t in (z, f, b)) and np.isfinite(d_norm)
    if not same_shape or not finite:
        raise ValueError("invalid input")

    nz, nf, nb = (float(np.linalg.norm(t)) for t in (z, f, b))
    if min(nf, nb, d_norm) <= 0:
        raise Degenerate("zero input")
    if nz > d_norm * (1 + 1e-8):
        raise ValueError("projection expands d")

    if nz == 0:
        return nf / nb * b, "zero_axis"
    if nz <= threshold * d_norm:
        raise Degenerate("axis unresolved")

    e = z / nz
    p = e * (e @ f)
    w = f - p
    v = b - e * (e @ b)
    nw, nv = np.linalg.norm(w), np.linalg.norm(v)

    if nw == 0:
        return f.copy(), "single_feasible_vector"
    if nw <= threshold * nf or nv <= threshold * nb:
        raise Degenerate("transverse component unresolved")
    return p + (nw / nv) * v, "ok"


def norm(x: Tensor) -> float:
    """Measure Euclidean length with double-precision accumulation."""
    return float(torch.linalg.vector_norm(x, dtype=torch.float64))


def build_control(
    space: OverlaySubspace, d: Tensor, f: Tensor, b: Tensor
) -> tuple[Tensor, dict[str, Any]]:
    """Return the control in the step dtype and verify both lengths after lifting."""

    valid = space is not None and space.dim == d.numel()
    valid = valid and f.shape == b.shape == d.shape
    require(valid, "missing or invalid factors")

    nd, nf, nb = map(norm, (d, f, b))
    finite = all(map(math.isfinite, (nd, nf, nb)))
    require(finite and nd > 0, "nonfinite vector or zero step")
    require(min(nf, nb) >= 1e-3 * nd, "correction below resolution")

    _, q, diagnostics = rebuild(space)
    info: dict[str, Any] = dict(diagnostics)
    require(info["gram_after"] <= 1e-9, "FP64 Gram")
    z, x, y = [q.project(t).cpu().numpy() for t in (d, f, b)]
    coeff, status = control(z, x, y, nd)

    # Reuse the full vector in a singleton feasible set for an exact tie.
    if status == "single_feasible_vector":
        c = f.clone()
    else:
        c = q.lift(torch.from_numpy(coeff).to(d.device)).to(d.dtype)

    w = d + c
    total, nc, nw = norm(d + f), norm(c), norm(w)
    require(total > 0 and nc > 0, "undefined relative error")

    info.update(status=status, projected_d=z.tolist(), projected_f=x.tolist())
    info.update(projected_b=y.tolist(), control_coeff=coeff.tolist())
    info.update(d_norm=nd, f_norm=nf, b_norm=nb, c_norm=nc)
    info.update(full_norm=total, ctrl_norm=nw)

    info["norm_control_relerr"] = abs(nc / nf - 1)
    info["norm_displacement_relerr"] = abs(nw / total - 1)
    info["outside_U_relerr"] = norm(q.lift(q.project(c)) - c) / nc
    info["realised_relerr"] = abs(norm(w - d) / norm((d + f) - d) - 1)

    for key in (*ERRORS, "realised_relerr"):
        require(info[key] <= 1e-5, f"{key}: {info[key]}")
    return c, info
