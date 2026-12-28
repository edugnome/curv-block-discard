"""Describe numerical changes in a captured step and its sparse corrections."""

from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import pairwise

import torch
from torch import Tensor

from off_block_hessian.corrections.overlay import BlockColumns, OverlaySubspace
from off_block_hessian.corrections.subspace import gram_matrix
from off_block_hessian.records.integrity import require

from .directions import GATED

_RESIDUALS = ("full", "rest", "off")
_CHUNK = 1 << 20


def _group(pairs: Iterable[tuple[str, Tensor, Tensor]]) -> dict:
    """Accumulate element counts and Euclidean errors over chunks of each layer in turn."""
    size = equal = 0
    maximum = reference = regenerated = error = 0.0

    for name, left, right in pairs:
        require(isinstance(left, Tensor) and isinstance(right, Tensor), f"Missing tensor: {name}")
        compatible = left.shape == right.shape and left.dtype == right.dtype
        require(compatible and left.numel() > 0, f"Incompatible shape or dtype: {name}")
        require(not left.is_complex(), f"Expected real values: {name}")

        size += left.numel()
        a, b = left.flatten(), right.flatten()
        for x, y in zip(a.split(_CHUNK), b.split(_CHUNK), strict=True):
            equal += int(torch.count_nonzero(x == y))
            x, y = x.double(), y.double()

            delta = y - x
            reference = math.hypot(reference, float(x.norm()))
            regenerated = math.hypot(regenerated, float(y.norm()))
            error = math.hypot(error, float(delta.norm()))
            maximum = max(maximum, float(delta.abs().max()))

        require(all(map(math.isfinite, (reference, regenerated, error))), f"Non-finite {name}")

    require(size > 0, "Empty tensor group")
    report = dict(values=size, exact_values=equal, max_absolute_error=maximum)
    report.update(reference_l2=reference, regenerated_l2=regenerated, l2_error=error)
    return dict(report, relative_l2_error=error / reference if reference else None)


def _tensor(name: str, left: Tensor, right: Tensor) -> dict:
    """Compare a single aligned array with the same metrics as a parameter group."""
    return _group([(name, left, right)])


def scalars(left: dict, right: dict) -> dict:
    """Keep both readings for each named quantity, independent of dictionary order."""
    require(bool(left) and left.keys() == right.keys(), "Different scalar rosters")
    values = (*left.values(), *right.values())
    require(all(type(x) in (float, int) and math.isfinite(x) for x in values), "Invalid reading")

    errors = {k: abs(right[k] - v) for k, v in left.items()}
    result = dict(reference=left, regenerated=right, max_absolute_error=max(errors.values()))
    return dict(result, values=len(left), exact_values=sum(v == 0 for v in errors.values()))


def batch(name: str, left: dict, right: dict) -> dict:
    """Require the same examples and targets before comparing images or losses."""
    for sample in (left, right):
        ids = sample["ids"]
        unique = all(type(i) is int for i in ids) and len(ids) == len(set(ids))
        require(unique and len(ids) == len(sample["file_sha256"]), f"Invalid {name} IDs")

        size = len(ids)
        require(sample["x"].shape[0] == size and sample["y"].shape == (size,), f"Invalid {name} size")

    matches = sum(a == b for a, b in zip(left["ids"], right["ids"], strict=True))
    count = len(left["ids"])
    require(matches == count, f"{name}: only {matches}/{count} ordered example IDs match")
    labels = _tensor(f"{name} labels", left["y"], right["y"])
    require(labels["exact_values"] == count, f"{name}: different targets for the same examples")

    files = zip(left["file_sha256"], right["file_sha256"], strict=True)
    sources = dict(values=count, exact_values=sum(a == b for a, b in files))
    report = dict(ids=dict(values=count, exact_values=matches), source_files=sources)
    return dict(report, y=labels, x=_tensor(f"{name} images", left["x"], right["x"]))


def state(left: dict, right: dict) -> dict:
    """Separate weights from buffers using the saved group-major parameter layout."""
    for field in ("layout", "modes", "trajectory"):
        require(left[field] == right[field], f"Incompatible capture {field}")

    for key in ("damping", "fisher_type", "kfac_refresh_period", "num_classes"):
        require(left["config"].get(key) == right["config"].get(key), f"Different {key}")
    a, b = left["state_dict"], right["state_dict"]
    require(a.keys() == b.keys(), "Missing or additional model tensors")

    weights = []
    offset = 0

    for row in left["layout"]:
        require(row["start"] == offset, "Non-contiguous parameter layout")
        for param in row["parameters"]:
            name = param["name"]

            require(list(a[name].shape) == param["shape"], f"Invalid parameter shape: {name}")
            require(str(a[name].dtype) == param["dtype"], f"Invalid parameter dtype: {name}")
            weights.append(name)
            offset += a[name].numel()
        require(row["stop"] == offset, "Invalid parameter group size")

    require(len(weights) == len(set(weights)), "Repeated parameter")
    buffers = sorted(a.keys() - set(weights))
    result = {"weights": _group((k, a[k], b[k]) for k in weights)}
    result["buffers"] = _group((k, a[k], b[k]) for k in buffers)

    for name in ("g0", "d0"):
        require(left[name].shape == (offset,), f"Wrong dimension for {name}")
        result[name] = _tensor(name, left[name], right[name])
    result["loss0"] = scalars({"CE": left["loss0"]}, {"CE": right["loss0"]})
    return result


def _compact_basis(columns: BlockColumns, transform: Tensor) -> Tensor:
    """Reduce [U, V] to joint orthonormal coordinates by streaming their sparse factors.

    Between successive block boundaries the active raw columns are fixed. QR
    removes their tall dimension before applying the transform. Stacking the
    small results with the previous R preserves the joint column geometry.
    """
    edges = sorted({i for rows, _ in columns for i in (rows.start, rows.stop)})
    weights = transform.split([x.shape[1] for _, x in columns])
    r = transform.new_empty((0, transform.shape[1]))

    for start, stop in pairwise(edges):
        active = [
            (x[start - rows.start : stop - rows.start], t)
            for (rows, x), t in zip(columns, weights, strict=True) if rows.start <= start < rows.stop
        ]

        if not active:
            continue
        blocks, parts = zip(*active, strict=True)
        t = torch.cat(parts)
        height = max(1, _CHUNK // len(t))

        for i in range(0, stop - start, height):
            x = torch.cat([block[i : i + height].double() for block in blocks], dim=1)
            local = torch.linalg.qr(x, mode="r").R @ t
            r = torch.linalg.qr(torch.cat((r, local)), mode="r").R
    return r


def _maps(left: OverlaySubspace, right: OverlaySubspace) -> dict:
    """Compare U Uᵀ and U H_reduced Uᵀ in the shared parameter coordinates."""
    shared = len(left.columns) == len(right.columns) and all(
        s == t and torch.equal(x, y)
        for (s, x), (t, y) in zip(left.columns, right.columns, strict=True)
    )

    columns = left.columns if shared else left.columns + right.columns
    u, v = left.transform.double(), right.transform.double()
    same_basis = shared and torch.equal(u, v)
    transform = torch.cat((u, v), dim=1) if shared else torch.block_diag(u, v)

    gram = gram_matrix(columns, transform)
    require(bool(torch.isfinite(gram).all()), "Non-finite basis Gram matrix")
    compact: Tensor | None = None

    def inner(a: Tensor, b: Tensor, cross: Tensor) -> float:
        """Evaluate the Frobenius inner product from the cross-Gram matrix."""
        return float(((a @ cross) * (b @ cross.T).T).sum())

    def distance(a: Tensor, b: Tensor) -> float:
        """Subtract the maps before squaring if the traces lose half their precision."""
        nonlocal compact
        k = len(a)
        squares = inner(a, a, gram[:k, :k]) + inner(b, b, gram[k:, k:])
        squared = squares - 2 * inner(a, b, gram[:k, k:])

        require(math.isfinite(squared), "Non-finite operator difference")
        if same_basis and torch.equal(a, b):
            return 0.0
        if squared > math.sqrt(math.ulp(1.0)) * abs(squares):
            return math.sqrt(squared)

        if compact is None:
            compact = _compact_basis(columns, transform)
        x, y = compact[:, :k], compact[:, k:]
        delta = x @ (a - b) @ x.T if same_basis else x @ a @ x.T - y @ b @ y.T

        error = float(delta.norm())
        require(math.isfinite(error), "Non-finite operator difference")
        return error

    def signed(space: OverlaySubspace) -> Tensor:
        """Retain the signs of the eigenvalues and the recorded eigenvectors."""
        v = space.eigenvectors.double()
        return (v * space.eigenvalues.double()) @ v.T

    identity = torch.eye(len(left.eigenvalues), dtype=torch.float64)
    other = torch.eye(len(right.eigenvalues), dtype=torch.float64)
    return dict(basis_map=distance(identity, other), signed_map=distance(signed(left), signed(right)))


def _spectrum(left: Tensor, right: Tensor) -> dict:
    """Compare ordered signed values only when the two retained ranks agree."""
    a, b = left.sort().values, right.sort().values
    result = dict(reference=a.tolist(), regenerated=b.tolist())

    if len(a) != len(b):
        return dict(result, comparable=False, reason="Different retained ranks")
    return dict(result, comparable=True, **_tensor("spectrum", a, b))


def _check(space: OverlaySubspace, factors: dict, base: Tensor) -> None:
    """Require complete corrections, projected residuals and conformable sparse factors."""
    require(space.dim == base.numel(), "Wrong ambient dimension")
    require(set(factors["deltas"]) == {*_RESIDUALS, "ctrl_U"}, "Incomplete corrections")
    require(set(factors["projections"]) == set(_RESIDUALS), "Incomplete projections")

    for name, v in factors["deltas"].items():
        require(v.shape == base.shape and v.dtype == base.dtype, f"Invalid correction: {name}")
    rank = len(space.eigenvalues)
    require(space.eigenvalues.shape == (rank,) and rank > 0, "Invalid spectrum")
    require(space.eigenvectors.shape == (rank, rank), "Invalid eigenvectors")

    require(space.transform.ndim == 2 and space.transform.shape[1] == rank, "Invalid retained dimension")
    require(all(rows.stop <= space.dim for rows, _ in space.columns), "Invalid block range")
    require(space.transform.dtype == base.dtype, "Incompatible basis precision")

    for v in factors["projections"].values():
        require(v.shape == (rank,) and v.dtype == base.dtype, "Invalid residual projection")


def corrections(
    left: dict, right: dict, a: OverlaySubspace, b: OverlaySubspace, base: Tensor,
) -> dict:
    """Compare corrections and lifted residuals in the common parameter layout."""
    _check(a, left, base)
    _check(b, right, base)

    pairs = dict(reference=a.pairs, regenerated=b.pairs, exact=a.pairs == b.pairs)
    pairs["shared"] = len(set(a.pairs) & set(b.pairs))
    result = dict(pairs=pairs, spectrum=_spectrum(a.eigenvalues, b.eigenvalues))
    result["frobenius_error"] = _maps(a, b)

    ds, other = left["deltas"], right["deltas"]
    result["deltas"] = {k: _tensor(k, v, other[k]) for k, v in ds.items()}

    lifted = {}
    for k in _RESIDUALS:
        x = a.lift(left["projections"][k])
        y = b.lift(right["projections"][k])
        lifted[k] = _tensor(k, x, y)

    return dict(result, lifted_projections=lifted)


def _scores(rows: list[dict]) -> dict:
    """Align block scores by the ordered pair of group labels."""
    scores = {"/".join(row["pair"]): row["value"] for row in rows}
    require(len(scores) == len(rows), "Repeated block pair")
    return scores


def readings(a: dict, b: dict) -> dict:
    """Compare ordered probe requests, pair scores, lengths and radius multipliers."""
    scales = ("base_scaled", "rest_F", "full_B")
    lengths = ("base", *GATED)
    left = {k: a["models"][k]["norm"] for k in lengths}
    right = {k: b["models"][k]["norm"] for k in lengths}

    report = dict(displacement_norms=scalars(left, right))
    report["scales"] = scalars({k: a["scales"][k] for k in scales}, {k: b["scales"][k] for k in scales})

    original = a["geometry"].get("probe_layout")
    current = b["geometry"].get("probe_layout")
    exact = None if original is None or current is None else original == current
    report["probe_layout"] = dict(reference=original, regenerated=current, exact=exact)

    for key in ("correction_norms", "residual_norms", "projected_residual_norms"):
        if key in a["geometry"]:
            report[key] = scalars(a["geometry"][key], b["geometry"][key])

    for key in ("coupling", "offdiag_sq"):
        if key in a["geometry"]:
            report[key] = scalars(_scores(a["geometry"][key]), _scores(b["geometry"][key]))
    return report
