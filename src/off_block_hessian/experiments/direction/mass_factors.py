"""Check paired construction scores on the CPU using the stored Hessian projections."""

from math import isfinite

import torch
from torch import Tensor

from off_block_hessian.analysis.direction_matrix import short_pair
from off_block_hessian.analysis.quadratic import ReducedModel, Scores
from off_block_hessian.corrections.overlay import OverlaySubspace, PairRule
from off_block_hessian.corrections.subspace import norm

from . import require
from .measure import GATED, to_space
from .sensitivity_factors import _bases


def _space(obj: dict, p: dict, a: dict, rule: PairRule) -> OverlaySubspace:
    """Match the stored spectrum and basis to the registered construction."""
    identity = obj["seed"], obj["step"], obj["capture_sha256"], obj["drawset"]
    expected = p["seed"], p["step"], a["capture_sha256"], "primary"
    require(identity == expected, "Factor identity differs")

    geometry = a["geometry"]
    recorded = geometry.get("pair_rule", "coupling")
    require(obj.get("pair_rule", "coupling") == rule == recorded, "Wrong pair rule")
    space = to_space(obj["subspace"], torch.device("cpu"))
    require(space.pairs == tuple(map(tuple, geometry["selected_pairs"])), "Wrong pairs")

    require(space.eigenvalues.tolist() == a["spectrum"], "Changed signed spectrum")
    require(space.dim == p["d0"].numel(), "Inconsistent factor dimension")
    return space


def _changes(space: OverlaySubspace, obj: dict, d: Tensor, a: dict) -> dict[str, Scores]:
    """Recover realised correction coordinates in the native basis U."""
    bases = _bases(space, a["control"])
    project = bases.native.project
    v, mu = space.eigenvectors.double(), space.eigenvalues.double()
    signed = (v * mu) @ v.T

    z = obj["projections"]["full"].double()
    require(z.shape == mu.shape, "Invalid projected residual")
    model = ReducedModel(
        bases.gram.numpy(), signed.numpy(), z.numpy(), project(d).numpy(), 1.0
    )

    x = {}
    for arm in ("full", "rest"):
        dots = project(obj["deltas"][arm]).numpy()
        x[arm] = model.coordinates(dots)

    x["rest_F"] = x["rest"] * a["scales"]["rest_F"]
    x["full_B"] = x["full"] * a["scales"]["full_B"]
    return {arm: model.scores(coeff) for arm, coeff in x.items()}


def _check_penalty(point: dict, w: Tensor) -> None:
    """Use the FP64 length of the actual, natively added displacement."""
    penalty = norm(w) ** 2 / 2
    limit = 1e-6 + 1e-5 * (abs(point["model"]) + penalty)
    error = abs(point["model"] - point["undamped"] - penalty)
    require(isfinite(limit) and error <= limit, "Inconsistent displacement penalty")


def check_scores(obj: dict, p: dict, a: dict, rule: PairRule) -> None:
    """Check direct signed m and q against base-relative and matched differences."""
    space = _space(obj, p, a, rule)
    d = p["d0"].cpu()
    changes = _changes(space, obj, d, a)
    models = a["models"]

    base = models["base"]
    _check_penalty(base, d)
    for arm in GATED:
        source = arm.split("_")[0]
        delta = obj["deltas"][source]

        if arm != source:
            delta = delta * a["scales"][arm]
        _check_penalty(models[arm], d + delta)

    left, right = short_pair(a)
    for i, field in enumerate(("model", "undamped")):
        for arm in GATED:
            direct = models[arm][field] - base[field]
            expected = changes[arm][i]

            # Subtracting separately rounded products can cancel most of the base.
            limit = 1e-6 + 1e-4 * (abs(base[field]) + abs(expected))
            error = abs(direct - expected)
            require(isfinite(limit) and error <= limit, f"Inconsistent {field}: {arm}")

        gap = models[left][field] - models[right][field]
        estimate = changes[left][i] - changes[right][i]
        limit = 1e-6 + 1e-4 * abs(estimate)
        require(abs(gap - estimate) <= limit, f"Inconsistent matched {field}")
