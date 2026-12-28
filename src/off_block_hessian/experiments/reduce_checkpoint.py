"""Reconstruct the projected Hessian, metric and corrections from a stored basis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from off_block_hessian.records.checkpoints import Checkpoint

if TYPE_CHECKING:
    from torch import Tensor


def solve_projections(space: dict, projections: dict, d0: Tensor) -> dict[str, Tensor]:
    """Solve for the four correction vectors using the stored sparse basis factors.

    Use the original signed eigensystem only through its absolute eigenvalues
    for the solve. The transverse control requires the Euclidean geometry of
    the two reconstructed vectors, including their projections onto the step.
    """
    from off_block_hessian.corrections.overlay import CoupleFacOverlay
    from off_block_hessian.corrections.subspace import build_control

    from .direction.measure import check_sum, to_space

    if set(projections) != {"full", "rest", "off"}:
        raise ValueError("All three residual projections are required")
    basis = to_space(space, d0.device)
    solver = CoupleFacOverlay(damping=1.0)

    ds = {}
    for arm, projected in projections.items():
        ds[arm] = solver.solve_projected(basis, projected.to(d0.device))

    check_sum(ds)
    ds["ctrl_U"], _ = build_control(basis, d0, ds["full"], ds["rest"])
    return ds


def rebuild(checkpoint: Checkpoint, draw: str) -> tuple[dict, dict]:
    """Compare regenerated vectors with the measured ones in parameter space."""
    from off_block_hessian.corrections.subspace import norm

    step = checkpoint.state()["d0"]
    arrays = checkpoint.factors(draw)
    result = solve_projections(arrays["subspace"], arrays["projections"], step)
    errors = {}

    for name, vector in result.items():
        previous = arrays["deltas"][name]
        ref = norm(previous)
        difference = norm(vector - previous)
        errors[name] = dict(l2=difference, relative_l2=difference / ref if ref else None)

    return result, errors


def corrections(argv: list[str] | None = None) -> None:
    """Write the three reconstructed residual corrections and the two-norm control."""
    parser = argparse.ArgumentParser(description=rebuild.__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--draw", choices="PSM", default="P")
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    import torch

    vectors, errors = rebuild(Checkpoint.open(args.archive), args.draw)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        torch.save(vectors, stream)
    print(json.dumps(errors, indent=2, allow_nan=False))


def reduced_system(checkpoint: Checkpoint, draw: str) -> dict:
    """Recover the realised coordinates in the original basis on the CPU."""
    from .direction.sensitivity_factors import extract

    a = checkpoint.observations[draw]["a"]
    d0 = checkpoint.state()["d0"]
    factors = checkpoint.factors(draw)
    key = ("seed", "step", "capture_sha256")

    if any(factors[k] != a[k] for k in key):
        raise ValueError("The correction is bound to another checkpoint")
    if factors["drawset"] != ("sensitivity" if draw == "S" else "primary"):
        raise ValueError("Incorrect random streams for the requested construction")

    rule = "mass" if draw == "M" else "coupling"
    if factors.get("pair_rule", "coupling") != rule:
        raise ValueError("Incorrect block selection rule")
    return extract(factors, a, d0)


def _model_readings(checkpoint: Checkpoint, draw: str, reduced: dict) -> tuple[dict, str | None]:
    """Keep the original gated readings and add only the control measured on S's graph."""
    models = checkpoint.observations[draw]["a"]["models"]
    if draw == "M":
        return models, None

    s = checkpoint.observations["S"]["a"]
    if draw == "S":
        point, source = s.get("control_model"), "S.a.control_model"
    else:
        point, source = s.get("P_direct", {}).get("ctrl_U"), "S.a.P_direct.ctrl_U"

    if not isinstance(point, dict) or not {"model", "undamped", "norm"} <= point.keys():
        raise ValueError(f"Missing direct control reading: {source}")
    length = point["norm"]
    if not (length > 0 and abs(reduced["displacements"]["ctrl_U"] / length - 1) <= 1e-5):
        raise ValueError(f"Incorrect control displacement length: {source}")

    return dict(models, ctrl_U=point), source


def reconstruct(checkpoint: Checkpoint, draw: str) -> dict:
    """Compare signed model changes and measure the projected off-block action."""
    from off_block_hessian.analysis.comparisons import projection_fraction

    from .direction.sensitivity_factors import model_changes

    a = checkpoint.observations[draw]["a"]
    reduced = reduced_system(checkpoint, draw)
    models, source = _model_readings(checkpoint, draw, reduced)
    scores, errors = model_changes(reduced, models)
    coverage = a["geometry"]["coverage"]

    fraction = None
    if coverage["denominator"] > coverage["resolution_norm"] ** 2:
        projected = reduced["projections"]["off"]
        fraction = projection_fraction(reduced["G"], projected, coverage["denominator"])

    result = dict(draw=draw, scores=scores, errors=errors, capture_fraction=fraction)
    return dict(result, system=reduced, control_model_source=source)


def main(argv: list[str] | None = None) -> None:
    """Write the small system and its discrepancy from the direct model readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--draw", choices="PSM", default="P")
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    packet = Checkpoint.open(args.archive)

    result = reconstruct(packet, args.draw)
    text = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        print(text, file=stream)

    print(f"{args.draw} projected fraction: {result['capture_fraction']}")
