"""Compare a checkpoint ZIP with one regenerated state on the CPU.

The report is descriptive. Each input must agree with its own receipts;
the serialisations may differ. Probe seeds must match. Recorded request layouts
provide an additional check on probe generation. A pointwise spectral comparison
requires equal retained ranks. On a mismatch, report both spectra and exit with
a non-zero status.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from off_block_hessian.analysis.directions import BATCHES
from off_block_hessian.records import checkpoint_index, checkpoints
from off_block_hessian.records.integrity import require

from .checkpoint_data import _recorded
from .direction.records import atomic_json

if TYPE_CHECKING:
    from torch import Tensor

    from off_block_hessian.corrections.overlay import OverlaySubspace
    from off_block_hessian.records.checkpoints import Checkpoint


def _file(root: Path, name: str) -> Path:
    """Resolve files only at the fixed paths in the checkpoint layout."""
    path = root / name
    require(path.is_file() and path.resolve() == path, f"Missing or linked file: {name}")
    return path


def _metadata(root: Path, name: str) -> dict:
    """Apply the same JSON limits and field checks as for an archived state."""
    path = _file(root, name)
    require(path.stat().st_size <= checkpoint_index.MAX_METADATA_BYTES, f"Oversized {name}")
    return checkpoints._json(path.read_bytes(), name)


def _inputs(root: Path, index: dict) -> tuple[dict, dict, dict[str, checkpoints._Member]]:
    """Bind the new receipts to the reference key but to the new tensor hashes."""
    manifest = _metadata(root, "manifest.json")
    observations = _metadata(root, "observations.json")
    digest = checkpoint_index.checked_sha256(manifest["sha256"], "state.pt")
    checkpoints._bind_capture(manifest, index, digest)

    size = _file(root, "state.pt").stat().st_size
    specs = {"state.pt": checkpoints._Member(size, digest)}
    for batch in BATCHES[1:]:
        entry = observations["P"]["b"]["batches"][batch]
        specs[f"batches/{batch}.pt"] = checkpoints._receipt(entry, batch)

    if "M" not in index["draws"] and os.path.lexists(root / "corrections/M.pt"):
        raise ValueError("Unexpected mass-ranked correction for this checkpoint")

    for draw in index["draws"]:
        entry = observations[draw]["a"]["factors"]
        specs[f"corrections/{draw}.pt"] = checkpoints._receipt(entry, draw)
    checkpoints._bind_observations(observations, index, specs)
    return manifest, observations, specs


def _load(root: Path, name: str, spec: checkpoints._Member) -> dict:
    """Check the local tensor file before loading from the same open stream."""
    import torch

    with _file(root, name).open("rb") as source:
        checkpoint_index.copy_verified(source, spec.size, spec.sha256, name)
        source.seek(0)
        result = torch.load(source, weights_only=True, map_location="cpu")

    require(isinstance(result, dict), f"Invalid tensor record: {name}")
    return result


def _capture(payload: dict, manifest: dict) -> None:
    """Check the training identity in the capture against the manifest."""
    for k in ("seed", "step", "phase", "config"):
        require(payload[k] == manifest[k], f"Capture and manifest disagree on {k}")


def _space(draw: str, factors: dict, a: dict) -> OverlaySubspace:
    """Associate a sparse basis with the correct capture, ranking rule and draw."""
    import torch

    from .direction.measure import to_space

    for key in ("seed", "step", "capture_sha256"):
        require(factors[key] == a[key], f"{draw} factors disagree on {key}")
    geo = a["geometry"]
    stream = "sensitivity" if draw == "S" else "primary"
    rule = "mass" if draw == "M" else "coupling"

    for source in (factors, geo):
        require(source["drawset"] == stream, f"Wrong random stream for {draw}")
        require(source.get("pair_rule", "coupling") == rule, f"Wrong ranking rule for {draw}")

    space = to_space(factors["subspace"], torch.device("cpu"))
    pairs = tuple(map(tuple, geo["selected_pairs"]))
    require(bool(space.pairs) and space.pairs == pairs, f"Wrong {draw} pairs")
    require(space.eigenvalues.tolist() == a["spectrum"], f"Wrong {draw} spectrum")
    return space


def _draw(
    draw: str, left: dict, right: dict, reference: dict, regenerated: dict, base: Tensor,
) -> dict:
    """Compare one draw at a time, using only construction batch A for M's losses."""
    from off_block_hessian.analysis import tensor_differences as diff

    a, b = reference["a"], regenerated["a"]
    require(a["geometry"]["seeds"] == b["geometry"]["seeds"], f"Different {draw} probe seeds")
    spaces = _space(draw, left, a), _space(draw, right, b)
    report = diff.corrections(left, right, *spaces, base)
    report.update(diff.readings(a, b))

    batches = ("A",) if draw == "M" else BATCHES
    report["cross_entropy"] = {
        k: diff.scalars(_recorded(reference, k), _recorded(regenerated, k)) for k in batches
    }
    return report


def compare(checkpoint: Checkpoint, directory: Path) -> dict:
    """Compare one matched state, releasing each batch and draw before the next."""
    from off_block_hessian.analysis import tensor_differences as diff

    root = directory.resolve(strict=True)
    index = checkpoint.index
    manifest, observations, specs = _inputs(root, index)
    report = {name: index[name] for name in ("cell", "seed", "step")}

    left = checkpoint.state()
    right = _load(root, "state.pt", specs["state.pt"])
    _capture(left, checkpoint.manifest)
    _capture(right, manifest)

    report["state"] = diff.state(left, right)
    batches = {"A": diff.batch("A", left, right)}
    base = left["d0"]
    del left, right

    for name in BATCHES[1:]:
        path = f"batches/{name}.pt"
        batches[name] = diff.batch(name, checkpoint.batch(name), _load(root, path, specs[path]))
    report["batches"] = batches

    draws = {}
    for draw in index["draws"]:
        path = f"corrections/{draw}.pt"
        records = checkpoint.observations[draw], observations[draw]
        draws[draw] = _draw(draw, checkpoint.factors(draw), _load(root, path, specs[path]), *records, base)

    report["draws"] = draws

    report["comparison"] = (
        "Descriptive only. Relative L2 errors use the ZIP norm and are null at zero. "
        "Projections are lifted by each draw's U. Frobenius errors compare U Uᵀ and "
        "U H_reduced Uᵀ in parameter space and are subject to round-off near zero. "

        "probe_layout.exact compares ordered requests and is null when either "
        "layout is missing. Realised probe values also depend on the generator."
    )

    return report


def main(argv: list[str] | None = None) -> None:
    """Print the comparison or save it to a new JSON file, keeping both inputs intact."""
    parser = argparse.ArgumentParser(
        prog="off-block-hessian regenerate compare", description=__doc__, allow_abbrev=False,
    )

    parser.add_argument("archive", type=Path, metavar="ZIP", help="reference checkpoint")
    parser.add_argument("directory", type=Path, metavar="DIRECTORY", help="one regenerated state")
    parser.add_argument("--output", type=Path, metavar="JSON", help="write results to a new JSON file")
    args = parser.parse_args(argv)

    if args.output is not None and os.path.lexists(args.output):
        raise FileExistsError(args.output)
    report = compare(checkpoints.Checkpoint.open(args.archive), args.directory)

    if args.output is None:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        atomic_json(args.output, report)

    unpaired = [k for k, v in report["draws"].items() if not v["spectrum"]["comparable"]]
    if unpaired:
        raise ValueError(f"Different retained ranks: no pointwise spectrum comparison for {unpaired}")
