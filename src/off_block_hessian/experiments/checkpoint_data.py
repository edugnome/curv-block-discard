"""Read one checkpoint offline, or fetch a selected ZIP from a supplied record."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from off_block_hessian.analysis.directions import BATCHES, MEASURES
from off_block_hessian.records.article import write_rows

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from off_block_hessian.records.checkpoints import Checkpoint

    from .checkpoint_replay import Evaluation


def _key(checkpoint: Checkpoint) -> dict:
    """Identify the network and update shared by all constructions."""
    return {k: checkpoint.index[k] for k in ("cell", "seed", "step")}


def _draw(checkpoint: Checkpoint, draw: str) -> dict:
    """Return the requested construction or raise an error if it is missing."""
    if draw not in checkpoint.observations:
        raise ValueError(f"No construction {draw!r} at {_key(checkpoint)}")
    return checkpoint.observations[draw]


def _recorded(record: dict, batch: str) -> dict[str, float]:
    """Read the nine proposals and references before acceptance, excluding repeats."""
    if batch == "A":
        reads = record["a"]["reads"]
    else:
        reads = record.get("b", {}).get("reads", {}).get(batch)

    if batch not in BATCHES or not isinstance(reads, list) or not reads:
        raise ValueError(f"No measurement for batch {batch!r} in this draw")
    losses = reads[0]
    if not isinstance(losses, dict) or losses.keys() != set(MEASURES):
        raise ValueError(f"Incomplete measurements on {batch}")

    for value in losses.values():
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"Invalid recorded cross-entropy on {batch}")
    return losses


def inspect(checkpoint: Checkpoint, draw: str = "P") -> dict:
    """Show the measured losses and the scale factors and decisions fixed on A."""
    record = _draw(checkpoint, draw)
    a = record["a"]
    result = dict(_key(checkpoint), draw=draw, A=_recorded(record, "A"))
    result.update(scales=a["scales"], gates=a["gates"])

    if "b" in record:
        result["B"] = {k: _recorded(record, k) for k in BATCHES[1:]}
    return result


def export(checkpoint: Checkpoint, output: Path) -> None:
    """Export loss rows and full observations from the scalar records."""
    from off_block_hessian.reporting.article import destination

    rows = []
    for draw in checkpoint.index["draws"]:
        record = _draw(checkpoint, draw)
        key = dict(_key(checkpoint), draw=draw)

        for batch in BATCHES if "b" in record else ("A",):
            rows.append(dict(key, batch=batch, **_recorded(record, batch)))

    with destination(Path.cwd(), output) as folder:
        write_rows(folder / "losses.csv", rows)
        with (folder / "observations.json").open("x", encoding="utf-8") as stream:
            json.dump(checkpoint.observations, stream, indent=2, allow_nan=False)
            stream.write("\n")


def evaluation(
    checkpoint: Checkpoint, batch: str = "A", *, device: str = "cpu"
) -> AbstractContextManager[Evaluation]:
    """Open a model for custom steps and Hessian products on one saved batch.

    Within ``with evaluation(checkpoint) as trial``, use ``trial.loss(w)`` for
    the cross-entropy at θ + w and ``trial.curvature().hvp(w)`` for H(θ)w.
    Both take flat group-major vectors like the measured step ``trial.d0``.
    """
    if batch not in BATCHES:
        raise ValueError(f"Unknown batch: {batch!r}")

    from .checkpoint_replay import restored_batch

    return restored_batch(checkpoint, batch, device)


def replay(
    checkpoint: Checkpoint, draw: str, batch: str, *, device: str = "cpu"
) -> dict:
    """Compare every replayed endpoint with its recorded loss independently of gate outcomes."""
    record = _draw(checkpoint, draw)
    recorded = _recorded(record, batch)

    with evaluation(checkpoint, batch, device=device) as trial:
        deltas = checkpoint.factors(draw)["deltas"]
        replayed = trial.losses(deltas, record["a"]["scales"])

    errors = {k: abs(replayed[k] - recorded[k]) for k in replayed}
    result = dict(_key(checkpoint), draw=draw, batch=batch, device=device)
    result.update(recorded=recorded, replayed=replayed, absolute_error=errors)
    result["max_absolute_error"] = max(errors.values())

    result["comparison"] = "Descriptive only: CPU and CUDA arithmetic can differ."
    return result


def _parser() -> argparse.ArgumentParser:
    """Define the checkpoint command parser using the standard library."""
    parser = argparse.ArgumentParser(prog="off-block-hessian data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list the checkpoints in a local CSV")
    listing.add_argument("index", type=Path, metavar="INDEX")

    fetch = commands.add_parser("fetch", help="download one ZIP", allow_abbrev=False)
    fetch.add_argument("index", type=Path, metavar="INDEX")
    fetch.add_argument("cell", metavar="CELL")
    fetch.add_argument("seed", type=int, metavar="SEED")
    fetch.add_argument("step", type=int, metavar="STEP")

    fetch.add_argument("--base-url", required=True, metavar="URL", help="Zenodo files URL")
    fetch.add_argument("--output", type=Path, required=True, metavar="DIR")

    project = commands.add_parser("project", help="compare compact signed systems and projections")
    project.add_argument("folder", type=Path, help="directory of observations.zip and reduced-systems.zip")
    project.add_argument("output", type=Path, help="new directory for the three CSV tables")

    show = commands.add_parser("inspect", help="show recorded losses and decisions")
    verify = commands.add_parser("verify", help="check all members against their hashes")
    save = commands.add_parser("export", help="write loss rows and observation records")
    run = commands.add_parser("replay", help="compare one batch with its saved losses")

    for command in (show, verify, save, run):
        command.add_argument("archive", type=Path, metavar="ZIP")
    for command in (show, run):
        command.add_argument("--draw", choices=("P", "S", "M"), default="P")

    verify.add_argument("--sha256", metavar="HASH", help="expected SHA-256 of the ZIP")
    save.add_argument("output", type=Path, metavar="OUTPUT", help="new directory")
    run.add_argument("--batch", choices=BATCHES, default="A", help="M has only A")
    run.add_argument("--device", default="cpu", help="cpu (default) or cuda[:index]")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one operation, accessing the network only for an explicit fetch."""
    args = _parser().parse_args(argv)

    from off_block_hessian.records.checkpoints import Checkpoint, fetch, read_index

    if args.command == "project":
        from off_block_hessian.reporting import projected_action

        projected_action.export(args.folder, args.output)
        print(args.output)
        return

    if args.command == "list":
        print(json.dumps(read_index(args.index), indent=2))
        return

    if args.command == "fetch":
        key = args.cell, args.seed, args.step
        print(fetch(args.index, *key, base_url=args.base_url, output=args.output))
        return

    checkpoint = Checkpoint.open(args.archive, sha256=getattr(args, "sha256", None))
    if args.command == "export":
        export(checkpoint, args.output)
        print(args.output)
        return

    if args.command == "verify":
        checkpoint.verify()
        result = dict(_key(checkpoint), verified=True)
    elif args.command == "inspect":
        result = inspect(checkpoint, args.draw)

    else:
        result = replay(checkpoint, args.draw, args.batch, device=args.device)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
