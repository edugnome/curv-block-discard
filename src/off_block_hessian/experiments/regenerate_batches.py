"""Recreate a trajectory’s input tensors by replaying the input pipeline, stopping before updates.

The initialisation of the classifier consumes the CPU random stream before the
first sampler permutation. Worker processes then retain their augmentation state
across epochs. The transfer batches use independent per-image streams.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from off_block_hessian.analysis.directions import BATCHES, SEEDS, STEPS
from off_block_hessian.records.checkpoints import Checkpoint
from off_block_hessian.records.integrity import checksum

from .config import DIRECTION_PROFILES, DirectionProfile


def construction_batches(loader: Any, steps: Sequence[int]) -> Iterator[tuple]:
    """Retain the ordered indices and samples at zero-based steps across epochs."""
    if not steps or min(steps) < 0 or list(steps) != sorted(set(steps)):
        raise ValueError("Expected distinct increasing steps")
    step = 0

    while step <= steps[-1]:
        start = step
        for x, y in loader:
            if step in steps:
                yield step, loader.ids.copy(), x, y

            if step == steps[-1]:
                return
            step += 1
        if start == step:
            raise ValueError("No complete minibatch in this epoch")


def same_batch(left: dict, right: dict) -> bool:
    """Compare ordered sample identifiers, source digests and decoded tensor values."""
    import torch

    if any(left[k] != right[k] for k in ("ids", "file_sha256")):
        return False

    return all(
        left[k].dtype == right[k].dtype and torch.equal(left[k], right[k])
        for k in ("x", "y")
    )


def _series(pool: Any, profile: DirectionProfile, seed: int, steps: list[int]) -> Iterator:
    """Use the production sampler, classifier initialisation and transfer selection."""
    from .direction.batches import TrackedLoader
    from .direction.capture import capture_config
    from .training_comparison import build_model
    from .utils import set_seed

    cfg = capture_config(seed, profile)
    set_seed(seed, deterministic=cfg.training.deterministic)
    loader = TrackedLoader(pool)
    build_model(cfg, imagenet_weights=profile.weights)

    hashes = {i: checksum(Path(path)) for i, (path, _) in pool.samples.items()}
    for step, ids, x, y in construction_batches(loader, steps):
        a = dict(x=x, y=y, ids=ids, file_sha256=[hashes[i] for i in ids])
        yield step, "A", a

        selected = pool.transfer_ids(seed, step, ids, hashes, [])
        for i, name in enumerate(BATCHES[1:]):
            batch = selected[i * len(ids) : (i + 1) * len(ids)]
            yield step, name, pool.other_batch(seed, step, batch, hashes)


def regenerate(args: argparse.Namespace) -> list[dict]:
    """Save new inputs and optionally compare them to the published tensors."""
    import torch

    from .direction.batches import TrainingPool
    from .direction.cli import guard_run
    from .runtime import tensor_sha256

    guard_run(args.data_root, args.output, args.torch_home)
    profile = DIRECTION_PROFILES[args.cell]
    hub = args.torch_home.resolve() / "hub"
    if checksum(hub / "checkpoints" / profile.checkpoint) != profile.weight_sha256:
        raise ValueError("Unexpected pretrained weights")

    args.output.mkdir(parents=True, exist_ok=False)
    torch.hub.set_dir(str(hub))
    steps = list(STEPS) if args.step is None else [args.step]
    pool = TrainingPool(args.data_root, profile)
    report = []

    reference = None
    for step, name, batch in _series(pool, profile, args.seed, steps):
        key = f"{args.cell}_{args.seed}_{step}"
        if name == "A" and args.reference is not None:
            reference = Checkpoint.open(args.reference / f"{key}.zip")

        row = dict(cell=args.cell, seed=args.seed, step=step, batch=name)
        row.update(x=tensor_sha256(batch["x"]), y=tensor_sha256(batch["y"]))
        if reference is not None:
            old = reference.state() if name == "A" else reference.batch(name)
            row["equal"] = same_batch(batch, old)

        with (args.output / f"{key}_{name}.pt").open("xb") as stream:
            torch.save(batch, stream)
        report.append(row)
    return report


def main(argv: list[str] | None = None) -> None:
    """Regenerate A and B1–B4 independently of the checkpoint being compared."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=DIRECTION_PROFILES)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--step", type=int, choices=STEPS)

    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--torch-home", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="directory of checkpoint ZIPs")

    args = parser.parse_args(argv)
    rows = regenerate(args)
    path = args.output / "comparison.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(path)

    if any(row.get("equal") is False for row in rows):
        raise ValueError("Recreated inputs differ; see the per-batch comparison")
