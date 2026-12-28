"""Regenerate three pre-update checkpoints from local training images and weights."""

from __future__ import annotations

import argparse
from pathlib import Path

from off_block_hessian.analysis.directions import SEEDS

from .config import DIRECTION_PROFILES


def main(argv: list[str] | None = None) -> None:
    """Reproduce one training trajectory for the specified seed."""
    note = (
        "Allocate one GPU via CUDA_VISIBLE_DEVICES. This offline run needs local "
        "training images and pretrained ImageNet weights."
    )

    parser = argparse.ArgumentParser(description=__doc__, epilog=note)
    parser.add_argument("cell", choices=tuple(DIRECTION_PROFILES))
    parser.add_argument("seed", type=int, choices=SEEDS)

    paths = {
        "--data-root": "Cars or CUB dataset root",
        "--torch-home": "Cache containing hub/checkpoints",
        "--output": "Absolute path to a new directory",
    }

    for flag, text in paths.items():
        parser.add_argument(flag, metavar="DIR", type=Path, required=True, help=text)
    args = parser.parse_args(argv)

    from .direction.regeneration import regenerate

    profile = DIRECTION_PROFILES[args.cell]
    regenerate(profile, args.seed, args.data_root, args.torch_home, args.output)
