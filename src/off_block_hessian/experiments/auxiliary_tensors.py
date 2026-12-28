"""Compare tensor leaves in two pilot files or CIFAR state dictionaries on CPU.

Compare paths, shapes and dtypes exactly. The comparison covers tensor leaves;
metadata such as timestamps is outside its scope. The aggregate norm is a
numerical diagnostic only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

Location = tuple[tuple[str, Any], ...]


def _tensors(path: Path) -> dict[Location, Tensor]:
    """Index leaves by dictionary key and position within sequences."""
    import torch

    leaves = {}

    def visit(value: Any, key: Location) -> None:
        """Keep path components separate so keys containing separators stay distinct."""
        if isinstance(value, torch.Tensor):
            leaves[key] = value

        elif isinstance(value, dict):
            for k, item in value.items():
                visit(item, (*key, ("key", k)))

        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                visit(item, (*key, ("index", i)))

    visit(torch.load(path, weights_only=True, map_location="cpu", mmap=True), ())
    return leaves


def compare(reference: Path, regenerated: Path) -> dict:
    """Report absolute and reference-relative differences across matching tensors."""
    from off_block_hessian.analysis.tensor_differences import _group

    a, b = _tensors(reference), _tensors(regenerated)
    if a.keys() != b.keys():
        raise ValueError(f"Different tensor paths, for example {next(iter(a.keys() ^ b.keys()))}")

    errors = _group((str(k), v, b[k]) for k, v in a.items())
    return dict(tensors=len(a), **errors)


def main(argv: list[str] | None = None) -> None:
    """Compare the two measurement files and print the result to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="original .pt file")
    parser.add_argument("regenerated", type=Path, help="corresponding regenerated .pt file")

    args = parser.parse_args(argv)
    print(json.dumps(compare(args.reference, args.regenerated), indent=2, allow_nan=False))
