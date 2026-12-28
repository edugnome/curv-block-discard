"""Recalculate tables and figures from a source distribution."""

import sys
from pathlib import Path


def main() -> int:
    """Use the SDK and records next to this file, regardless of the current directory."""
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    from off_block_hessian.cli import main as run

    return run(["reproduce", "--root", str(root), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
