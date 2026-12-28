"""Export the verified endpoint measurements from the selected pilot runs."""

import argparse
import json
from pathlib import Path

from off_block_hessian.records.causal_pilot import export_cohort


def main() -> None:
    """Write the validated pilot cohort to a new JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bundle = export_cohort(args.run_root)
    data = json.dumps(bundle, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        print(data, file=out)
