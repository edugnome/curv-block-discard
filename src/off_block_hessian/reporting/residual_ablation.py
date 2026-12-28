"""Collect the measured residual components and matched controls."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from off_block_hessian.analysis import residual_ablation as analysis
from off_block_hessian.records import residual_ablation as records
from off_block_hessian.records import residual_candidates as residual


def export_ablation(
    registration: Path, thresholds: Path, runs: Mapping[tuple[int, int], Path],
    output: Path, *, protected_root: Path | None = None,
) -> dict[str, int]:
    """Check the selected final runs and write the scalar records to a new directory."""

    residual.require(
        set(runs) == {(s, t) for s in residual.SEEDS for t in residual.STEPS}
        and len({p.resolve() for p in runs.values()}) == 9,
        "nine distinct explicit final run paths",
    )

    protected_paths = [*runs.values(), registration, thresholds]
    if protected_root is not None:
        protected_paths.append(protected_root)
    for protected in protected_paths:
        a, b = output.resolve(), protected.resolve()

        residual.require(
            not (a == b or a.is_relative_to(b) or b.is_relative_to(a)),
            "output/input overlap",
        )

    context = records.load_final_context(registration, thresholds)
    states, indices = [], []

    for identity, root in sorted(runs.items()):
        state, index = records.read_final_run(root, context)
        residual.require(
            (state["seed"], state["step"]) == identity, "selected final run identity"
        )

        states.append(state)
        indices.append(index)
    bundle = {
        **context,
        "schema": 1,

        "bundle": "residual_ablation_v2",
        "phase": "final",
        "states": states,
        "provenance": {**context["provenance"], "inputs": indices},
    }

    summary = analysis.ablation_summary(bundle)
    candidates = list(analysis.candidate_rows(bundle))
    encoded = {
        "results.json": records._json_bytes(bundle),
        "summary.json": records._json_bytes(summary),

        "candidates.jsonl": b"".join(
            (json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
            for r in candidates
        ),
    }

    output.mkdir(parents=True, exist_ok=False)
    for name, blob in encoded.items():
        (output / name).write_bytes(blob)
    return {"states": len(states), "drawsets": len(summary["drawsets"]), "candidates": len(candidates)}


def main() -> None:
    """Collect explicit seed and step paths for a residual export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)

    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument(
        "--state", action="append", required=True, metavar="SEED:STEP=RUN_DIR"
    )

    parser.add_argument(
        "--output-dir", type=Path, required=True, help="new staging directory"
    )
    parser.add_argument("--protected-root", type=Path)
    args = parser.parse_args()

    runs = {}
    for value in args.state:
        identity, separator, path = value.partition("=")
        if not separator:
            parser.error("--state requires SEED:STEP=RUN_DIR")

        try:
            seed, step = (int(part) for part in identity.split(":"))
        except ValueError:
            parser.error("--state requires integer SEED:STEP")

        if (seed, step) in runs:
            parser.error("duplicate --state identity")
        runs[seed, step] = Path(path)

    counts = export_ablation(
        args.registration, args.thresholds, runs, args.output_dir,
        protected_root=args.protected_root,
    )
    print(json.dumps(counts, sort_keys=True))
