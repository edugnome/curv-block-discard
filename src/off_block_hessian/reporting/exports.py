"""Export measured observations and derived contrasts as strict JSON Lines."""

from __future__ import annotations

import json
import math
import re

# isort: split

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from off_block_hessian.analysis.residual_ablation import residual_contrast_rows
from off_block_hessian.records import crossing_pairs as pairs_io
from off_block_hessian.records.article import Record

from .config import DataPaths
from .diagnostics import complete_proposal_decomposition
from .loader import load
from .manifests import load_studies

crossing_pairs = pairs_io.crossing_pairs
public_crossing_pairs = pairs_io.public_crossing_pairs
reconcile_crossing_pairs = pairs_io.reconcile_crossing_pairs


def encode_nonfinite(value: Any) -> Any:
    """Keep missing, undefined and signed infinite observations distinguishable."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return {"nonfinite": "NaN"}
        return {"nonfinite": "+Infinity" if value > 0 else "-Infinity"}

    if isinstance(value, dict):
        return {key: encode_nonfinite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode_nonfinite(item) for item in value]
    return value


def scientific_checkpoint_epochs(observation: Record) -> Record:
    """Retain checkpoint epochs but omit local file paths."""
    checkpoints = observation.get("checkpoints")
    if checkpoints is None:
        return dict(observation)

    if not isinstance(checkpoints, dict) or "checkpoint_epochs" in observation:
        raise ValueError("invalid checkpoint epoch map")
    if any(not isinstance(epoch, str) or not epoch.isdecimal() for epoch in checkpoints):
        raise ValueError("invalid checkpoint epoch map")

    return {
        **{key: value for key, value in observation.items() if key != "checkpoints"},
        "checkpoint_epochs": list(checkpoints),
    }


def seed_rows(bundle: str, data: Record) -> Iterator[Record]:
    """Yield each seed observation with its model and checkpoint labels."""

    def walk(node: Any, cell: list[str]) -> Iterator[Record]:
        """Descend through model and checkpoint keys, ignoring provenance."""
        if not isinstance(node, dict):
            return

        if isinstance(node.get("seeds"), dict):
            for label, observation in sorted(node["seeds"].items()):
                if re.fullmatch(r"seed_\d+", label) is None:
                    raise ValueError(f"ambiguous seed label: {label}")

                yield {
                    "bundle": bundle,
                    "cell": cell,

                    "seed": int(label[5:]),
                    "observation": scientific_checkpoint_epochs(observation),
                }
            return

        for key, value in sorted(node.items()):
            if key != "meta":
                yield from walk(value, [*cell, key])

    yield from walk(data, [])


def validity_rows(bundle: str, data: Record) -> Iterator[Record]:
    """Identify each probe by trajectory, seed and step, keeping repeats separate."""
    direction = {"exp11_sgd": "sgd", "exp11_adam": "adam"}.get(bundle, "kfac")

    for row in seed_rows(bundle, data):
        steps = set()
        for index, probe in enumerate(row["observation"]["probes"]):
            step = probe["step"]

            if step in steps:
                raise ValueError(
                    f"duplicate step in {bundle}/seed_{row['seed']}: {step}"
                )
            steps.add(step)

            yield {
                "bundle": bundle,
                "seed": row["seed"],

                "direction": direction,
                "step": step,
                "index": index,
                "observation": probe,
            }


def _write_rows(path: Path, rows: list[Record]) -> None:
    """Write unrounded values, using explicit tags for non-finite observations."""
    with path.open("x", encoding="ascii") as stream:
        for row in rows:
            stream.write(json.dumps(encode_nonfinite(row), allow_nan=False) + "\n")


def export_tables(data_root: Path, output: Path) -> dict[str, int]:
    """Check every input before writing one file per observation family."""
    bundles = load_studies(DataPaths(data_root / "reporting"))
    crossing = bundles["exp8_crossing_check"]

    if crossing.get("format") == "curv-scientific-crossing-v1":
        pairs = list(public_crossing_pairs(data_root / "records/crossing-pairs.jsonl"))
    else:
        pairs = list(crossing_pairs(data_root / "records/crossing-primary.tar.gz"))

    reconcile_crossing_pairs(pairs, crossing)
    tables: dict[str, list[Record]] = {
        "phi": [],
        "correction": [],
        "conditioning": [],

        "validity": [],
        "pilot": [],
        "crossing-summary": [],
        "crossing-pairs": pairs,
    }

    pilot = bundles["causal_pilot"]["rows"] if "causal_pilot" in bundles else []

    for row in pilot:
        tables["pilot"].append({
            "bundle": "causal_pilot", "seed": row["seed"], "step": row["step"],
            "observation": row,
        })

    for row in crossing["source_analysis"]["analysis"]["cells"]:
        identity = {key: row[key] for key in ("seed", "model", "batch")}
        tables["crossing-summary"].append({
            "bundle": "exp8_crossing_check", "cell": row["id"], **identity, "observation": row,
        })

    for bundle, data in sorted(bundles.items()):
        if bundle in ("causal_pilot", "exp8_crossing_check"):
            continue

        if bundle.startswith("exp11"):
            tables["validity"].extend(validity_rows(bundle, data))
        else:
            family = {"exp10": "conditioning", "exp7": "correction"}.get(bundle, "phi")
            tables[family].extend(seed_rows(bundle, data))

    output.mkdir(parents=True, exist_ok=False)
    for family, rows in tables.items():
        _write_rows(output / f"{family}.jsonl", rows)
    return {family: len(rows) for family, rows in tables.items()}


def export_proposal_rows(data_root: Path, output: Path) -> dict[str, int]:
    """Write damped, undamped and measured changes for each proposal."""
    analysis = complete_proposal_decomposition(
        load(DataPaths(data_root / "reporting"), "exp7")
    )

    fields = (
        "input_bundle", "arm", "seed", "step", "accepted", "rejected_by",
        "damping", "damping_source", "delta_m", "delta_penalty", "delta_q",
        "delta_loss", "binary32_sign_screen", "borderline_q",
    )

    raw_fields = ("m_kfac", "m_proposal", "norm_d0", "norm_d1", "loss_d0", "loss_d1")
    rows = []

    for method in ("kfac+overlay", "ekfac+overlay"):
        for row in analysis["arms"][method]["records"]:
            changes = {key: row[key] for key in fields}
            raw = {key: row["raw"][key] for key in raw_fields}
            rows.append({**changes, **raw})

    output.mkdir(parents=True, exist_ok=False)

    with (output / "proposal-decomposition.jsonl").open(
        "x", encoding="ascii"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")

    return {"proposal-decomposition": len(rows)}


def export_residual_contrasts(data_root: Path, output: Path) -> dict[str, int]:
    """Write raw scale and norm-matched comparisons separately from the observations."""
    bundle = load(DataPaths(data_root / "reporting"), "residual_ablation_v2")
    rows = list(residual_contrast_rows(bundle))
    output.mkdir(parents=True, exist_ok=False)
    _write_rows(output / "residual-contrasts.jsonl", rows)

    return {
        "scale": sum(row["type"] == "scale" for row in rows),
        "matched_full_rest": sum(row["type"] == "matched_full_rest" for row in rows),
    }
