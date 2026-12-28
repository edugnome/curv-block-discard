"""Rebuild the mass comparison from accepted receipts and check the factor audit."""

from __future__ import annotations

import csv
import json
from io import StringIO
from math import isclose
from pathlib import Path

from off_block_hessian.analysis import direction_pair_report as report
from off_block_hessian.analysis import directions as study

from .article import Record, read_data
from .integrity import require, sha

_AUDIT_SHA256 = "8ccf7bfebaf249f078fcdff2bdc264f3ddbda6cfc418c52e946a8551839f96b5"


def _factor_rows(root: Path, prefix: int) -> list[Record]:
    """Authenticate the independent factor checks and the continuation transcript."""
    audit = json.loads(read_data(root, "directions/mass/checks/factor-checks.json"))
    require(audit["source_sha256"] == _AUDIT_SHA256, "Changed factor audit source")

    records = audit["records"]
    lines = (json.dumps(row, allow_nan=False) + "\n" for row in records[prefix:])
    checksum = sha("".join(lines).encode())
    require(checksum == audit["tail_output_sha256"], "Changed factor audit")
    return records


def _scales(proposal: Record) -> None:
    """Recover the two reciprocal scale factors from the native correction lengths."""
    norms = proposal["geometry"]["correction_norms"]
    full, rest = norms["full"], norms["rest"]
    for arm, expected in (("full_B", rest / full), ("rest_F", full / rest)):
        scale = proposal["scales"][arm]

        valid = isclose(scale, expected, rel_tol=1e-12, abs_tol=1e-12)
        require(valid, f"Wrong matched correction scale: {arm}")


def _factors(check: Record, row: Record, paired: Record) -> None:
    """Match the recorded FP64 comparisons to the direct signed model differences."""
    name = row["name"]
    require(check["key"] == name and check["readback"], f"Missing factor check: {name}")

    valid = check["original_ranking"] and check["n_scores_exceed"] == 0
    require(
        valid and check["same_selection"] == paired["same_order"],
        f"Wrong rankings: {name}",
    )

    require(
        check["max_score_error"] == report._coupling_change(row),
        f"Changed scores: {name}",
    )

    for tag in ("P", "M"):
        _scales(row[tag])
        for model, column in (("m", "model_r"), ("q", "undamped_r")):
            audit = check[tag][model]
            gap = abs(paired[f"{tag}_{column}"])

            require(audit["gap_abs"] == gap, f"Wrong {tag} {model} difference: {name}")
            ratio = audit["abs_error"] / max(gap, 1e-30)
            valid = 0 <= ratio < 1 and audit["sign_agrees"]
            same = valid and ratio == audit["error_ratio"]
            require(same, f"Unconfirmed {tag} {model} sign: {name}")


def _table(root: Path, name: str, rows: list[Record]) -> None:
    """Compare each CSV field to the corresponding value reconstructed from receipts."""
    data = read_data(root, f"directions/mass/tables/{name}.csv").decode()
    saved = csv.DictReader(StringIO(data))

    for i, (row, actual) in enumerate(zip(rows, saved, strict=True)):
        expected = {key: str(value) for key, value in row.items()}
        require(actual == expected, f"Different {name} row {i}")


def verify_tables(root: Path, records: list[Record], prefix: int, freeze: str) -> None:
    """Reconcile per-block, per-state and per-trajectory results and their totals."""
    rows = [report.paired(row) for row in records]
    factors = _factor_rows(root, prefix)

    for check, row, paired in zip(factors, records, rows, strict=True):
        _factors(check, row, paired)

    groups = report._groups(rows)
    summary = dict(groups={k: report.describe(v) for k, v in groups.items()})
    summary.update(qc=report._qc(records), margin=report._margins(groups))
    saved = json.loads(read_data(root, "directions/mass/tables/summary.json"))
    require(summary == saved, "Different mass summary")

    blocks = report._blocks(records)
    transitions = report._transitions(records)
    trajectories = report._trajectories(rows)

    _table(root, "paired", rows)
    _table(root, "blocks", blocks)
    _table(root, "transitions", transitions)
    _table(root, "trajectories", trajectories)

    totals = dict(status="PASS", pairs=len(rows), freeze_sha256=freeze)
    totals.update(evaluations=2 * len(rows) * len(study.MEASURES))
    totals.update(decisions=2 * len(rows) * len(study.GATED))
    totals.update(blocks=len(blocks), trajectories=len(trajectories))
    totals.update(transitions=len(transitions), summary_groups=len(groups))

    totals["primary"] = summary["groups"]["all"]["primary"]
    independent = json.loads(read_data(root, "directions/mass/tables/independent.json"))
    require(totals == independent, "Different independent audit totals")
