"""Compare full, remainder and two-norm control corrections on saved losses."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math

# isort: split
import statistics as st
from pathlib import Path
from typing import Any

SEEDS = tuple(range(101, 106))
STEPS = (20, 60, 200)
BATCHES = ("A", "B1", "B2", "B3", "B4")
BAND = 1.0e-4

GATED = ("full", "rest", "full_B", "rest_F")
MEASURES = ("theta", "base", "ctrl_U", "base_scaled", "off", *GATED)
ERRORS = ("norm_control_relerr", "norm_displacement_relerr", "outside_U_relerr")
Row = dict[str, Any]


def preference(delta: float) -> int:
    """Return the sign of a loss difference outside the descriptive tie band."""
    return 0 if abs(delta) <= BAND else (1 if delta > 0 else -1)


def switches(pairs: list[tuple[float, float, bool]]) -> dict[str, int]:
    """Count strict preference changes and pairs in which both proposals fall back."""
    signs = [(preference(x), preference(y)) for x, y, _ in pairs]
    counts = dict(n=len(pairs), lower_full=sum(y < 0 for _, y in signs))
    counts.update(lower_rest=sum(y > 0 for _, y in signs))
    counts.update(unresolved=sum(y == 0 for _, y in signs))

    counts.update(both_rejected=sum(f for _, _, f in pairs))
    counts.update(full_to_rest=signs.count((-1, 1)))
    counts.update(rest_to_full=signs.count((1, -1)))
    return counts


def _index(rows: list[Row]) -> dict[tuple[int, int, str], Row]:
    """Read numerical observations and require a complete, unique batch grid."""
    items: dict[tuple[int, int, str], Row] = {}
    for row in rows:
        key = int(row["seed"]), int(row["step"]), row["batch"]
        identity = row["qc"], row["draw"], row["shorter"]

        if key in items or identity[:2] != ("PASS", "P"):
            raise ValueError(f"Duplicate observation or invalid draw or QC: {key}")

        if identity[2] not in ("full", "rest"):
            raise ValueError(f"Invalid shorter arm: {key}")

        values = {field: float(row[field]) for field in (*MEASURES, *ERRORS)}
        valid = all(math.isfinite(v) and v >= 0 for v in values.values())
        if not valid or max(values[f] for f in ERRORS) > 1.0e-5:
            raise ValueError(f"Invalid loss or geometry: {key}")

        gates = {field: str(row["accept_" + field]) for field in GATED}
        if not set(gates.values()) <= {"0", "1"}:
            raise ValueError(f"Invalid gate: {key}")

        accepted = {field: flag == "1" for field, flag in gates.items()}
        items[key] = dict(values, shorter=row["shorter"], accepted=accepted)

    expected = set(itertools.product(SEEDS, STEPS, BATCHES))
    if set(items) != expected:
        raise ValueError(f"Expected {len(expected)} unique observations")

    return items


def _arms(shorter: str) -> dict[str, tuple[str, str]]:
    """Give full and remainder arms at native, shorter and longer radii."""
    lo, hi = ("full", "rest_F"), ("full_B", "rest")
    if shorter == "rest":
        lo, hi = hi, lo

    return {"": ("full", "rest"), "_r": lo, "_R": hi}


def _contrast(row: Row, construction: Row) -> Row:
    """Compute full-minus-comparator losses using decisions frozen on A."""
    fixed = ("shorter", "accepted", *ERRORS)
    if any(row[key] != construction[key] for key in fixed):
        raise ValueError("Transfer observation differs from the frozen decision on A")

    full, base = row["full"], row["base"]
    used = {key: row[key] if construction["accepted"][key] else base for key in GATED}
    values = dict(D=full - row["ctrl_U"], vs_base=full - base)
    values.update(vs_rest_F=full - row["rest_F"], vs_scaled=full - row["base_scaled"])

    values.update(applied_vs_base=used["full"] - base, off_alone=row["off"] - base)
    values["base_abs"] = abs(base - row["theta"])
    for suffix, (full_arm, rest_arm) in _arms(construction["shorter"]).items():
        values["raw" + suffix] = row[full_arm] - row[rest_arm]
        values["applied" + suffix] = used[full_arm] - used[rest_arm]

    return values


def _average(rows: list[Row]) -> Row:
    """Average each numerical column with equal weights."""
    return {key: st.mean(row[key] for row in rows) for key in rows[0]}


def describe(v: list[float]) -> Row:
    """Summarise the per-run values and their leave-one-run-out means."""
    result = dict(values=v, mean=st.mean(v), median=st.median(v))
    result["leave_one_out"] = [st.mean(v[:i] + v[i + 1 :]) for i in range(len(v))]

    signs = [preference(x) for x in v]
    result.update(lower_full=signs.count(-1), lower_other=signs.count(1))
    result["unresolved"] = signs.count(0)
    return result


def _state_rows(
    rows: list[Row],
) -> tuple[list[Row], list[Row], set[tuple[int, int, str]]]:
    """Form per-batch contrasts and collapse transfer batches within each state."""
    data = _index(rows)

    states: list[Row] = []
    batches: list[Row] = []
    rejected: set[tuple[int, int, str]] = set()

    for seed, step in itertools.product(SEEDS, STEPS):
        a = data[seed, step, "A"]
        if any(a["accepted"][key] and a[key] > a["base"] for key in GATED):
            raise ValueError("Accepted candidate increases cross-entropy on A")

        for suffix, pair in _arms(a["shorter"]).items():
            if not any(a["accepted"][key] for key in pair):
                rejected.add((seed, step, suffix))

        contrasts = [_contrast(data[seed, step, name], a) for name in BATCHES]
        for name, contrast in zip(BATCHES, contrasts, strict=True):
            batches.append(dict(seed=seed, step=step, batch=name, **contrast))

        state = {"A_" + key: value for key, value in contrasts[0].items()}
        transfer = _average(contrasts[1:])
        state.update({"B_" + key: value for key, value in transfer.items()})
        state["gap"] = state["B_D"] - state["A_D"]
        states.append(dict(seed=seed, step=step, **state))

    return states, batches, rejected


def _per_seed(states: list[Row], columns: list[str]) -> Row:
    """Weight checkpoints equally within a run before summarising across runs."""
    by_seed = []
    for seed in SEEDS:
        selected = [r for r in states if r["seed"] == seed]
        by_seed.append(_average([{k: r[k] for k in columns} for r in selected]))

    return {key: describe([row[key] for row in by_seed]) for key in columns}


def _switch_counts(states: list[Row], rejected: set[tuple[int, int, str]]) -> Row:
    """Compare each matched-radius preference with the native preference."""
    counts = {}
    comparisons = itertools.product(("A", "B"), ("raw", "applied"), ("", "_r", "_R"))

    for batch, kind, suffix in comparisons:
        key = batch + "_" + kind
        pairs = []

        for row in states:
            identity = row["seed"], row["step"], suffix
            fallback = kind == "applied" and identity in rejected
            pairs.append((row[key], row[key + suffix], fallback))

        counts[key + suffix] = switches(pairs)

    return counts


def analyse(rows: list[Row]) -> Row:
    """Report early and late summaries separately and count all preference changes."""
    states, batches, rejected = _state_rows(rows)
    result: Row = dict(states=states, batches=batches, switches={}, band=BAND)
    columns = [key for key in states[0] if key not in ("seed", "step")]

    for group, steps in [("early", STEPS[:2]), ("late", STEPS[2:]), ("all", STEPS)]:
        subset = [row for row in states if row["step"] in steps]

        if group != "all":
            result[group] = _per_seed(subset, columns)

        result["switches"][group] = _switch_counts(subset, rejected)

    return result


def read_csv(path: Path) -> list[Row]:
    """Read a scalar export, allowing a UTF-8 byte order mark."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _compare_rows(summary: Path, file: str, computed: list[Row]) -> None:
    """Compare a table with all rows of the independent reference calculation."""
    saved = read_csv(summary / (file + ".csv"))
    for index, (row, actual) in enumerate(zip(saved, computed, strict=True), start=1):
        if set(row) != set(actual) or any(str(v) != row[k] for k, v in actual.items()):
            raise ValueError(f"Reference mismatch: {file} row {index}")


def check_reference(folder: Path) -> Row:
    """Check saved summaries against the independent calculation and its input digest."""
    summary = folder / "summary"
    primary = folder / "primary.csv"
    result = analyse(read_csv(primary))
    seeds = []

    for i, seed in enumerate(SEEDS):
        values = {key: row["values"][i] for key, row in result["early"].items()}
        seeds.append(dict(seed=seed, **values))

    _compare_rows(summary, "per_batch", result["batches"])
    _compare_rows(summary, "per_state", result["states"])
    _compare_rows(summary, "per_seed", seeds)

    stats = json.loads((summary / "summary.json").read_bytes())
    early = result["early"]["B_D"]
    expected = stats["D_B"]
    if early["leave_one_out"] != list(expected["leave_one_out_means"].values()):
        raise ValueError("Leave-one-run-out means differ from the reference")

    if any(early[key] != expected[key] for key in ("mean", "median")):
        raise ValueError("Primary aggregation differs from the reference")

    if hashlib.sha256(primary.read_bytes()).hexdigest() != stats["input_sha256"]:
        raise ValueError("Primary table checksum differs from the reference")

    return result
