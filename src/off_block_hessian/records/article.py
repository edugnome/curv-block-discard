"""Read checkpoint measurements and training summaries from the article data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

State = tuple[str, int, int]
Record = dict[str, Any]
States = dict[State, Record]


def write_rows(path: Path, rows: list[Record]) -> None:
    """Create a table in the order of its first row's fields."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def record_bytes(record: Record) -> bytes:
    """Restore the original indentation and key order for comparison with a receipt."""
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def _data_path(root: Path, member: str) -> Path:
    """Resolve one relative file under the study's data directory."""
    base = root.resolve() / "data"
    path = base / member

    if Path(member).is_absolute() or path.resolve() != path or not path.is_relative_to(base):
        raise ValueError(f"Invalid data path: {member}")
    return path


def read_data(root: Path, member: str) -> bytes:
    """Return the original bytes of a study table or measurement receipt."""
    return _data_path(root, member).read_bytes()


def json_rows(root: Path, member: str) -> list[Record]:
    """Read a JSON Lines observation table in its original row order."""
    with _data_path(root, member).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_study(root: Path, name: str) -> Record:
    """Return the per-run measurements for a named training or diagnostic study."""
    path = _data_path(root, f"reporting/{name}/results.json")
    data = json.loads(path.read_bytes())

    if not isinstance(data, dict):
        raise ValueError(f"Expected a study object in {path.name}")
    return data


def _states(root: Path, member: str, field: str | None = None) -> States:
    """Index one record per architecture, dataset, seed and pre-update step."""
    states: States = {}

    for row in json_rows(root, member):
        cell, seed, step = row["key"]
        if not isinstance(cell, str) or type(seed) is not int or type(step) is not int:
            raise ValueError(f"Invalid checkpoint key in {member}")

        key = cell, seed, step
        if key in states:
            raise ValueError(f"Duplicate checkpoint in {member}: {key}")
        states[key] = row[field] if field else row

    if not states:
        raise ValueError(f"Empty checkpoint table: {member}")
    return states


def paired_states(root: Path, draw: str, *, reduced: bool = False) -> States:
    """Read losses or signed reduced systems for the primary or repeated draw."""
    if draw not in ("P", "S"):
        raise ValueError(f"Expected P or S, got {draw!r}")

    if reduced:
        return _states(root, f"directions/reduced/{draw}.jsonl", "system")
    return _states(root, f"directions/{draw}.jsonl")


def mass_states(root: Path) -> States:
    """Read the mass-ranked proposals evaluated on the construction minibatch."""
    states = _states(root, "directions/M.jsonl", "a")

    for key, record in states.items():
        observed = record["cell"], record["seed"], record["step"]
        if observed != key or record["phase"] != "A":
            raise ValueError(f"Invalid mass-ranked record at {key}")

    return states
