"""Bind paired measurements to immutable primary inputs and complete A trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from off_block_hessian.analysis.direction_pairs import CELLS as REPLICATIONS
from off_block_hessian.analysis.direction_pairs import label
from off_block_hessian.analysis.directions import SEEDS, STEPS
from off_block_hessian.experiments.config import ORIGINAL_DIRECTION
from off_block_hessian.experiments.direction import records, require

CELLS = (ORIGINAL_DIRECTION.name, *REPLICATIONS)
KEYS = tuple(product(CELLS, SEEDS, STEPS))

# Digest of the per-profile file checksums in the original primary inventory.
PRIMARY_SHA256 = "b05a7a99b76ec2925d32c1b51742fc7cec965339b16acdb76f806b9fb3275244"


def utc() -> str:
    """Use a common clock for construction, the A barrier and transfer."""
    return datetime.now(UTC).isoformat()


def commit(path: Path, row: dict) -> None:
    """Publish a checksummed phase receipt at a new path."""
    records.atomic_json(path, {"sha256": records.digest(row), "record": row})


def verified(path: Path) -> dict:
    """Reject incomplete or altered phase records before resuming."""
    box = records.read(path)
    record = box.get("record")
    valid = isinstance(record, dict) and records.digest(record) == box.get("sha256")
    require(valid, f"Invalid phase: {path}")

    return box["record"]


def check_file(root: Path, name: str, expected: str) -> None:
    """Follow only local, unambiguous paths below the declared snapshot root."""
    path = root / name
    safe = path.is_relative_to(root) and path.resolve() == path.absolute()
    require(safe and path.is_file() and records.sha(path) == expected, f"Input changed: {path}")


def check_tensor(root: Path, item: dict) -> None:
    """Verify the tensor file's path, size and streaming checksum."""
    name = item["name"]
    require(Path(name).name == name, f"Invalid tensor filename: {name}")
    check_file(root, name, item["sha256"])
    require((root / name).stat().st_size == item["bytes"], f"Tensor size changed: {name}")


def _primary_files(root: Path, cell: str) -> dict[str, str]:
    """Index all phase and capture receipts before parsing any of them."""
    paths = ["inventory.json", "freeze/manifest.json"]
    if cell != ORIGINAL_DIRECTION.name:
        paths.append("design.json")

    paths.extend(f"E4/{name}" for name in ("primary.csv", "trials.jsonl", "verified.json"))
    phases = [f"{t}-{phase}" for t in STEPS for phase in ("A", "B")]
    names = ["capture", "device", "A", "B", *phases]
    paths.extend(f"E4/seed_{s}/{k}.json" for s in SEEDS for k in names)

    for name in paths:
        path = root / name
        require(path.resolve() == path.absolute(), f"Unsafe primary input: {path}")
    return {name: records.sha(root / name) for name in paths}


def primary_identity(runs: Path) -> str:
    """Compute the digest to pin after completing a fresh primary series."""
    return records.digest({cell: _primary_files(runs / cell, cell) for cell in CELLS})


@dataclass(frozen=True)
class Trajectory:
    """Three paired constructions whose factors must be fixed before any B loss."""

    out: Path
    cell: str
    seed: int
    freeze: str

    @property
    def folder(self) -> Path:
        """Keep phase receipts together for one architecture, dataset and seed."""
        return self.out / "jobs" / self.cell / str(self.seed)

    def key(self, step: int) -> str:
        """Identify a checkpoint independently of the probe draw."""
        return label(self.cell, self.seed, step)

    def heavy(self, step: int) -> Path:
        """Store full tensors separately from the distributable scalar records."""
        return self.out / "private" / self.cell / str(self.seed) / str(step)

    def small(self, step: int) -> Path:
        """Locate the signed reduced system for the sensitivity draw."""
        return self.out / "reduced/S" / f"{self.key(step)}.json"

    def phase(self, step: int, name: str) -> Path:
        """Locate one construction, readback or transfer receipt."""
        return self.folder / f"{step}-{name}.json"

    def load(self, step: int, phase: str) -> dict:
        """Disallow moving a completed phase to another key, draw or run."""
        record = verified(self.phase(step, phase))
        expected = self.key(step), self.seed, step, phase, self.freeze
        fields = ("key", "seed", "step", "phase", "freeze")
        require(tuple(record[k] for k in fields) == expected, f"Wrong phase: {expected}")

        allowed = {"PASS", "DEGENERATE"} if phase == "A" else {"PASS"}
        require(record["qc"] in allowed, f"Unfinished phase: {expected}")
        return record

    def mark_ready(self, step: int, cost: dict) -> None:
        """Bind the CPU reduction to the verified A bytes, even after a restart."""
        a = self.load(step, "A")
        small = records.sha(self.small(step)) if a["qc"] == "PASS" else None
        marker = dict(A=records.sha(self.phase(step, "A")), small=small, cost_with_readback=cost)
        commit(self.phase(step, "ready"), marker)

    def ready(self, step: int) -> dict:
        """Re-authenticate the receipt, reduced system and full correction tensors."""
        a = self.load(step, "A")
        marker = verified(self.phase(step, "ready"))
        require(marker["A"] == records.sha(self.phase(step, "A")), f"Changed A: {self.key(step)}")

        if a["qc"] == "PASS":
            check_tensor(self.heavy(step), a["factors"])
            actual = records.sha(self.small(step))
            require(marker["small"] == actual, f"Changed reduction: {self.key(step)}")
            return a

        empty = marker["small"] is None and "factors" not in a
        require(empty and bool(a.get("reason")), f"Invalid degenerate draw: {self.key(step)}")

        return a

    def barrier(self, *, create: bool = False) -> str:
        """Only a complete, ordered set of verified A files can authorise transfer."""
        files = []
        for step in STEPS:
            a = self.ready(step)
            marker = verified(self.phase(step, "ready"))

            factor = a.get("factors", {}).get("sha256")
            files.append(dict(step=step, A=marker["A"], factors=factor, small=marker["small"]))

        path = self.folder / "A.json"
        if create and not path.exists():
            require(not any(self.folder.glob("*-B.json")), f"Transfer predates A: {path}")
            commit(path, dict(freeze=self.freeze, files=files, utc=utc()))

        lock = verified(path)
        matches = lock["freeze"] == self.freeze and lock["files"] == files
        require(matches, f"Changed A barrier: {path}")
        return records.sha(path)
