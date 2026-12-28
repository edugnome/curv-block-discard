"""Check saved residual factors and compare their geometry with the native screen.

This diagnostic reads the original FP32 projection test and computes a separate
FP64 comparison using only the saved tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from off_block_hessian.experiments import pilot_geometry
from off_block_hessian.experiments.pilot_geometry import ROSTER, Case, validate_roster

from . import residual_candidates
from .article import Record
from .integrity import checksum as sha256
from .integrity import sha

if TYPE_CHECKING:
    import torch

    from off_block_hessian.corrections.overlay import OverlaySubspace

_SOURCE_FIELDS = ("capture_sha256", "current_source_sha256")
_FACTOR_FIELDS = ("seeds", "registration_sha256", *_SOURCE_FIELDS)


def _check_fields(record: Record, expected: Record, label: str) -> None:
    """Locate the first discrepancy between a record and its measurement identity."""
    for key, value in expected.items():
        if key not in record or record[key] != value:
            actual = record.get(key)
            raise ValueError(f"{label}: expected {key}={value!r}, got {actual!r}")


def _check_artifact(artifact: Record, case: Case, digest: str) -> None:
    """Bind the digest to the file name and the registered draw before tensor loading."""
    seed, step, draw = case
    name = f"factored_{draw}.pt"
    identity = dict(measurement_schema=2, seed=seed, step=step, drawset=draw)
    identity.update(filename=name, sha256=digest)

    _check_fields(artifact, identity, f"Factor {case}")
    for key in _FACTOR_FIELDS:
        if not artifact.get(key):
            raise ValueError(f"Factor {case}: missing {key}")


def validate_identity(
    factor: Record, artifact: Record, seed: int, step: int, draw: str, digest: str
) -> None:
    """Check the factor payload against its result entry and the actual file digest."""

    case = seed, step, draw
    _check_artifact(artifact, case, digest)
    keys = ("measurement_schema", "seed", "step", "drawset", *_FACTOR_FIELDS)
    expected = {key: artifact[key] for key in keys}
    _check_fields(factor, expected, f"Factor payload {case}")


def load_factor(path: Path, artifact: Record, case: Case) -> Record:
    """Verify one factor file against its manifest, then load its tensors on the CPU."""
    import torch

    if path.name != artifact.get("filename"):
        raise ValueError(f"Factor {case}: unexpected file name {path.name}")

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _check_artifact(artifact, case, digest)
        stream.seek(0)
        factor = torch.load(stream, map_location="cpu", weights_only=True)

    if not isinstance(factor, dict) or not isinstance(factor.get("subspace"), dict):
        raise ValueError(f"Factor {case}: missing subspace")
    validate_identity(factor, artifact, *case, digest)
    return factor


def to_space(data: Record, device: torch.device | None = None) -> OverlaySubspace:
    """Reconstruct the sparse basis at its stored precision."""
    from off_block_hessian.corrections.overlay import OverlaySubspace

    def tensor(value: torch.Tensor) -> torch.Tensor:
        """Leave tensors in place unless a target device was requested."""
        return value if device is None else value.to(device)

    columns = tuple(
        (slice(block["start"], block["stop"]), tensor(block["values"]))
        for block in data["columns"]
    )
    pairs = tuple(map(tuple, data.get("pairs", ())))

    transform = tensor(data["transform"])
    values = tensor(data["eigenvalues"])
    vectors = tensor(data["eigenvectors"])
    return OverlaySubspace(pairs, columns, transform, data["dim"], values, vectors)


def analyze_subspace(subspace: Record) -> Record:
    """Check one basis and compute the represented maps independently of the pilot."""
    import torch

    from off_block_hessian.corrections.subspace import represented_geometry

    space = to_space(subspace)
    if type(space.dim) is not int or space.dim <= 0 or not space.columns:
        raise ValueError("invalid column dimension")

    for rows, block in space.columns:
        if type(rows.start) is not int or type(rows.stop) is not int:
            raise ValueError(f"invalid column block: {rows}")
        if not torch.isfinite(block).all():
            raise ValueError(f"column values must be finite: {rows}")

    factors = space.transform, space.eigenvalues, space.eigenvectors
    if not all(torch.isfinite(x).all() for x in factors):
        raise ValueError("eigenfactors and transform must be finite")
    return represented_geometry(space)


def _read_state(state: Path) -> tuple[Record, Record]:
    """Match a completed final measurement to its status and registration."""
    result_bytes = (state / "results.json").read_bytes()
    status_bytes = (state / "status.json").read_bytes()
    result = json.loads(result_bytes)
    status = json.loads(status_bytes)

    expected = dict(measurement_schema=2, phase="final", status="complete")
    _check_fields(result, expected, state.name)
    _check_fields(status, {"status": "complete"}, state.name)
    if state.name != f"seed_{result['seed']}_step_{result['step']:06d}":
        raise ValueError(f"{state.name}: inconsistent seed or step")

    draws = result["drawsets"]
    if set(draws) != set(pilot_geometry.DRAWS):
        raise ValueError(f"{state.name}: unexpected draws {sorted(draws)}")

    identity = status["measurement_identity"]
    keys = ("seed", "step", "measurement_schema", *_SOURCE_FIELDS)
    _check_fields(identity, {key: result[key] for key in keys}, state.name)
    registration = {"sha256": result["registration"]["sha256"]}
    _check_fields(identity["registration"], registration, state.name)

    hashes = dict(result_sha256=sha(result_bytes), status_sha256=sha(status_bytes))
    return result, hashes


def _draw_row(state: Path, result: Record, draw: str) -> Record:
    """Join an unchanged FP32 screen with measurements from the matching factors."""
    seed, step = result["seed"], result["step"]
    case = seed, step, draw
    record = result["drawsets"][draw]
    artifact = record["factored_geometry"]

    row: Record = dict(seed=seed, step=step, drawset=draw)
    _check_fields(record, dict(row, seeds=artifact["seeds"]), f"Draw {case}")
    expected = {key: result[key] for key in _SOURCE_FIELDS}
    expected["registration_sha256"] = result["registration"]["sha256"]
    _check_fields(artifact, expected, f"Draw {case}")

    path = state / f"factored_{draw}.pt"
    factor = load_factor(path, artifact, case)
    row["factor_sha256"] = artifact["sha256"]
    coverage = record["coverage"]

    row["native_screen"] = {
        "status": coverage["status"],
        "max_entry_error": coverage["orthonormality_error"],
        "eta_action": coverage["eta_action"],
    }

    try:
        row["represented_factor"] = analyze_subspace(factor["subspace"])
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Factor {case}: {exc}") from exc
    return row


def build_results(run_root: Path) -> Record:
    """Check the pilot states and report both constructions in checkpoint order."""
    states = sorted(p for p in run_root.glob("seed_*_step_*") if p.is_dir())
    expected = {f"seed_{s}_step_{t:06d}" for s, t, _ in ROSTER}
    actual = {p.name for p in states}

    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise ValueError(f"Pilot states: missing {missing}, unexpected {extra}")

    rows = []
    for state in states:
        result, hashes = _read_state(state)
        for draw in pilot_geometry.DRAWS:
            rows.append({**_draw_row(state, result, draw), **hashes})

    validate_roster([(r["seed"], r["step"], r["drawset"]) for r in rows])
    description = (
        "The native screen uses the recorded FP32 projection and lift. The FP64 "
        "The Gram matrix and map difference quantify the geometry of the saved factors."
    )

    from off_block_hessian.corrections import subspace

    script = Path(__file__)
    output: Record = dict(schema=1, interpretation=description, rows=rows)
    output["diagnostic_script"] = f"{script.parent.name}/{script.name}"
    output["diagnostic_script_sha256"] = sha256(script)

    sources = {}
    for module in (subspace, pilot_geometry, residual_candidates):
        if not module.__file__:
            raise ValueError(f"Missing diagnostic source for {module.__name__}")
        sources[module.__name__] = sha256(Path(module.__file__))

    output["diagnostic_sources"] = sources
    return output


def main(argv: list[str] | None = None) -> int:
    """Write a new JSON diagnostic for a complete set of pilot measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    results = build_results(args.run_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
