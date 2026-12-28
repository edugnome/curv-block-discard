"""Read paired stage and layer observations and verify their pooled components."""

from __future__ import annotations

import json
import math
import re
import tarfile

# isort: split

from collections.abc import Iterator
from pathlib import Path

from off_block_hessian.experiments.crossing import verify

from .article import Record
from .crossing import _ROSTER, _number, group_count

_PAIRS = range(30)
_STREAMS = {(s["cell"], s["replicate"], s["partition"]): s for s in verify.streams()}


def _check_pair_identity(pair: Record, cell: str, index: int) -> None:
    """Match the pair and both random streams to the registered measurement slot."""
    if not isinstance(pair, dict) or type(pair.get("replicate")) is not int:
        raise ValueError("invalid paired observation identity")
    if pair.get("cell") != cell or pair["replicate"] != index:
        raise ValueError(f"crossing identity mismatch for {cell}, replicate {index}")

    for partition in ("stage", "layer"):
        key = cell, index, partition
        component = pair.get(partition)
        if not isinstance(component, dict):
            raise ValueError("invalid paired component")

        identity = tuple(component.get(k) for k in ("cell", "replicate", "partition"))
        if identity != key or type(component["replicate"]) is not int:
            raise ValueError("invalid paired component")

        stream = component.get("stream")
        if not isinstance(stream, dict) or stream != _STREAMS.get(key):
            raise ValueError(f"incorrect probe stream for {key}")
        if type(stream["seed"]) is not int or type(stream["replicate"]) is not int:
            raise ValueError(f"invalid probe stream for {key}")


def crossing_pairs(archive: Path) -> Iterator[Record]:
    """Verify paired observations and their random streams directly from archive members."""
    pattern = re.compile(
        r"crossing/(s(42|43|44)-(resnet18|plain_resnet18)-(B0|B1))/pair-(\d{2})\.json"
    )

    seen = set()
    rows = []
    with tarfile.open(archive, "r:gz") as source:
        for member in sorted(source.getmembers(), key=lambda item: item.name):
            match = pattern.fullmatch(member.name)

            if match is None:
                continue
            cell, seed, model, batch, index = match.groups()
            identity = (cell, int(index))

            if identity in seen:
                raise ValueError(f"duplicate crossing pair: {identity}")
            if not member.isfile() or int(index) not in _PAIRS:
                raise ValueError(f"invalid crossing member: {member.name}")
            seen.add(identity)

            stream = source.extractfile(member)
            if stream is None:
                raise ValueError(f"missing crossing member: {member.name}")
            with stream:
                observation = json.load(stream)

            _check_pair_identity(observation, cell, int(index))
            rows.append(
                {
                    "bundle": "exp8_crossing_check",

                    "cell": cell,
                    "seed": int(seed),
                    "model": model,

                    "batch": batch,
                    "index": int(index),
                    "observation": observation,
                }
            )

    if len(seen) != len(_ROSTER) * len(_PAIRS):
        raise ValueError(f"360 complete crossing pairs required, got {len(seen)}")
    yield from rows


def _check_groups(component: Record, count: int) -> None:
    """Check block sizes, parameter membership and squared Frobenius norms."""
    groups = component["groups"]
    diag = component["diag_sq"]
    names = {group["name"] for group in groups}

    if len(groups) != count or len(diag) != count or len(names) != count:
        raise ValueError("invalid paired component")

    norms = component["diag_frob_returned"]
    if set(norms) != names:
        raise ValueError("inconsistent paired component values")

    for group, value in zip(groups, diag, strict=True):
        if type(group["size"]) is not int or group["size"] <= 0:
            raise ValueError("invalid paired component")
        if not isinstance(group["parameters"], list) or not group["parameters"]:
            raise ValueError("inconsistent paired component values")

        norm = norms[group["name"]]
        if not _number(value) or value < 0:
            raise ValueError("invalid paired component")
        if not _number(norm) or norm < 0:
            raise ValueError("inconsistent paired component values")

        if not math.isclose(norm**2, value, rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError("inconsistent paired component values")


def _check_component(row: Record, partition: str) -> None:
    """Check the probe budget, group norms and off-block fraction."""
    component = row["observation"][partition]

    if component["schema"] != 1 or component["n_probes"] != 100:
        raise ValueError("invalid paired component")
    _check_groups(component, group_count(partition, row["model"]))

    full = component["full_sq"]
    if not _number(full) or full <= 0:
        raise ValueError("invalid paired component")

    phi = component["phi_returned"]
    expected = 1 - math.fsum(component["diag_sq"]) / full
    if not _number(phi) or not math.isclose(phi, expected, rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("inconsistent paired component values")


def _public_pair(row: Record) -> tuple[str, int]:
    """Match the row identity to both partitions of its observation."""
    if row.pop("format") != "curv-scientific-crossing-pair-v1":
        raise ValueError("invalid public crossing format")

    cell, index = row["cell"], row["index"]
    if type(index) is not int or row["bundle"] != "exp8_crossing_check":
        raise ValueError("invalid public crossing identity")
    if cell != f"s{row['seed']}-{row['model']}-{row['batch']}":
        raise ValueError("invalid public crossing identity")

    pair = row["observation"]
    _check_pair_identity(pair, cell, index)
    if pair["schema"] != 1:
        raise ValueError("invalid paired observation schema")

    for partition in ("stage", "layer"):
        _check_component(row, partition)
    return cell, index


def public_crossing_pairs(path: Path) -> Iterator[Record]:
    """Read and validate a complete public paired-component cohort."""
    remaining = {(cell, index) for cell, *_ in _ROSTER for index in _PAIRS}
    rows = []

    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                identity = _public_pair(row)

                if identity not in remaining:
                    raise ValueError("invalid public crossing identity")

                remaining.remove(identity)
                rows.append(row)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid public crossing records") from exc

    if remaining:
        raise ValueError("incomplete public crossing cohort")
    yield from rows


def _pool(components: list[Record], pooled: Record) -> None:
    """Compare float64 means before forming ratios, which hide common rescaling."""
    import numpy as np

    from off_block_hessian.experiments.crossing.analysis import _arrays

    diagonal, full = _arrays(components)
    actual_diagonal: list[float] = np.asarray(
        np.mean(diagonal, axis=0, dtype=np.float64)
    ).tolist()
    actual_full = float(np.mean(full, dtype=np.float64))

    expected_diagonal = pooled["diag_sq"]
    if len(actual_diagonal) != len(expected_diagonal):
        raise ValueError("paired components disagree with reporting pools")

    pairs = zip(actual_diagonal, expected_diagonal, strict=True)
    if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in pairs):
        raise ValueError("paired components disagree with reporting pools")
    if not math.isclose(actual_full, pooled["full_sq"], rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("paired components disagree with reporting pools")


def reconcile_crossing_pairs(
    rows: list[Record], bundle: Record
) -> None:
    """Reconcile paired squared components with each reporting cell's pools."""
    cells = bundle["source_analysis"]["analysis"]["cells"]
    grouped: dict[str, dict[int, Record]] = {cell["id"]: {} for cell in cells}

    try:
        for row in rows:
            cell, index = row["cell"], row["index"]
            valid = type(index) is int and index in _PAIRS

            if not valid or cell not in grouped or index in grouped[cell]:
                raise ValueError("invalid paired cohort identity")
            pair = row["observation"]
            _check_pair_identity(pair, cell, index)
            grouped[cell][index] = pair

        for cell in cells:
            pairs = grouped[cell["id"]]
            if set(pairs) != set(_PAIRS):
                raise ValueError("incomplete paired cohort")

            for partition in ("stage", "layer"):
                components = [pairs[index][partition] for index in _PAIRS]
                _pool(components, cell["pooled_components"][partition])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid paired component records") from exc
