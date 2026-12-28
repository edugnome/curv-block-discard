"""Compute projected action from a separate download of observations and systems."""

import json
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from off_block_hessian.analysis.comparisons import projection_fraction
from off_block_hessian.analysis.direction_matrix import short_pair
from off_block_hessian.analysis.quadratic import Scores
from off_block_hessian.analysis.sensitivity_models import reconstruct
from off_block_hessian.analysis.transfer_mass import _coverage, capture_bounds

# isort: split

from off_block_hessian.records.article import Record, write_rows
from off_block_hessian.records.integrity import require

from .article import destination
from .measurement_tables import scores


def check_members(archive: ZipFile) -> None:
    """Reject ambiguous paths and unexpectedly large measurement packages."""
    names = archive.namelist()
    if len(set(names)) != len(names):
        raise ValueError("Duplicate measurement archive member")

    if sum(info.file_size for info in archive.infolist()) > 128 * 1024**2:
        raise ValueError("Measurement archive exceeds 128 MiB uncompressed")

    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"Invalid measurement path: {name}")

        if path.as_posix() != name.rstrip("/"):
            raise ValueError(f"Ambiguous measurement path: {name}")


def projection(data: Record, a: Record) -> Record:
    """Use the realised Gram matrix and also return the original spectral bounds."""
    coverage, control = _coverage(a), a["control"]
    norm_sq = coverage["denominator"]
    eta = projection_fraction(data["G"], data["projections"]["off"], norm_sq)

    ratio = coverage["numerator"] / norm_sq
    lo, hi = capture_bounds(ratio, control["min_eig"], control["max_eig"])

    return dict(capture_fraction=eta, lower=lo, upper=hi)


def comparison(key: Record, primary: float, mass: Record) -> Record:
    """Preserve interval overlap even if the computed fractions differ in low bits."""
    lo, hi = mass["lower"], mass["upper"]
    value = mass["capture_fraction"]
    bounds = "higher" if lo > primary else "lower" if hi < primary else "overlap"
    relation = "higher" if value > primary else "lower" if value < primary else "equal"

    row = dict(key, primary=primary, mass_lower=lo, mass_upper=hi)
    row.update(bounds_classification=bounds, mass_direct=value)
    return dict(row, difference=value - primary, direct_comparison=relation)


def _contrasts(key: Record, a: Record, changes: dict[str, Scores]) -> Iterator[Record]:
    """Compare signs at M's own shorter radius using its measured coefficients."""
    left, right = short_pair(a)
    for i, field in enumerate(("model", "undamped")):
        direct = a["models"][left][field] - a["models"][right][field]
        reduced = changes[left][i] - changes[right][i]

        row = dict(key, model=field, left=left, right=right)
        yield dict(row, direct=direct, reduced=reduced, absolute_error=abs(direct - reduced))


def _score_error(a: Record, changes: dict[str, Scores]) -> float:
    """Measure errors in the four screened model changes relative to the base."""
    rows = {r["candidate"]: r for r in scores({}, a["models"])}
    errors = []

    for name in a["gates"]:
        for field, change in zip(("m", "q"), changes[name], strict=True):
            errors.append(abs(change - (rows[name][field] - rows["base"][field])))

    return max(errors)


def _systems(folder: Path) -> Iterator[tuple[Record, str, Record, Record]]:
    """Read like-named records in checkpoint order, with P before M at each key."""
    with ZipFile(folder / "observations.zip") as obs, ZipFile(folder / "reduced-systems.zip") as systems:
        check_members(obs)
        check_members(systems)

        names = set(obs.namelist())
        require(names == set(systems.namelist()) and bool(names), "Different system keys")

        for name in sorted(names, key=lambda n: (n[2:], "PSM".index(n[0]))):
            draw, stem = name.split("/")
            cell, seed, step = stem.removesuffix(".json").rsplit("_", 2)
            key = dict(cell=cell, seed=int(seed), step=int(step))
            a = json.loads(obs.read(name))["a"]

            require(draw in ("P", "S", "M") and stem.endswith(".json"), "Unknown system")
            require((a["seed"], a["step"]) == (int(seed), int(step)), "Wrong observation")
            require(a.get("cell", cell) == cell, "Different configuration")

            system = json.loads(systems.read(name))
            require(system["scales"] == a["scales"], "Mismatched correction lengths")
            require(system["mu"] == a["spectrum"], "Mismatched reduced spectrum")
            yield key, draw, a, system


def export(folder: Path, output: Path) -> None:
    """Recreate the direct projection, its bounds and the signed M contrasts."""
    projected, pairs = [], []
    contrasts: list[Record] = []
    primary = {}

    for key, draw, a, data in _systems(folder):
        values = projection(data, a)
        changes = reconstruct(data)

        row = dict(key, draw=draw, **values, rank=len(data["s"]))
        row["system_source"] = "extracted from archived factors" if draw == "M" else "original reduced system"
        row["max_score_error"] = _score_error(a, changes)
        eta = values["capture_fraction"]
        row["outside_bound"] = max(values["lower"] - eta, eta - values["upper"], 0.0)

        projected.append(row)
        state = tuple(key.values())
        if draw == "P":
            primary[state] = eta

        if draw == "M":
            pairs.append(comparison(key, primary[state], values))
            contrasts.extend(_contrasts(key, a, changes))

    with destination(folder, output) as target:
        write_rows(target / "projected-action.csv", projected)
        if pairs:
            write_rows(target / "mass-capture.csv", pairs)
            write_rows(target / "mass-contrast-check.csv", contrasts)
