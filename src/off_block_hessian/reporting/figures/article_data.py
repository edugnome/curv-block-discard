"""Coordinates for the checkpoint comparisons and partition intervals."""

import math
from collections.abc import Iterable
from itertools import product
from pathlib import Path
from statistics import mean

from off_block_hessian.analysis import transfer
from off_block_hessian.analysis.directions import SEEDS, STEPS
from off_block_hessian.analysis.profiles_crossing import crossing
from off_block_hessian.records.article import Record, paired_states

Row = tuple[object, ...]
Values = tuple[float, ...]
CONFIGURATIONS = ("resnet50-cars", "resnet50-cub", "resnet18-cars", "resnet18-cub")
EXAMPLE = ("resnet18-cub", 105, 20)


def table(path: Path, columns: str, rows: Iterable[Row]) -> None:
    """Write space-delimited PGFPlots data with the original column order."""
    with path.open("w", encoding="ascii", newline="") as stream:
        stream.write(columns + "\n")
        for row in rows:
            stream.write(" ".join(map(str, row)) + "\n")


def axis(value: float) -> float:
    """Evaluate asinh with the rounding used for the printed coordinates."""
    x = abs(value)
    radius = math.sqrt(1 + x * x)

    # Rationalise the small difference sqrt(1 + x²) - 1 near the origin.
    if x <= 2:
        y = math.log1p(x + x * x / (1 + radius))
    else:
        y = math.log(2 * x + 1 / (x + radius))
    return math.copysign(y, value)


def native(state: transfer.Checkpoint) -> Values:
    """Compare A with the mean difference on B, first as proposed and then at F."""
    values = []
    for pair in (transfer.PROPOSED, transfer.MATCHED["full"]):
        values.append(transfer.difference(state.a.loss, pair))
        values.append(mean(transfer.difference(b, pair) for b in state.batches))

    return tuple(values)


def controls(state: transfer.Checkpoint) -> Values:
    """Order matched contrasts by radius, then compare both controls at F."""
    loss = state.a.loss
    at_f = transfer.difference(loss, transfer.MATCHED["full"])
    at_h = transfer.difference(loss, transfer.MATCHED["rest"])

    radii = (at_f, at_h) if state.a.pair == transfer.MATCHED["full"] else (at_h, at_f)
    return *radii, at_f, loss["full"] - loss["ctrl_U"]


def _marker(state: transfer.Checkpoint) -> str:
    """Subdivide original gains on A by the two matched-length preferences."""
    loss = state.a.loss
    if transfer.winner(transfer.difference(loss)) != "full":
        return "other"

    choice = transfer.matched_winner(loss)
    if choice == "unresolved":
        raise ValueError(f"Unresolved matched comparison at {state.key}")
    return "mixed" if choice == "split" else choice


def _annotation(path: Path, point: Values) -> None:
    """Position both arrows at the same checkpoint in the two panels."""
    names = ("X", "Y", "XF", "YF")
    with path.open("w", encoding="ascii") as stream:
        for name, value in zip(names, point, strict=True):
            stream.write(f"\\def\\Example{name}{{{value:.12g}}}\n")


def export_checkpoints(root: Path, data: Path) -> None:
    """Write raw CE differences alongside the two asinh coordinate scales."""
    states = transfer.checkpoints(paired_states(root, "P"))
    expected = set(product(CONFIGURATIONS, SEEDS, STEPS))
    if discrepancy := expected ^ states.keys():
        raise ValueError(f"Unexpected or missing P checkpoints: {sorted(discrepancy)}")

    groups = ("other", "full", "remainder", "mixed")
    markers: dict[str, list[Row]] = {group: [] for group in groups}
    by_cell: dict[str, list[Row]] = {cell: [] for cell in CONFIGURATIONS}

    for key, state in states.items():
        raw = native(state)
        point = tuple(axis(v / 0.045) for v in raw)

        markers[_marker(state)].append((*key, *raw, *point))
        if key == EXAMPLE:
            _annotation(data / "example.tex", point)

        cell, seed, step = key
        gaps = controls(state)
        by_cell[cell].append((seed, step, *gaps, *(axis(v / 0.02) for v in gaps)))

    columns = "cell seed step rawA rawB rawAF rawBF x y xF yF"
    for group, rows in markers.items():
        table(data / f"native-{group}.dat", columns, rows)

    for cell, rows in by_cell.items():
        table(
            data / f"controls-{cell}.dat", "seed step rawr rawR rawF rawD r R F D", rows
        )


def interval(observation: Record, partition: str) -> Values:
    """Convert simultaneous limits on the partition statistic to bar lengths."""
    value = observation["partitions"][partition]["S"]["estimate"]
    low, high = observation["screen_95"][f"S_{partition}"]

    if not (math.isfinite(low) and low <= value <= high and math.isfinite(high)):
        raise ValueError(f"Invalid {partition} interval for {observation.get('id')}")
    return value, low, high, value - low, high - value


def export_crossing(root: Path, data: Path) -> None:
    """Align stage and layer intervals with the labelled seed and batch ticks."""
    models = ("resnet18", "plain_resnet18")
    ticks = list(product((42, 43, 44), ("B0", "B1")))
    cells = crossing(root)["cells"]
    observations = {(c["model"], c["seed"], c["batch"]): c for c in cells}

    offsets = (("stage", -0.14), ("layer", 0.14))

    for model, (partition, offset) in product(models, offsets):
        points = []
        for index, tick in enumerate(ticks):
            values = interval(observations[model, *tick], partition)
            points.append((*tick, index + offset, *values))

        path = data / f"cross-{model}-{partition}.dat"
        table(path, "seed batch y S lo hi minus plus", points)
