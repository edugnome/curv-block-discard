"""Coupling and directed action at correction refreshes in ResNet-50."""

from collections.abc import Iterator, Sequence
from itertools import combinations
from math import isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np

from off_block_hessian.records.article import Record, read_study

from .article_data import Row, table

GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")


class Point(NamedTuple):
    """Median coupling and action with distances to the two action quartiles."""

    x: float
    y: float
    plus: float
    minus: float

    def xy(self) -> tuple[str, str]:
        """Use the same precision for markers, connectors and labels."""
        return f"{self.x:.4f}", f"{self.y:.4e}"


Points = dict[tuple[int, int], Point]


def _summary(x: float, actions: list[float]) -> Point:
    """Form the interquartile bar before rounding the median for display."""
    low, centre, high = np.percentile(actions, (25, 50, 75))
    return Point(x, centre, high - centre, centre - low)


def paired_actions(
    records: Sequence[Record], receiver: str, source: str
) -> tuple[Point, Point]:
    """Pool refreshes by direction; the first name in a recorded pair receives."""
    forward, reverse = f"{receiver}->{source}", f"{source}->{receiver}"
    couplings, incoming, outgoing = [], [], []

    if not records:
        raise ValueError(f"No refreshes for {forward}")

    for record in records:
        pairs = record["pairs"]
        if forward not in pairs or reverse not in pairs:
            raise ValueError(f"Missing direction for {forward} at {record.get('step')}")

        a, b = pairs[forward], pairs[reverse]
        c, first, second = a["coupling"], a["eps"], b["eps"]
        if c != b["coupling"] or not isfinite(c) or c < 0:
            raise ValueError(f"Invalid coupling for {forward} at {record.get('step')}")

        if not all(isfinite(x) and x > 0 for x in (first, second)):
            raise ValueError(
                f"Invalid log action for {forward} at {record.get('step')}"
            )

        couplings.append(c)
        incoming.append(first)
        outgoing.append(second)

    x = float(np.median(couplings))
    return _summary(x, incoming), _summary(x, outgoing)


def _points(runs: Record) -> Points:
    """Pool individual refresh observations from every complete run before computing quantiles."""
    if runs.keys() != {"seed_42", "seed_43", "seed_44"}:
        raise ValueError(f"Unexpected corrected runs: {sorted(runs)}")

    records = []
    for seed, run in runs.items():
        refreshes = run["cross_term"]
        if sorted(r["step"] for r in refreshes) != list(range(0, run["n_steps"], 20)):
            raise ValueError(f"Invalid refresh schedule for {seed}")

        records.extend(refreshes)

    points = {}
    for i, j in combinations(range(len(GROUPS)), 2):
        directions = paired_actions(records, GROUPS[i], GROUPS[j])
        points[i, j], points[j, i] = directions
    return points


def _segments(points: Points) -> Iterator[Row]:
    """Break the connecting line after each pair of opposite directions."""
    for i, j in combinations(range(len(GROUPS)), 2):
        yield points[i, j].xy()
        yield points[j, i].xy()
        yield "nan", "nan"


def _labels(points: Points) -> Iterator[str]:
    """Label the largest K-FAC ratios on alternating sides of their markers."""
    largest = sorted(points.items(), key=lambda item: -item[1].y)[:4]

    for index, ((i, j), point) in enumerate(largest):
        anchor = "south east" if index % 2 == 0 else "north west"
        x, y = point.xy()
        yield rf"\node[anchor={anchor}] at (axis cs:{x},{y}) {{$ {i}\gets {j} $}};"


def export_action(root: Path, data: Path) -> None:
    """Separate stem and classifier receivers from residual-stage receivers."""
    training = read_study(root, "exp7")
    for method in ("kfac", "ekfac"):
        points = _points(training[f"{method}+overlay"]["seeds"])
        table(data / f"action-{method}-pairs.dat", "x y", _segments(points))

        markers: dict[str, list[Row]] = {"outer": [], "stage": []}
        for (i, _), point in sorted(points.items()):
            group = "outer" if GROUPS[i] in ("stem", "head") else "stage"
            row = (*point.xy(), f"{point.plus:.4e}", f"{point.minus:.4e}")
            markers[group].append(row)

        for name, rows in markers.items():
            table(data / f"action-{method}-{name}.dat", "x y plus minus", rows)

        if method == "kfac":
            labels = "\n".join(_labels(points)) + "\n"
            (data / "action-labels.tex").write_text(labels, encoding="ascii")
