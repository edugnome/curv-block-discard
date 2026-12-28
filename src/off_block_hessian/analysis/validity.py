"""Relative prediction error and the valid prefix of a sampled loss curve."""

import math


def _rel_err(actual: float, predicted: float) -> float:
    """Scale absolute error by the observed change, with zero error for two zeros."""
    if actual == 0.0:
        return 0.0 if predicted == 0.0 else math.inf
    return abs(actual - predicted) / abs(actual)


def validity_radius(points: list[dict[str, float]], tolerance: float) -> float:
    """Return the last passing step before the first failure on an increasing grid.

    An undefined error ends the prefix. An empty prefix has radius NaN.
    """
    t_star = math.nan

    for point in points:
        if not point["rel_err"] <= tolerance:
            break
        t_star = point["t"]

    return t_star
