"""Check plot coordinates against small, independent calculations."""

from itertools import pairwise
from math import asinh, sinh
from pathlib import Path
from statistics import median, quantiles

import pytest

from off_block_hessian.analysis.transfer import Checkpoint, Construction
from off_block_hessian.reporting.figures import article_data as plots
from off_block_hessian.reporting.figures.article import build
from off_block_hessian.reporting.figures.article_action import paired_actions


def test_signed_axis_is_strictly_increasing_and_invertible() -> None:
    """Retain the sign and magnitude of loss differences across scales."""
    positive = [1e-18, 1e-12, 0.125, 1.0, 2.0, 5.0, 30.0, 100.0]
    values = [-x for x in reversed(positive)] + [0.0] + positive
    coordinates = [plots.axis(x) for x in values]

    assert all(a < b for a, b in pairwise(coordinates))
    assert coordinates == [-x for x in reversed(coordinates)]
    assert coordinates == pytest.approx([asinh(x) for x in values], rel=1e-14, abs=0)
    assert [sinh(x) for x in coordinates] == pytest.approx(values, rel=1e-14, abs=0)


def test_opposite_actions_share_only_the_coupling() -> None:
    """The ends of each bar are the quartiles for that direction alone."""
    coupling = [0.2, 0.6, 1.4, 0.8, 0.5, 0.1]
    incoming, outgoing = [2, 4, 8, 6, 9, 20], [7, 1, 2, 7, 5, 8]
    records = []

    for c, x, y in zip(coupling, incoming, outgoing, strict=True):
        left = dict(coupling=c, eps=x)
        right = dict(coupling=c, eps=y)
        records.append({"pairs": {"a->b": left, "b->a": right}})

    forward, reverse = paired_actions(records, "a", "b")
    assert forward.x == reverse.x == median(coupling)

    for point, values in ((forward, incoming), (reverse, outgoing)):
        limits = quantiles(values, method="inclusive")
        measured = point.y - point.minus, point.y, point.y + point.plus
        assert measured == pytest.approx(limits)


def test_inconsistent_coupling_cannot_join_opposite_actions() -> None:
    """Reject unequal couplings within a refresh even when the two medians agree."""
    records = []
    for x, y in ((0.2, 0.7), (0.7, 0.2)):
        pairs = {"a->b": dict(coupling=x, eps=1), "b->a": dict(coupling=y, eps=2)}
        records.append(dict(pairs=pairs))

    with pytest.raises(ValueError):
        paired_actions(records, "a", "b")


def test_matched_axes_follow_the_shorter_direction() -> None:
    """Reordering radii leaves the native and fixed-length comparisons intact."""
    loss = dict(full=3.0, rest=2.0, full_B=1.5, rest_F=1.0, ctrl_U=3.5)
    loss.update(theta=4.0, base=3.0, base_scaled=2.0, off=3.5)
    batches = [dict(loss, full=f, rest_F=f / 2) for f in (2, 1, 5, 8)]
    mean_loss = sum(batch["full"] for batch in batches) / len(batches)

    original, at_f = loss["full"] - loss["rest"], loss["full"] - loss["rest_F"]

    at_h = loss["full_B"] - loss["rest"]
    proposed = original, mean_loss - loss["rest"], at_f, mean_loss / 2
    cases = ("full", "rest", (at_f, at_h)), ("rest", "full", (at_h, at_f))

    for shorter, longer, radii in cases:
        norms = {shorter: 1.0, longer: 3.0}
        record = dict(reads=[loss], scales=dict(shorter=shorter))
        record["geometry"] = dict(correction_norms=norms)

        state = Checkpoint(("model", 0, 0), Construction(record), batches)
        assert plots.controls(state) == (*radii, at_f, loss["full"] - loss["ctrl_U"])
        assert plots.native(state) == proposed


def test_crossing_uses_simultaneous_not_marginal_limits() -> None:
    """The two horizontal errors recover asymmetric simultaneous limits."""
    statistic = dict(estimate=0.9, percentile_95=[0.89, 0.92])
    screen = [0.82, 1.12]
    data = dict(partitions={"layer": {"S": statistic}}, screen_95={"S_layer": screen})

    centre, _, _, minus, plus = plots.interval(data, "layer")
    assert (centre - minus, centre + plus) == pytest.approx(screen)
    screen[0] = centre + 0.1
    with pytest.raises(ValueError):
        plots.interval(data, "layer")


def test_existing_output_cannot_be_replaced(tmp_path: Path) -> None:
    """Protect editable coordinates even when PDF compilation is disabled."""
    with pytest.raises(FileExistsError):
        build(tmp_path, tmp_path, tables_only=True)
