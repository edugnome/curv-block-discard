"""Check that reuse tables retain the original trials and the separate decisions."""

import pytest

from off_block_hessian.reporting import measurement_tables as tables


def test_fallback_depends_on_a_but_uses_the_local_base():
    """A rejection persists even if a different batch favours the rejected step."""
    gates = {"full": {"accepted": False}, "rest": {"accepted": True}}
    a = dict(gates=gates, reads=[dict(full=4.0, rest=1.0, base=2.0)])
    other = dict(full=0.1, rest=2.0, base=3.0)

    records = dict(a=a, b={"reads": {"B2": [other]}})
    rows = list(tables.applied({"seed": 2}, records))
    assert rows[0]["full"] == 2.0
    assert rows[1] == dict(seed=2, batch="B2", full=3.0, rest=2.0)
    assert other["full"] == 0.1


def test_unselected_and_unmeasured_blocks_are_distinct():
    """Keep a missing squared norm distinct from a measured zero and from selection order."""
    first, second = ["a", "b"], ["a", "c"]
    items = [dict(pair=first, value=0.6), dict(pair=second, value=0.2)]
    geometry = dict(coupling=items, selected_pairs=[second])
    geometry["offdiag_sq"] = [dict(pair=second, value=0.0)]

    a, b = tables.blocks({}, geometry)
    assert a["squared_norm"] is None and a["selection_order"] is None
    assert b["squared_norm"] == 0 and b["selection_order"] == 1


def test_scores_preserve_a_direct_reading_in_preference_to_subtraction():
    """Only missing unpenalised values are derived from the norm."""
    point = dict(model=1.0, norm=2.0)
    direct = dict(point, undamped=-1.0000001)
    model = {"full": direct, "rest": point}

    x, y = tables.scores({}, model)
    assert x["q"] == direct["undamped"]
    assert y["q"] == pytest.approx(-1.0)
    assert x["q_source"] != y["q_source"]


def test_gram_projection_preserves_the_historical_interval():
    """An exact projection within the historical bounds can resolve a comparison they leave open."""
    from off_block_hessian.reporting.projected_action import comparison, projection

    data = dict(G=[[2.0]], projections={"off": [1.0]})
    coverage = dict(denominator=2.0, numerator=1.0, resolution_norm=0.1)
    a = dict(geometry={"coverage": coverage}, control=dict(min_eig=1.0, max_eig=2.0))
    mass = projection(data, a)

    row = comparison({}, 0.3, mass)
    assert row["mass_direct"] == pytest.approx(0.25)
    assert row["bounds_classification"] == "overlap"
    assert row["direct_comparison"] == "lower"

    coverage["resolution_norm"] = 2.0
    with pytest.raises(ValueError):
        projection(data, a)
