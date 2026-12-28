"""Mathematical checks for the paired correction comparisons."""

from itertools import product

import numpy as np
import pytest

from off_block_hessian.analysis import comparisons as cmp
from off_block_hessian.analysis import comparisons_summary as summary
from off_block_hessian.analysis import transfer as tr


def test_order_and_joint_use_distinct_strict_preferences() -> None:
    """Only the joint outcome needs an original gain and both matched lengths."""
    band = 0.125
    gaps = (-2 * band, -band, 0.0, band, 2 * band)

    for original, at_f, at_h, transverse in product(gaps, repeat=4):
        loss = dict(full=3.0, rest=3.0 - original, rest_F=3.0 - at_f)
        loss.update(full_B=loss["rest"] + at_h, ctrl_U=3.0 - transverse)
        x = cmp.contrasts(dict(loss, base=4.0, off=4.5), frozenset())

        order = loss["rest_F"] + band < loss["full"] < loss["ctrl_U"] - band
        gain = loss["full"] + band < loss["rest"] < loss["full_B"] - band
        assert x.order(band) == order
        assert x.joint(band) == (order and gain)
        assert not x.joint(0) or x.order(0)


def _proposal(at_h: float, rest: float = 2.0, rest_f: float = 1.0) -> cmp.Checkpoint:
    """Vary one rescaled loss across the exact fallback boundary."""
    loss = dict(base=3.0, off=3.5, ctrl_U=3.0, full=1.5, rest=rest)
    loss.update(rest_F=rest_f, full_B=at_h, theta=3.5, base_scaled=3.0)
    models = {k: dict(norm=1.0, model=0.0) for k in loss}

    gates = {}
    for arm in tr.PROPOSALS:
        ok = loss[arm] <= loss["base"]
        reason = None if ok else "loss"

        gates[arm] = dict(
            ratio=True, model=True, loss=ok, accepted=ok, rejected_by=reason
        )

    proposal = tr.Construction(dict(gates=gates, models=models, reads=[loss]))
    x = cmp.contrasts(loss, proposal.accepted)
    return cmp.Checkpoint(proposal, x, x)


def test_recurrence_requires_the_same_checkpoint_and_acceptance() -> None:
    """The draw-specific acceptance filter precedes intersection by key."""
    passed, failed = _proposal(3.0), _proposal(3.0 + tr.EPS / 2)
    first, second = ("depth", 1, 1), ("depth", 1, 2)
    draws = ({first: passed, second: failed}, {first: failed, second: passed})

    result = cmp.sensitivity(draws, tr.EPS)
    assert result["accepted_joint"] == ({first}, {second})
    assert set.intersection(*result["joint"]) == {first, second}


def test_early_mean_does_not_pool_the_last_checkpoint() -> None:
    """Changing the late observation must leave both early means intact."""
    early = {60: (1.5, -2.0), 20: (5.0, 3.0)}
    expected = np.mean(list(early.values()), axis=0)

    for late in (100.0, -100.0):
        result = cmp.trajectory({200: (-late, late), **early})
        np.testing.assert_allclose((result.a, result.b), expected)
        assert result.late == late

    with pytest.raises(ValueError):
        cmp.trajectory({200: (1.0, 1.0), 20: early[20]})


def test_capture_is_invariant_to_a_change_of_basis() -> None:
    """Compare a Gram solve with an orthogonal projection in ambient space."""
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    u = rng.normal(size=len(q))
    expected = np.linalg.norm(q.T @ u) ** 2 / float(u @ u)

    for basis in (q, q @ rng.normal(size=(3, 3))):
        actual = cmp.projection_fraction(basis.T @ basis, basis.T @ u, float(u @ u))
        assert actual == pytest.approx(expected)

    with pytest.raises(ValueError):
        cmp.projection_fraction(np.diag([1.0, -1.0]), np.ones(2), float(u @ u))


def test_native_gain_does_not_require_the_matched_order() -> None:
    """A win at the proposed lengths can disappear as the band widens."""
    key = ("example", 1, 2)
    state = _proposal(3.0, rest=1.75, rest_f=2.0)
    sample = {key: state}

    narrow = cmp.sensitivity((sample, sample), 0.125)
    wide = cmp.sensitivity((sample, sample), 0.25)
    assert narrow["native"] == ({key}, {key})
    assert narrow["order"] == narrow["joint"] == wide["native"] == (set(), set())


def test_native_preferences_within_shared_order_are_paired() -> None:
    """Preserve ties and asymmetric cells, excluding either draw's non-members."""
    full, rest, tie = (_proposal(3.0, v) for v in (2.0, 1.25, 1.5))
    other = _proposal(3.0, rest_f=1.5)
    rows = [(full, rest), (rest, tie), (full, rest), (tie, full), (other, rest)]

    p = {("example", i, 1): a for i, (a, _) in enumerate(rows)}
    s = {("example", i, 1): b for i, (_, b) in reversed(list(enumerate(rows)))}
    stats = summary.order_summary((p, s))
    cells = stats["native"]

    assert cells["full"]["remainder"] == 2
    assert cells["remainder"]["unresolved"] == cells["unresolved"]["full"] == 1
    assert sum(sum(row.values()) for row in cells.values()) == stats["both"] == 4
    assert stats["remainder_both"] == 0
