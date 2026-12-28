"""Check reduced scores against dense quadratics and step agreement on small grids."""

import numpy as np
import pytest

from off_block_hessian.analysis import quadratic_pairs as pairs
from off_block_hessian.analysis import quadratic_summary as summary
from off_block_hessian.analysis.quadratic import Gap, ReducedModel, transverse_control
from off_block_hessian.analysis.quadratic_steps import agreement, condition_number


def test_reduced_scores_match_dense_updates() -> None:
    """Use a non-orthogonal basis, an indefinite Hessian and a non-zero base step."""
    rng = np.random.default_rng(42)
    basis = rng.normal(size=(5, 3))
    step, gradient = rng.normal(size=(2, 5))
    hessian = np.diag([-3.0, -1.0, 0.5, 1.0, 2.0])

    damping = 0.4
    s = basis.T @ (gradient + hessian @ step + damping * step)
    gram = basis.T @ basis
    curvature = basis.T @ hessian @ basis
    model = ReducedModel(gram, curvature, s, basis.T @ step, damping)

    def score(correction: np.ndarray) -> np.ndarray:
        """Evaluate both models directly in parameter space."""
        update = step + correction
        q = gradient @ update + update @ hessian @ update / 2
        return np.array([q + damping * (update @ update) / 2, q])

    f, b = rng.normal(size=(2, 3))
    x, y = basis @ f, basis @ b
    np.testing.assert_allclose(model.coordinates(basis.T @ x), f)
    np.testing.assert_allclose(model.scores(f), score(x) - score(x * 0))

    direct = score(x + y) - score(x) - score(y) + score(x * 0)
    np.testing.assert_allclose(model.interaction(f, b), direct)
    gap = model.gap(f, b, np.linalg.eigh(curvature))
    assert gap.value == pytest.approx(gap.metric - gap.negative + gap.gram + gap.error)

    for t in (0.0, 0.3, 1.0, 1.6):
        assert gap.at(t) == pytest.approx(score(t * y)[0] - score(t * x)[0])


def test_transverse_control_preserves_both_lengths() -> None:
    """Check lengths and orientation after lifting out of skew coordinates."""
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(6, 3))
    d, f, b = rng.normal(size=(3, 3))
    control = transverse_control(d, f, b, basis.T @ basis)

    axis = basis @ d
    normal = np.eye(len(axis)) - np.outer(axis, axis) / (axis @ axis)
    norm = np.linalg.norm
    assert norm(basis @ control) == pytest.approx(norm(basis @ f))
    assert norm(basis @ (d + control)) == pytest.approx(norm(basis @ (d + f)))

    left, right = normal @ basis @ control, normal @ basis @ b
    np.testing.assert_allclose(left / norm(left), right / norm(right))


def test_prefix_stops_at_first_failure() -> None:
    """A discrepancy at zero change ends the agreement prefix even if a later point passes."""
    grid = np.array([0.25, 0.5, 1.0])
    change = np.array([0.0, 0.0, 1.0])
    prediction = change.copy()
    prediction[1] = 0.1

    prefix = agreement(grid, change, prediction)
    assert prefix.extent == grid[0]
    assert prefix.failure == grid[1]
    assert prefix.margin == prediction[1]

    assert agreement(grid[1:], change[1:], prediction[1:]).extent is None
    assert agreement(grid, change, change).extent == grid[-1]
    with pytest.raises(ValueError):
        agreement(grid[::-1], change, prediction)


def test_condition_requires_positive_definiteness() -> None:
    """Return infinity until damping makes the smallest eigenvalue strictly positive."""
    eigenvalues = np.array([-1.0, 0.5, 3.0])
    for damping in (0.1, 1.0, 1.1):
        actual = condition_number(min(eigenvalues), max(eigenvalues), damping)

        shifted = eigenvalues + damping
        if min(shifted) <= 0:
            assert np.isinf(actual)
        else:
            assert actual == pytest.approx(np.linalg.cond(np.diag(shifted)))


def test_control_needs_a_direction_only_for_nonzero_transverse_length() -> None:
    """An axial comparator is valid only when the target transverse length is zero."""
    axis, perpendicular = np.eye(2)
    metric = np.diag([2.0, 3.0])
    with pytest.raises(ValueError):
        transverse_control(axis, perpendicular, axis, metric)

    reference = -2 * axis
    actual = transverse_control(axis, reference, axis, metric)
    np.testing.assert_allclose(actual, reference)


def test_prefix_includes_the_tolerance_boundary() -> None:
    """Exactly the allowed error passes for decreases as well as increases."""
    grid = np.array([0.25, 0.5, 1.0])
    changes = np.array([0.0, -0.5, 2.0])
    tolerance = 0.125
    prediction = changes * (1 + tolerance)

    assert agreement(grid, changes, prediction, tolerance).failure is None
    stricter = np.nextafter(tolerance, 0.0)
    assert agreement(grid, changes, prediction, stricter).failure == grid[1]


def _point(contrasts: dict[pairs.Pair, pairs.Contrast], gaps: dict[str, Gap]) -> pairs.Checkpoint:
    """Keep the sign and gap diagnostics independent of the acceptance branch."""
    return pairs.Checkpoint(contrasts, gaps, {}, 1.0, False, 1.0, 0.0, 0.0, 0.0)


def _control(loss: float, m: float, q: float) -> pairs.Checkpoint:
    """Compare two scores for the same measured transverse shift."""
    contrasts = {
        (name, "T"): pairs.Contrast("ctrl_U", "rest_F", "direct", x, x, loss, None)
        for name, x in (("m", m), ("q", q))
    }

    return _point(contrasts, {})


def test_shared_correction_needs_a_strict_sign_in_each_draw() -> None:
    """Count a shared sign error only if both draws strictly correct it at the same checkpoint."""
    corrected = _control(0.25, -0.5, pairs.BAND / 2)
    reversed_signs = _control(-0.25, 0.5, -0.125)
    tie = _control(0.25, -0.5, 0.0)
    correct_m = _control(0.25, 0.5, 0.125)

    unresolved = _control(pairs.BAND, -0.5, 0.125)
    rows = [(corrected, tie), (tie, corrected), (tie, tie), (corrected, correct_m)]
    rows.extend([(unresolved, corrected), (corrected, reversed_signs)])
    p = {("example", i, 1): a for i, (a, _) in enumerate(rows)}
    s = {("example", i, 1): b for i, (_, b) in enumerate(rows)}

    assert summary.shared_corrections_by_q(p, s) == 1


def test_gap_can_reverse_beyond_the_common_interval() -> None:
    """A gap with positive initial slope and endpoint value can turn negative beyond that endpoint."""
    gram = np.array([[1.5, 0.25], [0.25, 1.5]])
    hessian = np.diag([1.0, -1.0])
    full, control = np.eye(2)
    damping = 0.25

    residual = -(1 + damping) * full
    model = ReducedModel(gram, hessian, residual, np.zeros(2), damping)
    gap = model.gap(full, control, np.linalg.eigh(hessian))
    assert gap.slope > 0 and gap.value > 0

    for t in (0.25, 1.0, 1.5):
        expected = t * (1 + damping) - t**2
        assert gap.at(t) == pytest.approx(expected)
        assert (gap.at(t) > 0) == (t <= 1)


def _gap_point(metric: float, negative: float, direct: float, error: float = 0.0) -> pairs.Checkpoint:
    """Record a full-minus-control score opposite to the gap convention."""
    gap = Gap(metric, negative, 0.0, 0.0, 1.0, metric - negative)
    c = pairs.Contrast("full", "ctrl_U", "direct", direct, error - gap.value, 0.0, None)
    return _point({("m", "D"): c}, {"ctrl_U": gap})


def test_gap_checks_strict_direct_sign_and_normalises_before_median() -> None:
    """Compare each normalised negative term, including a legitimate negative gap."""
    values = [(2.0, -0.5), (4.0, 6.0), (1.0, 0.5), (8.0, 1.0)]
    draw = {("cell", i, 1): _gap_point(l, d, d - l) for i, (l, d) in enumerate(values)}
    observed = summary.gap_extremes(draw, "ctrl_U")
    assert observed.median_d_over_l == pytest.approx(np.median([d / l for l, d in values]))

    for direct, error in ((0.0, 0.0), (1.0, 0.0), (-2.5, 0.01)):
        draw["cell", 0, 1] = _gap_point(2.0, -0.5, direct, error)
        with pytest.raises(ValueError):
            summary.gap_extremes(draw, "ctrl_U")


def test_reciprocal_projection_reverses_the_transverse_preference() -> None:
    """At each projection the equal displacement penalties cancel in the comparison."""
    from off_block_hessian.analysis.quadratic import reciprocal_example

    example = reciprocal_example()
    scores = example["changes"]
    first, second = example["projections"]
    assert first < example["crossing"] < second

    vectors = {name: np.array(x) for name, x in example["corrections"].items()}
    pairs_at_projection = [("full", "ctrl_U"), ("reciprocal", "rest_F")]
    for left, right in pairs_at_projection:
        a, b = vectors[left], vectors[right]
        assert a @ a == pytest.approx(b @ b)

        damped = scores[left]["m"] - scores[right]["m"]
        assert scores[left]["q"] - scores[right]["q"] == pytest.approx(damped)

    assert scores["rest_F"]["q"] < scores["full"]["q"] < scores["ctrl_U"]["q"]
    assert scores["reciprocal"]["q"] > scores["rest_F"]["q"]
