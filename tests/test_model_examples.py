"""Check two-group corrections against spectral solves and complete updates."""

from fractions import Fraction

import numpy as np
import pytest

from off_block_hessian.analysis.model_examples import compare


def test_signed_scores_and_nearest_control() -> None:
    """Use both transverse orientations and Hessians of either inertia."""
    rng = np.random.default_rng(358)
    damping = 0.375
    reflected = []

    for _ in range(20):
        matrix = rng.normal(size=(2, 2))
        hessian = matrix + matrix.T
        step = rng.normal(size=2)
        diagonal = rng.uniform(0.1, 3.0, size=2)

        result = compare(hessian, step, diagonal, damping)
        gradient = -diagonal * step
        values, basis = np.linalg.eigh(hessian)
        metric = (basis * (abs(values) + damping)) @ basis.T

        damped = hessian + damping * np.eye(2)
        full = np.linalg.solve(metric, -gradient - damped @ step)
        rest = np.linalg.solve(metric, -gradient - damped.diagonal() * step)
        np.testing.assert_allclose(np.asarray(result.full, float), full)
        np.testing.assert_allclose(np.asarray(result.remainder, float), rest)

        axis = step / np.linalg.norm(step)
        axial = axis * (axis @ full)
        normal = rest - axis * (axis @ rest)
        control = axial + np.linalg.norm(full - axial) * normal / np.linalg.norm(normal)

        np.testing.assert_allclose(np.asarray(result.control, float), control)
        reflected.append(not np.allclose(control, full))
        updates = np.stack((full, rest, control)) + step
        scores = updates @ gradient + ((updates @ damped) * updates).sum(axis=1) / 2

        assert result.full_minus_remainder == pytest.approx(scores[0] - scores[1])
        assert result.full_minus_control == pytest.approx(scores[0] - scores[2])

    assert any(reflected) and not all(reflected)


def test_rational_corrections_obey_the_split_exactly() -> None:
    """Build orthogonal eigendirections with rational projectors."""
    first, second = np.array([[3, 4], [-4, 3]])
    positive = 7 * np.outer(first, first)
    negative = 2 * np.outer(second, second)

    hessian = positive - negative
    step = np.array([3, -2])
    diagonal = np.array([9, 8])
    damping = Fraction(2, 3)
    result = compare(hessian, step, diagonal, damping)

    metric = positive + negative + damping * np.eye(2, dtype=int)
    rest = (hessian.diagonal() + damping - diagonal) * step
    off = (hessian - np.diag(hessian.diagonal())) @ step
    np.testing.assert_array_equal(metric @ result.remainder, -rest)
    np.testing.assert_array_equal(metric @ result.full, -rest - off)

    full, control = result.full, result.control
    assert full @ full == control @ control
    assert step @ full == step @ control
    assert (control - full) @ result.remainder >= 0


def test_rescaling_the_step_preserves_the_transverse_choice() -> None:
    """Rescaling the step preserves the choice between opposite transverse directions."""
    hessian = ((1, 2), (2, -4))
    step = np.array([-1.0, 2.0])
    diagonal = (3, 1)

    reference = compare(hessian, step, diagonal)
    for scale in (1e-100, 1e100):
        scaled = compare(hessian, step * scale, diagonal)
        np.testing.assert_allclose(scaled.control / scale, reference.control)


def test_zero_curvature_leaves_no_off_block_action() -> None:
    """Zero curvature makes the two solves and the nearest point coincide."""
    for step in ((0, 0), (3, -2)):
        result = compare(np.zeros((2, 2)), step, (2, 5))
        np.testing.assert_array_equal(result.full, result.remainder)
        np.testing.assert_array_equal(result.control, result.full)


def test_reject_invalid_two_group_models() -> None:
    """Require symmetric curvature, finite vectors and positive damping."""
    step = (1, -2)
    with pytest.raises(ValueError):
        compare([[2, 1], [3, 4]], step, (3, 1))

    with pytest.raises(ValueError):
        compare(np.eye(2), (1,), (3, 1))
    with pytest.raises(ValueError):
        compare(np.eye(2), step, (np.inf, 1))

    with pytest.raises(ValueError):
        compare(np.eye(2), step, (3, 1), damping=0)
