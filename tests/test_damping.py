"""Levenberg–Marquardt updates from predicted and realised loss reductions."""

import math

import pytest

from off_block_hessian.corrections import CoupleFacOverlay, Damping


def test_rho_is_actual_over_predicted() -> None:
    """Use a positive prediction for a negative model change."""
    damping = Damping(1.0)
    initial = float(damping)
    predicted, actual = 2.0, 1.0

    rho = damping.update(-predicted, actual)
    assert math.isclose(rho, actual / predicted)
    assert float(damping) == initial


def test_no_predicted_descent_increases_damping() -> None:
    """A positive or zero model change takes priority over the observed decrease."""
    damping = Damping(1.0)
    initial = float(damping)
    assert damping.update(0.5, 0.3) < 0.0
    assert float(damping) == initial * damping.factor

    initial = float(damping)
    assert math.isnan(damping.update(0.0, 1.0))
    assert float(damping) == initial * damping.factor


def test_ratio_thresholds_are_inclusive() -> None:
    """Only ratios strictly outside [¼, ¾] adjust the damping."""
    low, high = 1 / 4, 3 / 4
    damping = Damping(1.0)
    initial = float(damping)

    for actual in (low, (low + high) / 2, high):
        assert math.isclose(damping.update(-1.0, actual), actual)
        assert float(damping) == initial

    below = math.nextafter(low, -math.inf)
    assert damping.update(-1.0, below) == below
    assert float(damping) == initial * damping.factor

    above = math.nextafter(high, math.inf)
    assert damping.update(-1.0, above) == above
    assert float(damping) == initial


def test_factor_is_the_multiplicative_step() -> None:
    """A high ratio reverses one low-ratio update away from the bounds."""
    damping = Damping(1.0, factor=3.0)
    initial = float(damping)

    damping.update(-1.0, 0.0)
    damping.update(-1.0, 0.0)
    assert math.isclose(float(damping), initial * damping.factor**2)

    damping.update(-1.0, 1.0)
    assert math.isclose(float(damping), initial * damping.factor)


def test_clamped_to_bounds() -> None:
    """Clamp repeated damping updates at the upper and lower bounds."""
    low, high = 0.5, 1.5
    damping = Damping(0.9, factor=2.0, bounds=(low, high))

    for _ in range(2):
        damping.update(-1.0, 0.0)
        assert float(damping) == high

    damping.update(-1.0, 1.0)
    assert float(damping) == high / damping.factor
    for _ in range(2):
        damping.update(-1.0, 1.0)
        assert float(damping) == low


def test_frozen_reports_rho_but_never_moves() -> None:
    """Report the reduction ratio while keeping fixed damping constant."""
    damping = Damping.fixed(0.1)
    initial = float(damping)
    assert not damping.adapt

    for model, actual in ((-1.0, 0.0), (-1.0, 1.0), (0.5, 0.3)):
        assert math.isclose(damping.update(model, actual), actual / -model)
        assert float(damping) == initial


@pytest.mark.parametrize("actual", [-math.inf, math.inf, math.nan])
def test_non_finite_loss_increases_damping(actual: float) -> None:
    """Loss overflow or NaN calls for a smaller step."""
    damping = Damping(1.0)
    initial = float(damping)
    ratio = damping.update(-1.0, actual)

    assert math.isnan(ratio) if math.isnan(actual) else ratio == actual
    assert float(damping) == initial * damping.factor


def test_overflow_is_not_evidence_for_reducing_damping() -> None:
    """Finite inputs can still produce an infinite reduction ratio."""
    adaptive = Damping(0.5)
    frozen = Damping.fixed(float(adaptive))
    m0 = math.nextafter(0.0, -1.0)

    for damping in (adaptive, frozen):
        assert damping.update(m0, 1.0) == math.inf
    assert float(frozen) == 0.5
    assert float(adaptive) == float(frozen) * adaptive.factor


@pytest.mark.parametrize("value", [-math.inf, math.inf, math.nan])
def test_damping_parameters_must_be_finite(value: float) -> None:
    """Require finite fixed damping, update factors and adaptation bounds."""
    with pytest.raises(ValueError):
        Damping.fixed(value)

    with pytest.raises(ValueError):
        Damping(1.0, factor=value)
    with pytest.raises(ValueError):
        Damping(1.0, bounds=(0.5, value))


def test_invalid_configuration_is_rejected() -> None:
    """The factor must exceed one and damping bounds must be positive and ordered."""
    with pytest.raises(ValueError):
        Damping(1.0, factor=1.0)

    for bounds in ((1.0, 0.1), (0.0, 1.0)):
        with pytest.raises(ValueError):
            Damping(1.0, bounds=bounds)


def test_shared_by_reference() -> None:
    """An overlay constructed before an update sees the new damping value."""
    damping = Damping(1.0)
    overlay = CoupleFacOverlay(damping=damping)
    initial = float(overlay.damping)

    damping.update(-1.0, 0.0)
    assert float(overlay.damping) == float(damping) == initial * damping.factor
