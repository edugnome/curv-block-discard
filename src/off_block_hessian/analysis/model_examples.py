"""Two scalar groups where a matched correction can beat the full model step."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt, sqrt

import numpy as np
from numpy.typing import ArrayLike

Scalar = Fraction | float


@dataclass(frozen=True)
class Ranking:
    """Corrections and damped score differences, positive when the full step loses."""

    full: np.ndarray
    remainder: np.ndarray
    control: np.ndarray
    full_minus_remainder: Scalar
    full_minus_control: Scalar


def _array(data: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    """Keep integers and fractions exact and reject non-finite entries."""
    values = np.asarray(data)
    if values.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {values.shape}")

    if values.dtype.kind == "f":
        if not np.isfinite(values).all():
            raise ValueError("Expected finite model inputs")
        return values.astype(float)

    try:
        return np.vectorize(Fraction, otypes=[object])(values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Expected finite real model inputs") from error


def _root(value: Scalar) -> Scalar:
    """Retain a rational square root when one exists."""
    if isinstance(value, Fraction):
        product = value.numerator * value.denominator
        root = isqrt(product)

        if root * root == product:
            return Fraction(root, value.denominator)

    return sqrt(value)


def _inverse_metric(hessian: np.ndarray, damping: Scalar) -> np.ndarray:
    """Invert |H| + λI using the trace and determinant of |H|."""
    (a, b), (_, c) = hessian
    determinant = abs(a * c - b * b)

    # Cayley–Hamilton gives |H| tr(|H|) = H² + |det H| I in two dimensions.
    square = hessian @ hessian + determinant * np.eye(2, dtype=int)
    trace = _root(square.trace())
    absolute = square / trace if trace else square

    (p, r), (_, q) = absolute
    adjugate = np.array([[q + damping, -r], [-r, p + damping]])
    return adjugate / (determinant + damping * (trace + damping))


def _nearest(step: np.ndarray, full: np.ndarray, remainder: np.ndarray) -> np.ndarray:
    """Reflect across the base step only if that brings us closer to the remainder."""
    scale = max(abs(step))
    if not scale:
        return full.copy()

    normal = np.array([-step[1], step[0]]) / scale
    left, right = normal @ full, normal @ remainder
    if left < 0 < right or right < 0 < left:
        return full - 2 * left * normal / (normal @ normal)
    return full.copy()


def compare(
    hessian: ArrayLike, step: ArrayLike, diagonal: ArrayLike, damping: Scalar = 1
) -> Ranking:
    """Compare corrections for a symmetric 2×2 Hessian and g = −diag(diagonal) step.

    The control matches the full correction and complete update lengths.
    Ties favour the full correction. Integer or fractional inputs give exact
    results when the spectral absolute value of the Hessian is rational.
    """
    curvature = _array(hessian, (2, 2))
    base = _array(step, (2,))

    gradient = -_array(diagonal, (2,)) * base
    if not np.array_equal(curvature, curvature.T):
        raise ValueError("Expected a symmetric two-group Hessian")
    if not isfinite(damping) or damping <= 0:
        raise ValueError("Damping must be finite and positive")

    damped = curvature + damping * np.eye(2, dtype=int)
    residual = gradient + damped @ base
    inverse = _inverse_metric(curvature, damping)

    full = -inverse @ residual
    remainder = -inverse @ (gradient + damped.diagonal() * base)
    control = _nearest(base, full, remainder)

    # Mixed arithmetic can leave floating-point results in object arrays.
    if not all(isinstance(x, Fraction) for x in full):
        full = np.asarray(full, dtype=float)
        remainder = np.asarray(remainder, dtype=float)
        control = np.asarray(control, dtype=float)

    def contrast(other: np.ndarray) -> Scalar:
        """Use the signed gradient at the midpoint to avoid subtracting large scores."""
        midpoint = (full + other) / 2
        return (full - other) @ (residual + damped @ midpoint)

    return Ranking(full, remainder, control, contrast(remainder), contrast(control))


def summary() -> dict:
    """Return the model contrasts for one matched length and for both lengths."""
    first = compare(((-4, 3), (3, 4)), (1, 1), (2, 3))
    second = compare(((1, 3), (3, 1)), (2, 1), (2, 5))

    correction = {
        "full": first.full.astype(float).tolist(),
        "remainder": first.remainder.astype(float).tolist(),
        "full_minus_remainder": float(first.full_minus_remainder),
    }

    both = {
        "full": second.full.astype(float).tolist(),
        "remainder": second.remainder.astype(float).tolist(),
        "control": second.control.astype(float).tolist(),
    }

    both["full_minus_control"] = float(second.full_minus_control)
    return {"equal_correction_length": correction, "equal_both_lengths": both}
