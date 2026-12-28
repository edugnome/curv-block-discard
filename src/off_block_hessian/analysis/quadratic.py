"""Score corrections in the original basis, including its Gram matrix."""

from dataclasses import dataclass
from math import isclose, sqrt
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve

Eigensystem = tuple[np.ndarray, np.ndarray]


class Scores(NamedTuple):
    """Damped and unpenalised values at the same displacement."""

    m: float
    q: float


@dataclass(frozen=True)
class Gap:
    """Control minus full model score, with terms L, D, Q and E."""

    metric: float
    negative: float
    gram: float
    error: float

    slope: float
    value: float

    def at(self, t: float) -> float:
        """Scale both corrections by t, leaving the base step fixed."""
        return t * (1 - t) * self.slope + t**2 * self.value


@dataclass(frozen=True)
class ReducedModel:
    """Signed quadratic with residual Uᵀr and base Uᵀd₀ in the original basis."""

    gram: np.ndarray
    curvature: np.ndarray
    residual: np.ndarray
    base: np.ndarray
    damping: float

    def coordinates(self, dots: np.ndarray) -> np.ndarray:
        """Recover correction coordinates x by solving Gx = Uᵀv for stored Uᵀv."""
        x = solve(self.gram, dots, assume_a="pos")
        error = np.max(np.abs(self.gram @ x - dots))

        if error > 1e-10 * max(1.0, np.max(np.abs(dots))):
            raise ValueError("Inaccurate Gram solve")
        return x

    def scores(self, x: np.ndarray) -> Scores:
        """Return changes relative to the base, including its penalty cross term."""
        squared = x @ self.gram @ x
        m = self.residual @ x + (x @ self.curvature @ x + self.damping * squared) / 2
        q = m - self.damping * (self.base @ x + squared / 2)
        return Scores(float(m), float(q))

    def interaction(self, off: np.ndarray, rest: np.ndarray) -> Scores:
        """Evaluate the mixed term between the two additive corrections."""
        q = off @ self.curvature @ rest
        m = q + self.damping * (off @ self.gram @ rest)
        return Scores(float(m), float(q))

    def gap(
        self, full: np.ndarray, control: np.ndarray, eigen: Eigensystem
    ) -> Gap:
        """Separate negative curvature, basis geometry and solve error."""
        values, vectors = eigen
        z = control - full

        # The solve uses absolute eigenvalues; scoring keeps their signs.
        metric = (vectors * abs(values)) @ vectors.T + self.damping * np.eye(len(z))
        negative = (vectors * np.maximum(-values, 0)) @ vectors.T
        defect = self.gram - np.eye(len(z))

        length = float(z @ metric @ z / 2)
        offset = float(control @ negative @ control - full @ negative @ full)
        difference = control @ defect @ control - full @ defect @ full
        gram = float(self.damping * difference / 2)
        error = float(z @ (self.residual + metric @ full))

        value = self.scores(control).m - self.scores(full).m
        total = length - offset + gram + error
        if not isclose(value, total, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("The gap decomposition disagrees with the signed form")
        return Gap(length, offset, gram, error, float(self.residual @ z), value)


def transverse_control(
    axis: np.ndarray, reference: np.ndarray, other: np.ndarray, gram: np.ndarray
) -> np.ndarray:
    """Keep the reference projection and length but swap the transverse direction."""
    squared = axis @ gram @ axis

    if squared == 0:
        axial, transverse = np.zeros_like(reference), other
    else:
        axial = axis * (axis @ gram @ reference / squared)
        transverse = other - axis * (axis @ gram @ other / squared)

    offset = reference - axial
    target = offset @ gram @ offset
    length = transverse @ gram @ transverse

    if target == 0:
        return reference.copy()
    if length <= 0:
        raise ValueError("Undefined transverse direction")
    return axial + transverse * sqrt(target / length)


def reciprocal_example() -> dict:
    """Solve the convex two-block example at both reference projections."""
    hessian = np.array([[1.0, 3.0], [3.0, 10.0]])
    step = np.array([2.0, 1.0])
    gradient = -np.diag([2.0, 10.0]) @ step
    identity = np.eye(len(step))

    damped = hessian + identity
    residual = gradient + damped @ step
    model = ReducedModel(identity, hessian, residual, step, 1.0)
    full = np.linalg.solve(damped, -residual)
    rest = np.linalg.solve(damped, -gradient - damped.diagonal() * step)

    norm = np.linalg.norm
    factor = norm(full) / norm(rest)
    scaled = rest * factor
    arms = {"full": full, "rest": rest, "rest_F": scaled, "full_B": full / factor}
    accepted = {}

    for name, vector in arms.items():
        size = norm(step + vector) <= 2 * norm(step)
        accepted[name] = bool(size and max(model.scores(vector)) <= 0)

    arms["ctrl_U"] = transverse_control(step, full, scaled, identity)
    arms["reciprocal"] = transverse_control(step, scaled, full, identity)
    changes = {name: model.scores(v)._asdict() for name, v in arms.items()}

    axis = step / norm(step)
    normal = full - axis * (axis @ full)
    normal /= norm(normal)
    zero = -(normal @ (gradient + hessian @ step)) / (normal @ hessian @ axis)

    contrasts = {
        "full": changes["full"]["q"] - changes["ctrl_U"]["q"],
        "rest_F": changes["reciprocal"]["q"] - changes["rest_F"]["q"],
    }

    return {
        "changes": changes, "accepted": accepted, "contrasts": contrasts,
        "projections": [float(axis @ v) for v in (full, scaled)], "crossing": float(zero),
        "corrections": {name: v.tolist() for name, v in arms.items()},
    }
