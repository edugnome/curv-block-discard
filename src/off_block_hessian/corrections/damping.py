"""Levenberg–Marquardt adaptation of the damping shared by a run.

The provider reads the value on refresh. The correction and safeguard read it
on every step. The same value enters three distinct damping operations: K-FAC
damps the factors, EKFAC damps the corrected Fisher eigenvalues and the
correction damps the absolute reduced Hessian eigenvalues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Actual-to-predicted reduction thresholds from Martens & Grosse (2015, §6.5).
LM_RHO_LOW = 0.25
LM_RHO_HIGH = 0.75


@dataclass
class Damping:
    """Mutable damping value with a multiplicative adjustment and positive bounds."""

    value: float
    factor: float = 2.0
    bounds: tuple[float, float] = (1e-3, 1e3)
    adapt: bool = True

    def __post_init__(self) -> None:
        """Require finite settings, ordered positive bounds and a growth factor."""
        low, high = self.bounds
        if not all(map(math.isfinite, (self.value, self.factor, low, high))):
            raise ValueError("Damping, factor and bounds must be finite")

        if not 0.0 < low <= high:
            raise ValueError(f"Damping requires 0 < min <= max, got {self.bounds}")

        if self.factor <= 1.0:
            raise ValueError(f"Damping factor must exceed 1, got {self.factor}")

    @classmethod
    def fixed(cls, value: float) -> Damping:
        """Keep damping fixed while reporting reduction ratios."""
        return cls(value, adapt=False)

    def __float__(self) -> float:
        """Read the value in force since the last update."""
        return self.value

    def update(self, m0: float, actual: float) -> float:
        """Return the ratio of actual to predicted decrease and adjust the damping.

        ``m0`` is the damped model change for the base step. ``actual`` is the
        decrease in the original loss on the same batch. A zero prediction
        gives NaN. A non-negative model change or a non-finite or low ratio
        increases damping. A finite high ratio reduces it given predicted descent.
        """
        rho = actual / -m0 if m0 != 0.0 else math.nan
        if not self.adapt:
            return rho

        low, high = self.bounds
        if m0 >= 0.0 or not math.isfinite(rho) or rho < LM_RHO_LOW:
            self.value = min(self.value * self.factor, high)
        elif rho > LM_RHO_HIGH:
            self.value = max(self.value / self.factor, low)

        return rho
