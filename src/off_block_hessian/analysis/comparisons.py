"""Compare proposed and accepted corrections at the same training checkpoints."""

from collections.abc import Callable, Mapping
from statistics import mean
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from off_block_hessian.analysis import transfer as tr
from off_block_hessian.analysis.directions import BAND, STEPS
from off_block_hessian.records.article import State


class Contrasts(NamedTuple):
    """Full minus comparator, with isolated and full effects relative to K-FAC."""

    original: float
    at_f: float
    at_h: float
    transverse: float

    isolated: float
    full: float
    applied: float

    @property
    def controls(self) -> float:
        """Transverse control minus the remainder rescaled to F."""
        return self.at_f - self.transverse

    def both(self, band: float = BAND) -> int:
        """Return -1 for full at both lengths, +1 for remainder, otherwise zero."""
        if max(self.at_f, self.at_h) < -band:
            return -1
        return int(min(self.at_f, self.at_h) > band)

    def order(self, band: float = BAND) -> bool:
        """At F, the remainder beats the full correction, which beats the control."""
        return self.at_f > band and self.transverse < -band

    def reverse(self, band: float = BAND) -> bool:
        """At F, the control beats the full correction, which beats the remainder."""
        return self.at_f < -band and self.transverse > band

    def joint(self, band: float = BAND) -> bool:
        """Require the order at F, a full gain originally and a remainder win at h."""
        return self.order(band) and self.original < -band and self.at_h > band


def contrasts(loss: tr.Loss, passed: frozenset[str]) -> Contrasts:
    """Apply decisions made on A to either A or the mean losses on B."""
    full, rest = tr.applied(loss, passed)
    applied = full - rest
    original = tr.difference(loss)
    transverse = loss["full"] - loss["ctrl_U"]

    at_f = tr.difference(loss, tr.MATCHED["full"])
    at_h = tr.difference(loss, tr.MATCHED["rest"])
    isolated = loss["off"] - loss["base"]
    gain = loss["full"] - loss["base"]
    return Contrasts(original, at_f, at_h, transverse, isolated, gain, applied)


class Checkpoint(NamedTuple):
    """A construction and its contrasts on A and the mean of the other batches."""

    construction: tr.Construction
    a: Contrasts
    b: Contrasts

    @property
    def accepted(self) -> bool:
        """Condition C requires all four original and rescaled proposals."""
        return self.construction.accepted == tr.PROPOSALS

    @property
    def opposed(self) -> bool:
        """Require opposing rankings at the shorter length before acceptance."""
        return self.construction.disagreement()

    @property
    def short_loss(self) -> float:
        """Compare directions at this construction's own shorter length on A."""
        return tr.difference(self.construction.loss, self.construction.pair)


Series = dict[State, Checkpoint]
Draws = tuple[Series, Series]
Keys = set[State]
Event = Callable[[Checkpoint], bool]


def select(draws: Draws, event: Event) -> tuple[Keys, Keys]:
    """Select states in P and S separately before intersecting their keys."""
    p, s = draws
    return ({k for k in p if event(p[k])}, {k for k in s if event(s[k])})


def overlap(p: Keys, s: Keys) -> tuple[int, int, int]:
    """Count the event in P, S and both at the same checkpoint."""
    return len(p), len(s), len(p & s)


class Run(NamedTuple):
    """Early mean contrasts on A and B, and the separate late contrast on B."""

    a: float
    b: float
    late: float


def trajectory(values: Mapping[int, tuple[float, float]]) -> Run:
    """Average the two early steps within one run before averaging runs."""
    if values.keys() != set(STEPS):
        raise ValueError(f"Expected a contrast pair at every step in {STEPS}")

    early = [values[step] for step in STEPS[:-1]]
    return Run(
        mean(x for x, _ in early), mean(y for _, y in early), values[STEPS[-1]][1]
    )


def runs(series: Series, cell: str) -> dict[int, Run]:
    """Keep runs with the same seed in different configurations separate."""
    by_seed: dict[int, dict[int, tuple[float, float]]] = {}
    for (name, seed, step), x in series.items():
        if name == cell:
            by_seed.setdefault(seed, {})[step] = x.a.transverse, x.b.transverse

    return {seed: trajectory(steps) for seed, steps in by_seed.items()}


def omit(runs: dict[int, Run], seed: int) -> float:
    """Leave one trajectory out of the early mean on B."""
    return mean(v.b for i, v in runs.items() if i != seed)


def sensitivity(draws: Draws, band: float) -> dict[str, tuple[Keys, Keys]]:
    """Reclassify the unrounded contrasts, holding the decisions on A fixed."""

    groups = {
        "joint": select(draws, lambda x: x.a.joint(band)),
        "accepted_joint": select(draws, lambda x: x.accepted and x.a.joint(band)),
        "order": select(draws, lambda x: x.a.order(band)),
    }

    groups["native"] = select(draws, lambda x: x.a.original < -band)
    return groups


def recurrence(draws: Draws, keys: Keys) -> tuple[int, ...]:
    """Count both ranking events at the same checkpoints within a configuration."""
    opposed, ordered = [], []
    for series in draws:
        opposed.append({k for k in keys if series[k].opposed})
        ordered.append({k for k in keys if series[k].a.order()})

    return len(keys), *overlap(*opposed), *overlap(*ordered)


def projection_fraction(gram: ArrayLike, off: ArrayLike, squared_norm: float) -> float:
    """Use the Gram matrix to find the fraction of squared action in the subspace."""
    g, z = np.asarray(gram, dtype=float), np.asarray(off, dtype=float)
    if z.ndim != 1 or not z.size or g.shape != (z.size, z.size):
        raise ValueError("Incompatible Gram matrix and projected coordinates")

    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(z)):
        raise ValueError("Non-finite Gram matrix or off-block projection")
    if not np.isfinite(squared_norm) or squared_norm <= 0:
        raise ValueError("Expected a positive squared action norm")

    if not np.array_equal(g, g.T) or np.linalg.eigvalsh(g)[0] <= 0:
        raise ValueError("Expected a symmetric positive definite Gram matrix")
    return float(z @ np.linalg.solve(g, z) / squared_norm)
