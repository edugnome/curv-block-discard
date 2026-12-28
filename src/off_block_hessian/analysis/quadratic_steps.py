"""Compare predictions along base updates and inspect block spectra."""

from dataclasses import dataclass
from math import inf, isclose, isfinite
from pathlib import Path
from statistics import median
from typing import NamedTuple

import numpy as np

from off_block_hessian.records.article import Record, read_study

METHODS = {"kfac": "exp11", "sgd": "exp11_sgd", "adam": "exp11_adam"}
STEPS = (0, 20, 60, 200, 600, 1500)
GRID = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)


class Agreement(NamedTuple):
    """Last passing fraction and the first subsequent failure, if any."""

    extent: float | None
    failure: float | None
    margin: float | None


def agreement(
    grid: np.ndarray, change: np.ndarray, prediction: np.ndarray, tolerance: float = 0.1
) -> Agreement:
    """Stop at the first prediction error that exceeds the tolerance times |Δloss|."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid relative tolerance")

    if not grid.size or grid.ndim != 1 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected an increasing grid of positive fractions")
    for vector in (grid, change, prediction):
        if vector.shape != grid.shape or not np.isfinite(vector).all():
            raise ValueError("Expected one finite observation per fraction")

    margins = np.abs(change - prediction) - tolerance * np.abs(change)
    failures = np.flatnonzero(margins > 0)
    if not failures.size:
        return Agreement(float(grid[-1]), None, None)

    index = failures[0]
    extent = float(grid[index - 1]) if index else None
    return Agreement(extent, float(grid[index]), float(margins[index]))


@dataclass(frozen=True)
class Probe:
    """Loss changes, predicted changes and curvature at one training update."""

    seed: int
    step: int
    baseline: float
    change: np.ndarray
    damped: np.ndarray

    penalty: float
    norm: float
    slope: float
    local: float
    secant: float

    maximum: float
    minimum: float
    relu_percent: float

    def prefix(self, model: str, tolerance: float = 0.1) -> Agreement:
        """Remove only the explicit penalty for q, keeping the recorded step."""
        grid = np.asarray(GRID)
        prediction = self.damped

        if model == "q":
            prediction = prediction - grid**2 * self.penalty / 2
        elif model != "m":
            raise ValueError(f"Unknown quadratic model: {model}")
        return agreement(grid, self.change, prediction, tolerance)

    def measurements(self) -> tuple[float, ...]:
        """Return whole-step quantities in the order used for seed summaries."""
        return (
            self.norm, self.slope, self.local, self.secant,
            self.maximum, self.minimum, self.relu_percent,
        )


def _probe(seed: int, data: Record, damping: float) -> Probe:
    """Recompute both curvatures and check the recorded model curve."""
    curve = data["curve_d0"]
    if tuple(point["t"] for point in curve) != GRID:
        raise ValueError("Incomplete step grid")

    terms = data["decomposition"]
    norm, slope = terms["norm_d0"], terms["g_dot_d0"]
    penalty = damping * norm**2
    if norm <= 0 or not isclose(penalty, terms["lambda_norm_d0_sq"]):
        raise ValueError("Invalid step norm or damping penalty")

    grid = np.asarray(GRID)
    change = np.array([point["dL"] for point in curve])
    damped = np.array([point["m"] for point in curve])
    expected = grid * slope + grid**2 * (terms["d0_H_d0"] + penalty) / 2

    if not np.allclose(damped, expected, rtol=1e-12, atol=1e-15):
        raise ValueError("Model curve disagrees with its linear and quadratic terms")
    local = terms["d0_H_d0"] / norm**2
    secant = 2 * (float(change[-1]) - slope) / norm**2

    sharpness = data["sharpness"]
    kinks = data["kinks"]
    (endpoint,) = (r for r in kinks["rows"] if r["t"] == 1)
    relu_percent = 100 * endpoint["relu_flips"] / kinks["n_relu"]

    return Probe(
        seed, data["step"], data["payoff"]["loss_theta"], change, damped,
        penalty, norm, slope, local, secant,
        sharpness["lambda_max"], sharpness["lambda_min"], relu_percent,
    )


def _trajectories(root: Path, study: str, seeds: tuple[int, ...]) -> list[Probe]:
    """Read the records for each individual training trajectory."""
    data = read_study(root, study)
    meta = data["meta"]
    if set(data["seeds"]) != {f"seed_{seed}" for seed in seeds}:
        raise ValueError(f"Unexpected seed cohort in {study}")

    if meta["damping"] != 1 or tuple(meta["t_grid"]) != GRID:
        raise ValueError(f"Inconsistent step protocol in {study}")
    result: list[Probe] = []

    for seed in seeds:
        probes = data["seeds"][f"seed_{seed}"]["probes"]
        if tuple(p["step"] for p in probes) != STEPS:
            raise ValueError(f"Unexpected updates in {study} for seed {seed}")
        result.extend(_probe(seed, p, meta["damping"]) for p in probes)

    return result


def step_measurements(root: Path) -> dict[str, list[Probe]]:
    """Group the main observations by optimiser, excluding the separate repeat."""
    seeds = (42, 43, 44)
    return {name: _trajectories(root, study, seeds) for name, study in METHODS.items()}


def _short_prefixes(
    probes: list[Probe], tolerance: float, *, cutoffs: tuple[float, ...] = (0.01, 0.05, 0.1)
) -> Record:
    """Count and summarise only defined damped extents at a given error tolerance."""
    extents = [p.prefix("m", tolerance).extent for p in probes]
    defined = [t for t in extents if t is not None]

    counts = {str(cut): sum(t <= cut for t in defined) for cut in cutoffs}
    centre = median(defined) if defined else None
    return dict(total=len(probes), defined=len(defined), at_most=counts, median=centre)


def _method_summary(probes: list[Probe]) -> Record:
    """Compare curvatures and undamped agreement within one optimiser."""
    late = [p for p in probes if p.step >= 200]
    extents = [p.prefix("q").extent for p in late]
    fractions = [p.penalty / (p.penalty + p.local * p.norm**2) for p in late]

    last = [p for p in probes if p.step == STEPS[-1]]
    final = [p.local / p.secant for p in last]
    local = float(np.mean([p.local for p in last]))
    secant = float(np.mean([p.secant for p in last]))

    ratios = [p.local / p.secant for p in probes if p.step >= 60]
    result: Record = dict(secant_below_local=sum(p.secant < p.local for p in probes))
    result["median_ratio_from_60"] = median(ratios)
    result["ratio_range_from_60"] = [min(ratios), max(ratios)]

    result["final_ratio_range"] = [min(final), max(final)]
    result["final_ratio_of_means"] = local / secant if secant else None

    result["late_penalty_fraction_range"] = [min(fractions), max(fractions)]
    result["late_q_at_most_0.1"] = sum(t is not None and t <= 0.1 for t in extents)
    result["late_q_at_least_0.5"] = sum(t is not None and t >= 0.5 for t in extents)
    return result


def _margins(probe: Probe) -> Record:
    """Report first failures and the spacing at the rounded baseline loss."""
    result: Record = {"seed": probe.seed, "step": probe.step}
    spacing = abs(float(np.spacing(np.float32(probe.baseline))))
    result["first_change"] = float(probe.change[0])

    for model in ("m", "q"):
        prefix = probe.prefix(model)
        result[model] = prefix._asdict()
        if prefix.margin is not None:
            result[model]["margin_in_spacings"] = prefix.margin / spacing

    return result


def _main_summary(methods: dict[str, list[Probe]]) -> Record:
    """Pool the main trajectories within the specified step windows and optimisers."""
    probes = [p for name in METHODS for p in methods[name]]
    from_20 = [p for p in probes if p.step >= 20]
    late = [p for p in from_20 if p.step >= 200]

    result: Record = {name: _method_summary(methods[name]) for name in METHODS}
    span = result["kfac"]["ratio_range_from_60"] + result["sgd"]["ratio_range_from_60"]
    result["kfac_sgd_ratio_range_from_60"] = [min(span), max(span)]

    tolerances = (0.05, 0.1, 0.2, 0.5)
    result["damped_from_20"] = _short_prefixes(from_20, 0.1, cutoffs=(0.25,))
    result["late_damped"] = {str(t): _short_prefixes(late, t) for t in tolerances}
    result["late_kfac"] = [_margins(p) for p in methods["kfac"] if p.step >= 200]
    result["below_negative_damping"] = sum(p.minimum < -1 for p in probes)

    return result


def step_summary(root: Path) -> Record:
    """Summarise tolerance sensitivity and keep the K-FAC repeat separate."""
    result = _main_summary(step_measurements(root))
    repeat = _trajectories(root, "exp11_kfac_seam", (42,))
    result["kfac_repeat"] = [_margins(p) for p in repeat]
    return result


def condition_number(minimum: float, maximum: float, damping: float) -> float:
    """Give the spectral ratio only when the shifted matrix is positive definite."""
    if minimum + damping <= 0:
        return inf
    return (maximum + damping) / (minimum + damping)


def block_spectra(root: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """Read the full and block Lanczos extrema for the single CIFAR-10 run."""
    study = read_study(root, "exp10")["resnet18"]["resnet18"]
    spectra: dict[str, dict[str, tuple[float, float]]] = {}

    for phase in ("init", "final"):
        sample = study[phase]["seeds"]["seed_42"]
        operators = {"full": sample["full"], **sample["blocks"]}
        spectra[phase] = {}

        for name, operator in operators.items():
            low, high = operator["lambda_min"], operator["lambda_max"]
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError(f"Invalid spectral range for {phase} {name}")
            spectra[phase][name] = low, high

    return spectra


def finite_conditions(root: Path) -> Record:
    """List only operators with a finite positive-definite ratio at each damping."""
    result: Record = {}
    for phase, spectra in block_spectra(root).items():
        result[phase] = {}

        for damping in (0.01, 0.1):
            result[phase][str(damping)] = {
                name: ratio for name, bounds in spectra.items()
                if isfinite(ratio := condition_number(*bounds, damping))
            }

    return result


def seed_statistics(probes: list[Probe], step: int) -> list[tuple[float, float]]:
    """Use population standard deviations across seeds at a single step."""
    data = np.asarray([p.measurements() for p in probes if p.step == step])
    return list(zip(data.mean(axis=0), data.std(axis=0), strict=True))
