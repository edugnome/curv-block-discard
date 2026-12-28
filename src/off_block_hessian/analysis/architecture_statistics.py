"""Compare the off-block Hessian fraction of residual and plain networks.

Each contrast subtracts the plain network's value from the residual network's.
Pairing at a fixed checkpoint and pairing at a given accuracy answer different
questions. To override the network names, pass ``resnet`` and ``plain`` as
keywords to the checkpoint comparisons or set them in ``Inversion``.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from off_block_hessian.analysis import bootstrap
from off_block_hessian.analysis.bootstrap import seed_number
from off_block_hessian.records.article import Record

Measure = Callable[[Record], float]
Match = tuple[str, str, float, float, float]


@dataclass(frozen=True)
class Architectures:
    """Names of the networks whose checkpoints share training seeds."""

    resnet: str = "resnet18"
    plain: str = "plain_resnet18"


@dataclass(frozen=True)
class Inversion(Architectures):
    """Checkpoint, minimum average increase in Phi and seed-bootstrap settings."""

    checkpoint: str = "final"
    min_mean_delta: float = 0.05
    n_boot: int = bootstrap.N_BOOT
    seed: int = bootstrap.RNG_SEED


_DEFAULT_INVERSION = Inversion()


def architecture_inversion(
    study: Record, criterion: Inversion = _DEFAULT_INVERSION
) -> Record:
    """Require positive paired differences on every shared seed and a minimum mean.

    Use the main Phi estimate at the specified label. With at least five paired
    seeds, also report a descriptive bootstrap percentile interval for the mean.
    """
    label = criterion.checkpoint
    names = (criterion.resnet, criterion.plain)

    missing = [f"{name}/{label}" for name in names if label not in study.get(name, {})]
    result: Record = {"pass": False, "missing": missing, "delta": {}, "n_seeds": 0}
    result.update(mean_delta=math.nan, ci_low=math.nan, ci_high=math.nan)
    if missing:
        return result

    residual, plain = (study[name][label]["seeds"] for name in names)
    common = sorted(residual.keys() & plain.keys(), key=seed_number)
    delta = {s: residual[s]["phi"] - plain[s]["phi"] for s in common}
    if not delta:
        return result

    values = np.asarray(list(delta.values()), dtype=float)
    mean = float(values.mean())
    result.update(delta=delta, n_seeds=len(values), mean_delta=mean)
    result["pass"] = bool(np.all(values > 0.0)) and mean >= criterion.min_mean_delta

    if len(values) >= 5:
        interval = bootstrap.mean_interval(values, criterion.n_boot, criterion.seed)
        result["ci_low"], result["ci_high"] = interval
    return result


def _mean_and_sd(values: np.ndarray) -> tuple[float, float]:
    """Return the sample spread only when at least two observations are available."""
    mean = float(values.mean()) if values.size else math.nan
    sd = float(values.std(ddof=1)) if values.size >= 2 else math.nan
    return mean, sd


def _estimate(sample: Sequence[float]) -> dict[str, float]:
    """Form the two-sided 95% Student interval with n - 1 degrees of freedom."""
    mean, sd = _mean_and_sd(np.asarray(sample, dtype=float))
    n = len(sample)
    result = dict(mean=mean, sd=sd, ci_low=math.nan, ci_high=math.nan)

    if n < 2:
        return result

    se = sd / math.sqrt(n)
    half = float(stats.t.ppf(0.975, df=n - 1)) * se if se > 0.0 else 0.0
    return dict(result, ci_low=mean - half, ci_high=mean + half)


def _shared_seed_means(runs: list[Record]) -> dict[str, float]:
    """Average repeated runs only for seeds paired in every run."""
    shared = set(runs[0]["delta"]) if runs else set()
    for run in runs[1:]:
        shared.intersection_update(run["delta"])

    means = {}
    for seed in sorted(shared, key=seed_number):
        values = np.asarray([run["delta"][seed] for run in runs], dtype=float)
        means[seed] = float(values.mean())
    return means


def replicated_inversion(
    bundles: Sequence[Record], *, checkpoint: str = "final", **models: str
) -> Record:
    """Estimate the effect across repeats of the same training protocol.

    The pooled interval treats runs as independent. Runs with the same seed
    share initialisation and data order, so also form an interval over their
    per-seed averages. Each run keeps its own criterion and verdict.
    """
    names = Architectures(**models)
    criterion = Inversion(names.resnet, names.plain, checkpoint, n_boot=0)

    runs = [architecture_inversion(study, criterion) for study in bundles]
    missing = [item for run in runs for item in run["missing"]]

    usable = [] if missing else runs
    pooled = [delta for run in usable for delta in run["delta"].values()]
    means = _shared_seed_means(usable)
    paired = _estimate(list(means.values()))

    result: Record = dict(missing=missing, per_bundle=runs, n=len(pooled))
    result.update(_estimate(pooled))
    result.update(per_seed_mean=means, n_seeds=len(means))
    result.update(ci_low_seeds=paired["ci_low"], ci_high_seeds=paired["ci_high"])
    return result


def phi_estimate(payload: Record, probes: str) -> float:
    """Prefer the specified probe count, falling back to the main estimate."""
    by_probes = payload.get("phi_by_probes")
    if by_probes and probes in by_probes:
        return float(by_probes[probes])
    return float(payload["phi"])


def _checkpoints(entries: Record, seed: str) -> Record:
    """Select the available checkpoints for a seed in the recorded order."""

    return {
        label: entry["seeds"][seed]
        for label, entry in entries.items()
        if seed in entry["seeds"]
    }


def _matches(
    plain: Record, residual: Record, tol: float, value: Measure
) -> list[Match]:
    """Match one seed by absolute accuracy difference, allowing repeated matches."""
    if not residual:
        return []

    pairs: list[Match] = []
    for label, target in plain.items():
        if label == "init":
            continue
        accuracy = target["test_acc"]

        best = min(residual, key=lambda k: abs(residual[k]["test_acc"] - accuracy))
        matched = residual[best]["test_acc"]
        if abs(matched - accuracy) > tol:
            continue

        delta = value(residual[best]) - value(target)
        pairs.append((label, best, accuracy, matched, delta))

    return pairs


def accuracy_matched_delta(
    study: Record, *, value: Measure, tol: float = 0.02, **models: str
) -> Record:
    """Compare a scalar at checkpoints of similar test accuracy within each seed.

    For every plain checkpoint except initialisation, take the nearest residual
    checkpoint, including initialisation. Ties go to the first recorded match.
    Keep distances at most ``tol`` in accuracy fractions. Each pair contains
    the two labels, both accuracies (plain first) and the residual-minus-plain
    contrast. Average within seed before giving each matched seed equal weight.
    """
    names = Architectures(**models)
    residual, plain = study[names.resnet], study[names.plain]

    seeds = {seed for entry in plain.values() for seed in entry["seeds"]}
    pairs: dict[str, list[Match]] = {}
    means: dict[str, float] = {}

    for seed in sorted(seeds, key=seed_number):
        targets = _checkpoints(plain, seed)
        candidates = _checkpoints(residual, seed)
        matches = _matches(targets, candidates, tol, value)
        pairs[seed] = matches

        if matches:
            means[seed] = sum(p[4] for p in matches) / len(matches)

    result: Record = dict(pairs=pairs, per_seed_mean=means, n_seeds=len(means))
    result.update(_estimate(list(means.values())))
    result["n_pairs"] = sum(map(len, pairs.values()))
    return result


def accuracy_matched_delta_phi(
    study: Record, *, tol: float = 0.02, probes: str = "300", **models: str
) -> Record:
    """Estimate the paired Phi contrast between checkpoints matched by accuracy."""

    def estimate(payload: Record) -> float:
        """Read Phi at the requested probe budget for both networks."""
        return phi_estimate(payload, probes)

    return accuracy_matched_delta(study, value=estimate, tol=tol, **models)


def same_label_delta_phi(
    study: Record, *, probes: str = "300", **models: str
) -> dict[str, Record]:
    """Summarise paired Phi differences at each common label, including initialisation."""
    names = Architectures(**models)
    residual, plain = study[names.resnet], study[names.plain]

    result = {}
    for label, entry in plain.items():
        if label not in residual:
            continue

        left, right = residual[label]["seeds"], entry["seeds"]
        shared = sorted(left.keys() & right.keys(), key=seed_number)

        deltas = [
            phi_estimate(left[s], probes) - phi_estimate(right[s], probes)
            for s in shared
        ]
        mean, sd = _mean_and_sd(np.asarray(deltas, dtype=float))

        result[label] = dict(mean=mean, sd=sd, n=len(deltas), deltas=deltas)

    return result
