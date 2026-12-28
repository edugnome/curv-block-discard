"""Summarise the comparisons reported alongside the tables in the supplement."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median

from off_block_hessian.analysis import architecture_statistics as architecture
from off_block_hessian.analysis import decoder_statistics, profiles, profiles_training
from off_block_hessian.analysis import training_statistics as training
from off_block_hessian.analysis.validity import _rel_err, validity_radius
from off_block_hessian.records.article import Record

from .config import DataPaths
from .manifests import load_studies

_IMAGE_STUDIES = ("exp8", "exp8_a1_width", "exp8_a1_imagenet32")
# The Cars protocol fixed this coupling threshold across refreshes.
_THRESHOLD = 0.1


def reference_comparison(cell: Record) -> Record:
    """Compare a three-seed image checkpoint with its two off-block references.

    Use the recorded mean for strict inequalities after checking its consistency.
    Form the profile reference within each seed, before averaging.
    """
    seeds = cell["seeds"]
    if len(seeds) != 3:
        raise ValueError("Expected three training seeds per image checkpoint")

    try:
        for run in seeds.values():
            if any(type(n) is not int or n <= 0 for n in run["group_sizes"]):
                raise ValueError("Group sizes must be positive integers")

        observed = float(cell["phi_mean"])
        stats = profiles.recorded_profile(seeds, observed)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete profile measurement: {exc}") from exc

    size, profile = stats["null"], stats["sep"]
    below = sum(run["phi"] < size for run in seeds.values())

    result = dict(size_reference=size, profile_reference=profile, phi=observed)
    result.update(between=size < observed < profile, seeds_below_size=below)
    result.update(profile_minus_size=profile - size, excess_over_size=observed - size)
    return dict(result, excess_over_profile=observed - profile)


def _phi_cells_by_weight_state(studies: dict[str, Record]) -> Record:
    """Keep trained convolutional cells apart from random, mixed and frozen weights."""
    cells = {}
    finals = []
    random = len(studies["exp9"].keys() - {"meta"})

    for name in _IMAGE_STUDIES:
        for model, checkpoints in studies[name].items():
            if model == "meta":
                continue

            random += "init" in checkpoints
            for label in ("mid", "final"):
                cell = reference_comparison(checkpoints[label])
                cells[f"{name}/{model}/{label}"] = cell

                if label == "final" and model.startswith("resnet"):
                    finals.append(cell)

    ranges = {}
    for key in ("phi", "size_reference"):
        values = [cell[key] for cell in finals]
        ranges[key] = [min(values), max(values)]

    frozen = [row for key, row in studies["exp9_a3_llm"].items() if key != "meta"]
    below = sum(r["phi"] < r["profile_reference"] for r in cells.values())
    below += sum(r["phi"]["mean"] < profiles.profile(r["seeds"])["sep"] for r in frozen)

    counts = dict(trained=len(cells) + len(frozen), trained_below_profile=below)
    counts.update(random_init=random, fresh_head=len(studies["exp8_a2"].keys() - {"meta"}))
    counts.update(cnn_mid_final=len(cells), between=sum(r["between"] for r in cells.values()))
    counts["seeds_below_size"] = sum(r["seeds_below_size"] for r in cells.values())
    return dict(counts=counts, comparisons=cells, resnet_final_ranges=ranges)


def _image_comparison(study: Record) -> Record:
    """Pair final off-block fractions by seed and report mean accuracies as fractions."""
    result = architecture.architecture_inversion(study)
    accuracy = {}

    for model in profiles.ARCHITECTURES:
        samples = study[model]["final"]["seeds"].values()
        accuracy[model] = mean(run["test_acc"] for run in samples)

    return dict(delta_phi=result["delta"], accuracy=accuracy)


def _schedule_contrast(studies: dict[str, Record]) -> Record:
    """Compare the long-run mean at 300 probes with individual short-run finals."""
    long = studies["exp8_a1_long"]["resnet18"]["final"]["seeds"]
    estimate = mean(run["phi_by_probes"]["300"] for run in long.values())
    short: list[float] = []

    for name in ("exp8", "exp8_a1_v2"):
        runs = studies[name]["resnet18"]["final"]["seeds"]
        short.extend(run["phi"] for run in runs.values())
    low, high = min(short), max(short)
    return dict(long_mean=estimate, short_min=low, short_max=high, above_all=estimate > high)


def remainder_fraction(record: Record) -> float:
    """Return the squared norm of the pooled remainder relative to the full operator."""
    norms = record["diag_frob_by_granularity"]["layer"]
    diagonal = math.fsum(v**2 for v in norms.values())
    phi = record["phi_by_granularity"]["layer"]
    return norms["rest"] ** 2 * (1 - phi) / diagonal


def _groups(seeds: Record) -> dict[str, int]:
    """Count diagonal blocks at each partition and require agreement across seeds."""
    counts: dict[str, int] = {}
    for run in seeds.values():
        norms = dict(stage=run["diag_frob"], **run["diag_frob_by_granularity"])
        observed = {name: len(row) for name, row in norms.items()}

        if counts and observed != counts:
            raise ValueError("Group counts differ between seeds")
        counts = observed
    return counts


def _regrouping(studies: dict[str, Record]) -> Record:
    """Count reversals under the non-nested block partition and measure remainder mass."""
    fresh = studies["exp8_a2_gran_v3"]["resnet50"]["init"]["seeds"]
    restored = studies["exp8_a1_long_gran_m3000"]
    counts = {name: _groups(restored[name]["final"]["seeds"]) for name in profiles.ARCHITECTURES}

    counts["resnet50"] = _groups(fresh)
    reversals = sum(r["phi_by_granularity"]["block"] < r["phi"] for r in fresh.values())
    remainder = mean(remainder_fraction(r) for r in fresh.values())
    return dict(groups=counts, block_below_stage=reversals, layer_remainder_fraction=remainder)


def acceptance_shares(decisions: Record) -> tuple[float | None, float | None]:
    """Give acceptance rates at and between refreshes, each over its own proposals."""
    n = decisions["refreshes"]
    other = decisions["proposed"] - n
    at = decisions["at_refresh"] / n if n else None
    return at, decisions["between"] / other if other else None


def _coupling_extremes(seeds: Record, threshold: float) -> Record:
    """Locate all ties for the largest coupling, retaining both directions."""
    largest = -math.inf
    locations: list[tuple[str, int, str]] = []
    excluded = 0

    for seed, run in seeds.items():
        for record in run["cross_term"]:
            for pair, values in record["pairs"].items():
                coupling = values["coupling"]
                excluded += coupling <= threshold

                if coupling > largest:
                    largest, locations = coupling, []
                if coupling == largest:
                    locations.append((seed, record["step"], pair))

    return dict(maximum=largest, locations=locations, threshold=threshold, at_or_below=excluded)


def _corrections(method: Record, decisions: Record) -> Record:
    """Flag negative reference gaps while keeping all refreshes in the summary."""
    seeds = method["seeds"]
    refreshes = [row for run in seeds.values() for row in run["model_decrease"]]
    at, between = acceptance_shares(decisions)

    negative = [
        (seed, row["step"]) for seed, run in seeds.items()
        for row in run["model_decrease"] if row["m_kfac"] < row["m_newton"]
    ]

    result: Record = dict(acceptance_at_refresh=at, acceptance_between_refreshes=between)
    result.update(negative_reference_gap=negative, coupling=_coupling_extremes(seeds, _THRESHOLD))
    result["median_base_score"] = median(r["m_kfac"] for r in refreshes)
    result["median_proposal_score"] = median(r["m_proposal"] for r in refreshes)
    return result


def _payoff(study: Record, stats: Record) -> Record:
    """Use the training summary's bootstrap and nominal rank test in the joint decision."""
    criterion = training.Payoff()
    arm = stats[criterion.overlay]
    gap, pooled = arm["gap"], arm["pooled"]
    result = training._paired_training(study, criterion)

    result["gap_closed"] = dict(median=gap["median"], ci_low=gap["interval"][0])
    result["spearman"] = dict(rho=pooled["rho"], p=pooled["nominal_p"])

    # The numerical test takes NaN for an undefined rank; strict JSON uses null.
    rank = {key: math.nan if v is None else v for key, v in result["spearman"].items()}
    checks = training._payoff_checks(dict(result, spearman=rank), criterion)
    times = result["epochs_to_target_median"]

    # Infinite times mark censored runs.
    censored = {key: not math.isfinite(value) for key, value in times.items()}
    result["epochs_to_target_median"] = {
        key: None if censored[key] else t for key, t in times.items()
    }

    result["pass"] = all(checks.values())
    return dict(result, checks=checks, censored=censored)


def _criteria(studies: dict[str, Record], stats: Record) -> Record:
    """Report the outcome of each of the four criteria independently."""
    inversion = architecture.architecture_inversion(studies["exp8"])
    image = {key: inversion[key] for key in ("delta", "mean_delta", "pass")}
    payoff = _payoff(studies["exp7"], stats)

    stability = training.refresh_stability(studies["exp7"])
    overlap = decoder_statistics.decoder_overlap(studies["exp9"], studies["exp9_a3_llm"])
    return dict(architecture=image, correction=payoff, eigenbasis=stability, decoder=overlap)


def extreme_blocks(blocks: Record, damping: str = "0.01") -> tuple[str, str]:
    """Name the blocks with largest and smallest mean shifted condition numbers."""
    ratios = {name: row["kappa"][damping]["mean"] for name, row in blocks.items()}
    return max(ratios, key=ratios.__getitem__), min(ratios, key=ratios.__getitem__)


def _check_extent(probe: Record, tolerance: float) -> float:
    """Check the stored prefix using the measurement rule before varying tolerance."""
    curve = probe["curve_d0"]
    points = [dict(t=p["t"], rel_err=_rel_err(p["dL"], p["m"])) for p in curve]
    extent = validity_radius(points, tolerance)
    stored = probe["t_star"]

    if extent != stored and not (math.isnan(extent) and math.isnan(stored)):
        raise ValueError(f"Inconsistent validity extent at step {probe['step']}")
    return extent


def _extent_summary(arm: Record) -> Record:
    """Compare early and late extents and distinguish first-point failures."""
    tolerance = arm["meta"]["tolerance"]
    by_step: dict[int, list[float]] = {}
    failures = []

    thresholds = sorted({0.05, tolerance})
    for seed, run in arm["seeds"].items():
        for probe in run["probes"]:
            step = probe["step"]
            extent = _check_extent(probe, tolerance)

            if math.isfinite(extent):
                by_step.setdefault(step, []).append(extent)

            if step < 200:
                continue
            first, second = probe["curve_d0"][:2]

            for tol in thresholds:
                if first["rel_err"] > tol:
                    failure = dict(seed=seed, step=step, tolerance=tol)
                    failures.append(dict(failure, second_passes=second["rel_err"] <= tol))

    def centre(steps: tuple[int, ...]) -> float | None:
        """Compute extents for non-empty grid prefixes."""
        values = [t for step in steps for t in by_step.get(step, [])]
        return median(values) if values else None

    early, late = centre((20, 60)), centre((600, 1500))
    ratio = early / late if early is not None and late else None
    return dict(early=early, late=late, ratio=ratio, first_failures=failures)


def _calibration(root: Path) -> Record:
    """Reconstruct the initial damping decision from the retained trial summary."""
    path = root / "data/study/damping.json"
    summary: Record = json.loads(path.read_bytes())

    for trial in summary["trials"]:
        fraction = trial["positive_model_fraction"]
        ratios = trial["recorded_ratios"]
        trial["accepted"] = training.damping_screen(fraction, ratios)
    return summary


def summary(root: Path, training_stats: Record | None = None) -> Record:
    """Return unrounded comparisons, keeping the K-FAC repeat separate."""
    studies = load_studies(DataPaths(root / "data" / "reporting"))
    study = studies["exp7"]
    if training_stats is None:
        training_stats = profiles_training.training(study)

    result = _phi_cells_by_weight_state(studies)
    result["imagenet32"] = _image_comparison(studies["exp8_a1_imagenet32"])
    result["schedule"] = _schedule_contrast(studies)
    result["regrouping"] = _regrouping(studies)
    result["toy_extremes"] = profiles.toy_extremes(studies["exp9"])

    result["criteria"] = _criteria(studies, training_stats)
    result["damping_screen"] = _calibration(root)

    result["corrections"] = {
        name: _corrections(study[name], training_stats[name]["decisions"])
        for name in profiles_training.CORRECTED
    }

    arms = ("exp11", "exp11_sgd", "exp11_adam", "exp11_kfac_seam")
    result["extents"] = {name: _extent_summary(studies[name]) for name in arms}
    spectra = studies["exp10"]["resnet18"]["resnet18"]
    result["condition_extremes"] = {k: extreme_blocks(v["blocks"]) for k, v in spectra.items()}
    return result
