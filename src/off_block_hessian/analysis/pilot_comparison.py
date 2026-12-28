"""Compare isolated and conditional effects across the initial and paired studies."""

import math
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from numpy.typing import ArrayLike

from off_block_hessian.analysis.pilot import DRAWS, EPS, Case, Effects, coverage, gates
from off_block_hessian.analysis.pilot_ablation import ARMS, Ablation, effects
from off_block_hessian.analysis.transfer import difference, winner
from off_block_hessian.records.article import Record, State, States, paired_states

Series = dict[str, States]


def main_series(root: Path) -> Series:
    """Keep the two draws paired by architecture, dataset, seed and step."""
    series = {d: paired_states(root, d) for d in DRAWS.values()}
    if series["P"].keys() != series["S"].keys():
        raise ValueError("The two constructions cover different checkpoints")

    for states in series.values():
        for record in states.values():
            _check_gates(record["a"])
    return series


def _check_gates(construction: Record) -> None:
    """Recompute all four decisions from the construction minibatch."""
    loss, = construction["reads"]
    models = construction["models"]
    base = models["base"]

    for arm in ("full", "rest", "rest_F", "full_B"):
        trial = models[arm]
        tests = gates(
            trial["norm"], base["norm"], trial["model"], base["model"], loss[arm], loss["base"],
        )

        if tests != construction["gates"][arm]:
            raise ValueError(f"Invalid paired acceptance decision for {arm}")


def _effects(record: Record) -> Effects:
    """Measure all component changes on the construction minibatch only."""
    loss, = record["a"]["reads"]
    return Effects(*(loss[a] - loss["base"] for a in ARMS))


def shorter_pair(construction: Record) -> tuple[str, str]:
    """Select the native arm and its rescaled competitor at the shorter length."""
    if construction["control"]["f_norm"] <= construction["control"]["b_norm"]:
        return "full", "rest_F"
    return "full_B", "rest"


def example_diagnostics(construction: Record) -> Record:
    """Report the action norms, projection status and decisions for one draw."""
    geometry = construction["geometry"]
    decisions = construction["gates"]
    both = all(decisions[k]["accepted"] for k in ("full", "rest"))

    return dict(
        off_norm=geometry["residual_norms"]["off"], hessian_action_norm=geometry["hd_norm"],
        estimated_fraction=coverage(geometry), both_accepted=both,
        shorter=construction["scales"]["shorter"],
    )


def counts(
    initial: dict[Case, Ablation], series: Series, eps: float = EPS,
) -> dict[str, Counter[str]]:
    """Count both pilot draws but intersect the main draws at each checkpoint."""

    p, s = series["P"], series["S"]
    earlier = [effects(v.unit).events(eps) for v in initial.values()]
    left = {k: _effects(v).events(eps) for k, v in p.items()}
    right = {k: _effects(v).events(eps) for k, v in s.items()}

    shared = [left[k] & right[k] for k in left]
    groups = dict(initial=earlier, P=list(left.values()), S=list(right.values()), both=shared)
    return {name: Counter(event for row in rows for event in row) for name, rows in groups.items()}


def projected_fraction(gram: ArrayLike, coordinates: ArrayLike, energy: float) -> float:
    """Use the Gram solve for the orthogonal projection's share of total energy."""
    if energy <= 0 or not math.isfinite(energy):
        raise ValueError("Expected positive off-block energy")
    s = np.asarray(coordinates, dtype=float)
    return float(s @ np.linalg.solve(np.asarray(gram), s) / energy)


def _coupling(states: States, effects: dict[State, Effects]) -> Record:
    """Stratify preferences by the largest estimated pairwise coupling."""
    groups: dict[str, list[float]] = {"below_one": [], "at_least_one": []}

    for key, record in states.items():
        couplings = record["a"]["geometry"]["coupling"]
        largest = max(v["value"] for v in couplings)
        groups["below_one" if largest < 1 else "at_least_one"].append(effects[key].conditional)

    result = {}
    for name, gaps in groups.items():
        full = sum(v < -EPS for v in gaps)
        rest = sum(v > EPS for v in gaps)
        result[name] = dict(full=full, rest=rest, unresolved=len(gaps) - full - rest)

    return result


def _range(values: list[float]) -> Record:
    """Report the minimum, maximum and median of the observed ratios."""
    return dict(minimum=min(values), maximum=max(values), median=median(values))


def action_errors(states: States) -> Record:
    """Stratify relative action errors by native preference, including unresolved losses."""
    groups: dict[str, list[float]] = {"full": [], "rest": [], "unresolved": []}
    for record in states.values():
        construction = record["a"]
        geometry = construction["geometry"]

        loss, = construction["reads"]
        preferred = winner(difference(loss), EPS)
        error = geometry["residual_norms"]["off"] / geometry["hd_norm"]
        groups["rest" if preferred == "remainder" else preferred].append(error)

    errors = [value for group in groups.values() for value in group]
    result = _range(errors)
    result["above_half"] = sum(v > 0.5 for v in errors)
    for name, subset in groups.items():
        result[name] = dict(count=len(subset), median=median(subset) if subset else None)

    return result


def _actions(states: States, reduced: States) -> tuple[Record, set[State], set[State]]:
    """Measure direction errors and compare the two projection formulae."""
    if states.keys() != reduced.keys():
        raise ValueError("Different checkpoints in losses and reduced systems")

    estimates, exact, ratios = {}, [], {}
    for key, record in states.items():
        construction = record["a"]
        geometry = construction["geometry"]
        system = reduced[key]

        estimate = coverage(geometry)
        if estimate is not None:
            estimates[key] = estimate

        energy = geometry["coverage"]["denominator"]
        exact.append(projected_fraction(system["G"], system["projections"]["off"], energy))
        f, b = shorter_pair(construction)
        displacement = system["displacements"]
        ratios[key] = displacement[f] / displacement[b]

    effects = {k: _effects(v) for k, v in states.items()}
    shorter = {k for k, r in ratios.items() if r < 1}

    result = dict(
        action_error=action_errors(states),
        estimated_fraction=_range(list(estimates.values())),
        projected_fraction=_range(exact), coupling=_coupling(states, effects),
    )

    result["displacement_ratio"] = _range(list(ratios.values()))
    result["displacement_ratio"]["below_one"] = len(shorter)
    result["estimated_fraction"]["resolved"] = len(estimates)
    return result, set(estimates), shorter


def comparison_summary(root: Path, initial: dict[Case, Ablation], series: Series) -> Record:
    """Evaluate tolerance sensitivity, projection checks and between-draw agreement."""

    results: Record = {}
    screens, shorter = {}, {}
    for draw, states in series.items():
        reduced = paired_states(root, draw, reduced=True)
        results[draw], screens[draw], shorter[draw] = _actions(states, reduced)

    results["resolved_in_both"] = len(screens["P"] & screens["S"])
    results["shorter_in_both"] = len(shorter["P"] & shorter["S"])
    totals = counts(initial, series)

    for draw, states in series.items():
        events = totals[draw]
        overlap = events["isolated_harm"] + events["conditional_gain"] - len(states)
        results[draw]["minimum_overlap"] = max(0, overlap)

        others = events["negative_interaction"] - events["sign_change"]
        results[draw]["other_negative_interactions"] = others

    p, s = series["P"], series["S"]
    gaps = [(_effects(p[k]).conditional, _effects(s[k]).conditional) for k in p]
    sensitivity = {}
    for eps in (0.0, EPS, 1e-3, 1e-2):
        events_by_group = counts(initial, series, eps)

        only = {k: v["only_full"] for k, v in events_by_group.items()}
        weak = {k: v["only_full_weak"] for k, v in events_by_group.items()}
        opposite = sum(min(a, b) < -eps and max(a, b) > eps for a, b in gaps)
        sensitivity[str(eps)] = dict(only_full=only, weak=weak, opposite_preferences=opposite)

    results["sensitivity"] = sensitivity
    return results
