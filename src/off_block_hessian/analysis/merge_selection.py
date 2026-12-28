"""Compare single-merge decisions among adjacent stages or all group pairs."""

from collections.abc import Iterable, Mapping
from itertools import combinations
from math import fsum, isfinite
from typing import NamedTuple

from off_block_hessian.records.article import Record

Pair = tuple[str, str]
GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")
ADJACENT = tuple(zip(GROUPS[1:4], GROUPS[2:5], strict=True))
PAIRS = tuple(combinations(GROUPS, 2))
DOMAINS = {"inner3": ADJACENT, "all15": PAIRS}


class Comparison(NamedTuple):
    """Measured and forecast gains by pair, and decisions by candidate set."""

    pairs: dict[Pair, Record]
    choices: dict[str, Record]


class Choice(NamedTuple):
    """All maximisers, the top score gap and the range of forgone reductions."""

    winners: tuple[Pair, ...]
    margin: float
    loss_range: tuple[float, float]


def best_choices(scores: Mapping[Pair, float], gains: Mapping[Pair, float]) -> Choice:
    """Measure loss against the best gain in the same set, retaining exact ties."""
    if len(scores) < 2 or scores.keys() != gains.keys():
        raise ValueError("Expected at least two candidates and matching gain keys")
    if not all(isfinite(x) for x in (*scores.values(), *gains.values())):
        raise ValueError("Non-finite score or gain")

    ranked = sorted(scores.values(), reverse=True)
    winners = tuple(sorted(k for k, v in scores.items() if v == ranked[0]))
    optimum = max(gains.values())
    losses = [optimum - gains[k] for k in winners]
    return Choice(winners, ranked[0] - ranked[1], (min(losses), max(losses)))


def common_pair(choices: Iterable[Choice]) -> Pair:
    """Report one merge only if every seed has the same unique winner."""
    winners = {choice.winners for choice in choices}
    if len(winners) != 1 or len(next(iter(winners))) != 1:
        raise ValueError("Expected one shared, untied merge")
    return winners.pop()[0]


def _order(scores: Mapping[Pair, float]) -> str:
    """List score levels from highest to lowest, grouping equal scores at one level."""
    levels: dict[float, list[str]] = {}
    for key, value in scores.items():
        levels.setdefault(value, []).append("+".join(key))

    return ">".join("=".join(sorted(levels[x])) for x in sorted(levels, reverse=True))


def _selected(pairs: dict[Pair, Record], choice: Choice) -> Record:
    """Bound the gains and errors of all profile-selected merges."""
    selected = [pairs[k] for k in choice.winners]
    result = dict(selected_profile_gain=selected[0]["profile_gain"])
    for field in ("gain", "profile_error", "profile_abs_error"):
        values = [row[field] for row in selected]

        label = "selected_" + field.removeprefix("profile_")
        result[label + "_min"] = min(values)
        result[label + "_max"] = max(values)
    return result


def _rankings(pairs: dict[Pair, Record], pool: tuple[Pair, ...]) -> Record:
    """Rank by raw products even when zero off-block mass erases forecast gaps."""
    gains = {k: pairs[k]["gain"] for k in pool}
    selectors = ("gain", "profile_weight", "coupling", "size_weight", "gain_per_entry")
    result: Record = {}

    for field in selectors:
        scores = {k: pairs[k][field] for k in pool}
        choice = best_choices(scores, gains)
        label = field.removesuffix("_weight")
        result[label + "_best"] = "|".join("+".join(k) for k in choice.winners)

        result[label + "_margin"] = choice.margin
        if field != "gain":
            lo, hi = choice.loss_range
            result[label + "_regret_min"] = lo
            result[label + "_regret_max"] = hi

        if field in ("gain", "profile_weight"):
            result[label + "_order"] = _order(scores)
        if field == "profile_weight":
            result.update(_selected(pairs, choice))

    result["first_equal"] = result["gain_best"] == result["profile_best"]
    result["order_equal"] = result["gain_order"] == result["profile_order"]
    forecast = sorted((pairs[k]["profile_gain"] for k in pool), reverse=True)
    result["profile_gain_margin"] = forecast[0] - forecast[1]
    return result


def _errors(pairs: dict[Pair, Record], domain: str) -> Record:
    """Recompute errors with early neighbours omitted and the predictions held fixed."""
    pool = DOMAINS[domain]
    result = {}
    for rule in ("profile", "uniform", "size"):
        column = "mae" if rule == "profile" else rule + "_mae"

        errors = [abs(pairs[k]["gain"] - pairs[k][rule + "_gain"]) for k in pool]
        result[column] = fsum(errors) / len(pool)

    omitted = ADJACENT[:1] if domain == "inner3" else ADJACENT[:2]
    excluded = fsum(pairs[k]["profile_abs_error"] for k in omitted)
    kept = [pairs[k]["profile_abs_error"] for k in pool if k not in omitted]
    result["omitted_contribution"] = excluded / len(pool)
    result["mae_without"] = fsum(kept) / len(kept)

    return result


def _substitutions(pairs: dict[Pair, Record]) -> Record:
    """Compare the residual fractions after two merges; positive favours the latter."""
    result = {}
    stages = zip(("12", "23", "34"), ADJACENT, strict=True)
    for (u, a), (v, b) in combinations(stages, 2):
        first, second = pairs[a], pairs[b]

        observed = first["phi_after"] - second["phi_after"]
        control = first["profile_phi_after"] - second["profile_phi_after"]
        result[f"contrast_{u}_{v}"] = observed
        result[f"control_{u}_{v}"] = control
        result[f"residual_{u}_{v}"] = observed - control

    return result


def choices(pairs: dict[Pair, Record], domain: str) -> Record:
    """Compare selectors and predictions on a single candidate set."""
    pool = DOMAINS[domain]
    peak = max(row["gain"] for row in pairs.values())
    adjacent = any(pairs[k]["gain"] == peak for k in ADJACENT)
    row = dict(domain=domain, n_candidates=len(pool), global_best_in_inner=adjacent)

    row.update(_rankings(pairs, pool))
    row.update(_errors(pairs, domain))
    if domain == "inner3":
        row.update(_substitutions(pairs))
    return row


def network_contrasts(residual: Comparison, plain: Comparison) -> None:
    """Attach ResNet minus Plain residuals and Plain minus ResNet errors once."""
    for key, row in residual.pairs.items():
        other = plain.pairs[key]
        row["delta_phi_r_p"] = row["phi_after"] - other["phi_after"]
        row["delta_control_r_p"] = row["profile_phi_after"] - other["profile_phi_after"]

        row["delta_abs_error_p_r"] = (
            other["profile_abs_error"] - row["profile_abs_error"]
        )

    for domain, pool in DOMAINS.items():
        row = residual.choices[domain]
        for field in ("mae", "mae_without", "omitted_contribution"):
            row[f"delta_{field}_p_r"] = plain.choices[domain][field] - row[field]

        shifts = [residual.pairs[k]["delta_abs_error_p_r"] for k in pool]
        row["n_error_p_gt_r"] = sum(v > 0 for v in shifts)
        row["n_error_p_lt_r"] = sum(v < 0 for v in shifts)
        row["n_error_ties"] = shifts.count(0.0)
