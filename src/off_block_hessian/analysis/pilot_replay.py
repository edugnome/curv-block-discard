"""Repeated endpoints and basis sensitivity at fixed and recomputed radii."""

import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import NamedTuple

from off_block_hessian.analysis import pilot
from off_block_hessian.analysis.pilot import Case, Contrast
from off_block_hessian.analysis.pilot_ablation import ARMS, Ablation, Trials, comparison
from off_block_hessian.records.article import Record

MAPS = ("F32", "S64", "Q64")
RADII = ("half_lower", "lower", "middle", "upper")
FIXED = tuple("original_" + name for name in RADII)
LABELS = ("unit", *RADII, *FIXED)

MAP_PAIRS = (("F32", "Q64"), ("S64", "Q64"), ("F32", "S64"))
Conditions = dict[tuple[str, str], Trials]
ComparisonRows = dict[tuple[str, str], Record]
PREFERENCES = {-1: "full", 0: "unresolved", 1: "rest"}


class FollowUp(NamedTuple):
    """Native comparisons at both matched lengths and repeatability statistics."""
    lower: dict[Case, Contrast]
    upper: dict[Case, Contrast]
    diagnostics: Record


def _endpoint(fields: Record) -> Record:
    """Recompute the acceptance decision and the applied change from one trial."""
    quantities: tuple[str, ...] = ("scale", "target", "norm", "displacement", "base_norm", "model")
    quantities += ("base_model", "base_loss", "loss", "delta", "applied", "spread")
    trial: Record = {k: float(fields[k]) for k in quantities}

    if not all(map(math.isfinite, trial.values())) or not 0 <= trial["spread"] <= 1e-5:
        raise ValueError("Invalid follow-up loss or repeat spread")
    if trial["target"] <= 0 or not math.isclose(trial["target"], trial["norm"], rel_tol=1e-5):
        raise ValueError("Incorrect realised correction length")

    tests = pilot.gates(
        trial["displacement"], trial["base_norm"], trial["model"], trial["base_model"],
        trial["loss"], trial["base_loss"],
    )
    trial["gates"] = tests

    reason = tests["rejected_by"] or "accepted"
    if fields["accepted"] != str(tests["accepted"]) or fields["reason"] != reason:
        raise ValueError("Inconsistent acceptance decision in the follow-up")

    delta = trial["loss"] - trial["base_loss"]
    if trial["delta"] != delta or trial["applied"] != (delta if tests["accepted"] else 0):
        raise ValueError("Inconsistent loss or fallback in the follow-up")

    return trial


def _check_radii(groups: Conditions) -> None:
    """Recover all matched radii from either this map or the native map."""
    if groups.keys() != {(version, label) for version in MAPS for label in LABELS}:
        raise ValueError("Missing or unknown follow-up condition")

    reference = groups["F32", "unit"]["full"]["base_loss"]
    for (version, label), pair in groups.items():
        arms = ARMS if label == "unit" else ("full", "rest")
        if pair.keys() != set(arms) or any(t["base_loss"] != reference for t in pair.values()):
            raise ValueError("Incomplete comparison or inconsistent reference loss")

        unit = groups[version, "unit"]
        if label == "unit":
            if any(t["scale"] != 1 for t in unit.values()):
                raise ValueError("Rescaled unit endpoint")
            continue

        source = groups["F32", "unit"] if label in FIXED else unit
        lo, hi = sorted(source[arm]["target"] for arm in ("full", "rest"))
        radii = dict(zip(RADII, (lo / 2, lo, (lo + hi) / 2, hi), strict=True))
        radius = radii[label.removeprefix("original_")]

        for arm, trial in pair.items():
            if trial["target"] != radius or trial["scale"] != radius / unit[arm]["target"]:
                raise ValueError(f"Wrong radius or multiplier at {version}, {label}")

            if trial["scale"] == 1 and any(trial[k] != unit[arm][k] for k in ("loss", "gates")):
                raise ValueError("Matched control differs from the unscaled trial")


def _repeats(root: Path, initial: dict[Case, Ablation], groups: dict[Case, Conditions]) -> Record:
    """Compare each repeated native endpoint with its initial measurement."""
    saved = pilot.csv_records(root, "replay")
    checks = {(pilot.case(v), v["label"], v["arm"]): v for v in saved}
    if len(checks) != len(saved):
        raise ValueError("Duplicate replay check")

    errors = []
    for key, study in initial.items():
        original = {"unit": study.unit, "lower": study.matched["full", "rest"]}

        for label, trials in original.items():
            for arm, old in trials.items():
                new = groups[key]["F32", label][arm]
                check = checks.pop((key, label, arm))
                errors.append(_check_repeat(old, new, check))

    if checks:
        raise ValueError("Unexpected replay checks")
    return dict(repeats=len(errors), max_loss_error=max(errors))


def _check_repeat(old: Record, new: Record, saved: Record) -> float:
    """Check both the endpoint loss and its change from the base, plus every gate."""
    loss_error = abs(new["loss"] - old["loss"])
    delta_error = abs(new["delta"] - old["raw_delta_loss"])
    model_ok = math.isclose(new["model"], old["model"]["damped"], rel_tol=1e-3, abs_tol=1e-6)

    if not model_ok or new["gates"] != old["gates"] or max(loss_error, delta_error) > pilot.EPS:
        raise ValueError("Repeated native endpoint differs from original")
    if any(saved[k] != "True" for k in ("model_match", "gates_match", "passed")):
        raise ValueError("Failed recorded replay check")

    if loss_error != float(saved["loss_error"]) or delta_error != float(saved["delta_error"]):
        raise ValueError("Replay errors do not match measured differences")
    return loss_error


def _contrast(pair: Trials) -> Contrast:
    """Compare native or transformed corrections sharing the same base loss."""
    full, rest = pair["full"], pair["rest"]
    result = pilot.contrast(
        full["delta"], rest["delta"], full["gates"]["accepted"], rest["gates"]["accepted"],
    )

    return result._replace(raw=full["loss"] - rest["loss"])


def _ranking(value: float) -> int:
    """Distinguish a preference from a contrast in the descriptive band."""
    return int(value > pilot.EPS) - int(value < -pilot.EPS)


def _sensitivity(
    tables: dict[Case, ComparisonRows], reference: str, version: str, labels: tuple[str, ...],
) -> Record:
    """Quantify changes in measured contrasts, rankings and decisions across maps."""

    comparisons = [
        (rows[reference, label], rows[version, label])
        for rows in tables.values() for label in labels
    ]

    stats = dict(
        comparisons=len(comparisons),
        min_absolute_contrast=min(abs(x["raw"]) for x, _ in comparisons),
        max_contrast_change=max(abs(x["raw"] - y["raw"]) for x, y in comparisons),
    )

    stats["rank_changes"] = sum(x["winner"] != y["winner"] for x, y in comparisons)
    stats["applied_changes"] = sum(x["after"] != y["after"] for x, y in comparisons)
    stats["decision_changes"] = sum(x["gate"] != y["gate"] for x, y in comparisons)
    return stats


def _cohorts(study: Ablation, saved: Record) -> tuple[str, ...]:
    """Select the subgroup from the original observations before replay."""
    unit = comparison(study.unit)
    lower = comparison(study.matched["full", "rest"])
    off = study.unit["off"]["loss"] - study.unit["off"]["loss_d0"]
    screened = study.basis["native_screen"]["status"] == "resolved"

    # The historical 'five' subset uses strict signs even within the descriptive band.
    harm = off > 0
    five = harm and unit.applied < 0
    flags = dict(five=str(five), screen=str(screened))
    flags.update(unit_gate=unit.decisions, matched_gate=lower.decisions)

    if any(saved[k] != value for k, value in flags.items()):
        raise ValueError("Inconsistent original subset or acceptance decisions")

    raw = study.unit["full"]["loss"] - study.unit["rest"]["loss"]
    matched = study.difference("full", "rest")
    values = dict(off=off, applied=unit.applied, raw=raw, at_smaller_norm=matched)
    if any(float(saved[k]) != value for k, value in values.items()):
        raise ValueError("Original contrasts differ from the initial measurements")

    membership = dict(
        all=True, five=five, screen=screened, off_harm=harm,
        screen_harm=screened and harm, screen_five=screened and five,
    )
    return tuple(name for name, included in membership.items() if included)


def _comparison_row(
    original: Record, cohorts: tuple[str, ...], group: Conditions, version: str, label: str,
) -> Record:
    """Record one paired contrast, distinguishing double rejection from a near tie."""
    pair = group[version, label]
    full, rest = pair["full"], pair["rest"]

    contrast = _contrast(pair)
    winner = PREFERENCES[_ranking(contrast.raw)]
    after = "fallback" if contrast.decisions == "RR" else PREFERENCES[_ranking(contrast.applied)]

    return dict(
        seed=int(original["seed"]), step=int(original["step"]), draw=original["draw"],
        original_screen="screen" in cohorts, original_five="five" in cohorts,
        version=version, radius=label,

        full_length=full["target"], rest_length=rest["target"],
        full_scale=full["scale"], rest_scale=rest["scale"],
        full_loss_change=full["delta"], rest_loss_change=rest["delta"],

        raw=contrast.raw, applied=contrast.applied, gate=contrast.decisions,
        winner=winner, after=after, off_alone=group[version, "unit"]["off"]["delta"],
    )


def _map_changes(rows: ComparisonRows) -> list[Record]:
    """Identify changed decisions and preferences within one construction and radius."""
    changes = []
    for label in LABELS:
        for ref, alt in MAP_PAIRS:
            left, right = rows[ref, label], rows[alt, label]

            fields = [k for k in ("winner", "after", "gate") if left[k] != right[k]]
            if fields:
                state = [left["seed"], left["step"], left["draw"]]
                pair = dict(state=state, reference=ref, alternative=alt)
                changes.append(dict(pair, radius=label, changes=fields))

    return changes


def _map_summary(tables: dict[Case, ComparisonRows]) -> Record:
    """Keep map-specific radii separate from common lengths fixed by the native map."""
    result: Record = {"changes": [c for rows in tables.values() for c in _map_changes(rows)]}

    for ref, alt in MAP_PAIRS:
        name = alt if ref == "F32" else f"{ref}_vs_{alt}"
        fixed = _sensitivity(tables, ref, alt, FIXED)
        recomputed = _sensitivity(tables, ref, alt, RADII)
        unit = _sensitivity(tables, ref, alt, ("unit",))

        result[name] = dict(fixed=fixed, recomputed=recomputed, unit=unit)
    return result


def paired_summary(
    draws: dict[Case, Ablation], groups: dict[Case, Conditions], originals: list[Record],
) -> Record:
    """Tabulate checked endpoints for each original cohort and each pair of maps."""
    saved = {pilot.case(r): r for r in originals}

    matched = saved.keys() == draws.keys() == groups.keys()
    if not saved or len(saved) != len(originals) or not matched:
        raise ValueError("Missing, duplicate or unmatched original follow-up case")
    tallies: defaultdict[str, Counter[str]] = defaultdict(Counter)
    tables: dict[Case, ComparisonRows] = {}

    for key in sorted(draws):
        group = groups[key]
        _check_radii(group)
        cohorts = _cohorts(draws[key], saved[key])

        tables[key] = {
            (v, label): _comparison_row(saved[key], cohorts, group, v, label)
            for v in MAPS for label in LABELS
        }

        for (version, label), row in tables[key].items():
            for cohort in cohorts:
                prefix = f"{cohort}/{version}/{label}"

                tallies[f"{prefix}/raw"][row["winner"]] += 1
                tallies[f"{prefix}/after"][row["after"]] += 1
                tallies[f"{prefix}/gates"][row["gate"]] += 1

    comparisons = [row for rows in tables.values() for row in rows.values()]
    selected = [
        row for row in comparisons if row["original_five"] and row["version"] == "F32"
        and row["radius"] in ("unit", *RADII)
    ]

    result = _map_summary(tables)
    result.update(tallies=dict(tallies), all_comparisons=comparisons, selected_comparisons=selected)
    return result


def _length_summary(
    draws: dict[Case, Ablation], lower: dict[Case, Contrast], upper: dict[Case, Contrast],
) -> Record:
    """Count original gains and reversals at each common length.

    These marginal rankings include double fallback among unresolved applied
    contrasts. The paired cohort tallies distinguish it from a near tie.
    """

    original = {k: comparison(v.unit) for k, v in draws.items()}
    wins = {k for k, v in original.items() if v.raw < -pilot.EPS}
    results: Record = dict(switches_at_lower=sum(lower[k].raw > pilot.EPS for k in wins))

    for name, group in (("unit", original), ("lower", lower), ("upper", upper)):
        results[name + "_full_wins"] = sum(v.raw < -pilot.EPS for v in group.values())
        outcomes = [_ranking(v.applied) for v in group.values()]

        results[name + "_after_fallback"] = dict(
            full=outcomes.count(-1), remainder=outcomes.count(1), unresolved=outcomes.count(0),
        )

    first_step = min(key[1] for key in draws)
    early = {k for k in draws if k[1] == first_step}
    results["first_step_full_longer"] = sum(draws[k].ratio > 1 for k in early)
    results["first_step_wins"] = len(early & wins)
    results["first_step_reversals"] = sum(upper[k].raw > pilot.EPS for k in early & wins)

    results["first_step_unit_minima"] = sum(
        all(draws[k].minimum(a) == draws[k].unit[a]["raw_delta_loss"] for a in ("full", "rest"))
        for k in early
    )
    return results


def follow_up(root: Path, draws: dict[Case, Ablation]) -> FollowUp:
    """Recover native paired comparisons and check the numerical sensitivity runs."""

    groups: dict[Case, Conditions] = {}
    for fields in pilot.csv_records(root, "endpoints"):
        group = groups.setdefault(pilot.case(fields), {})
        pair = group.setdefault((fields["version"], fields["label"]), {})

        if fields["arm"] in pair:
            raise ValueError("Duplicate endpoint in the follow-up")
        pair[fields["arm"]] = _endpoint(fields)

    originals = pilot.csv_records(root, "contrasts")
    details = paired_summary(draws, groups, originals)
    details.update(_repeats(root, draws, groups))

    lower = {k: _contrast(g["F32", "lower"]) for k, g in groups.items()}
    upper = {k: _contrast(g["F32", "upper"]) for k, g in groups.items()}
    details["lengths"] = _length_summary(draws, lower, upper)

    pairs = [g["F32", "lower"] for g in groups.values()]
    ratios = [p["full"]["displacement"] / p["rest"]["displacement"] for p in pairs]

    details["displacement_ratio"] = dict(
        minimum=min(ratios), maximum=max(ratios), median=median(ratios),
        below_one=sum(r < 1 for r in ratios),
    )

    return FollowUp(lower, upper, details)
