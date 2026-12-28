"""Summarise model gaps, paired sign errors and component interactions."""

from collections import Counter
from pathlib import Path
from statistics import median
from typing import NamedTuple

from off_block_hessian.analysis import pilot_ablation as pilot
from off_block_hessian.analysis import quadratic_pairs as pairs
from off_block_hessian.analysis.directions import BAND
from off_block_hessian.records.article import Record, State

GAP_CONTRASTS = {"rest_F": "F_same_graph", "ctrl_U": "D"}


class GapStatistics(NamedTuple):
    """Normalised gap components and the discrepancy in the original score units."""

    max_d_over_l: float
    max_abs_q_over_l: float
    max_abs_e_over_l: float
    min_gap_over_l: float

    median_d_over_l: float
    max_direct_error: float


def _direct_error(point: pairs.Checkpoint, control: str) -> float:
    """Require strict sign agreement after reversing the full-minus-control contrast."""
    gap = point.gaps[control]
    score = point.contrasts["m", GAP_CONTRASTS[control]]
    if not (gap.metric > 0 and gap.value * score.delta < 0):
        raise ValueError(f"Invalid metric or inconsistent direct gap for {control}")

    if score.sign_changed or not abs(gap.value + score.reconstructed) <= 1e-9:
        raise ValueError(f"Inconsistent reconstructed gap for {control}")
    return abs(gap.value + score.delta)


def gap_extremes(draw: pairs.Draw, control: str) -> GapStatistics:
    """Check both scores before normalising each gap by its own positive metric term."""
    direct = max(_direct_error(point, control) for point in draw.values())
    gaps = [p.gaps[control] for p in draw.values()]
    negative = [g.negative / g.metric for g in gaps]

    gram = max(abs(g.gram) / g.metric for g in gaps)
    error = max(abs(g.error) / g.metric for g in gaps)
    minimum = min(g.value / g.metric for g in gaps)
    return GapStatistics(max(negative), gram, error, minimum, median(negative), direct)


def interval(draw: pairs.Draw) -> tuple[float, float, float]:
    """Give separate minima for the slope and endpoint, and the worst error at r."""
    gaps = [p.gaps["rest_F"] for p in draw.values()]
    discrepancy = max(p.interval_error for p in draw.values())
    return min(g.slope for g in gaps), min(g.value for g in gaps), discrepancy


def ranks(draw: pairs.Draw, cell: str) -> tuple[int, int, int, int, float, float]:
    """Count opposed rankings on A at the shorter common correction length."""
    group = [p for key, p in draw.items() if key[0] == cell]
    accepted = [p for p in group if p.accepted]
    opposed = sum(p.opposed("m") for p in group)

    unpenalised = sum(p.opposed("q") for p in group)
    both = sum(p.opposed("m") for p in accepted)
    loss = median(p.contrasts["m", "r"].ce for p in group)
    ratio = median(p.length_ratio for p in group)
    return opposed, unpenalised, both, len(accepted), loss, ratio


def negative_interactions(draws: dict[str, pairs.Draw], name: str) -> tuple[int, int, int]:
    """Match negative interactions across draws by checkpoint identity."""
    p, s = (
        {k for k, row in draws[d].items() if row.interactions[name] < -BAND}
        for d in "PS"
    )

    return len(p), len(s), len(p & s)


def _sign_errors(draw: pairs.Draw, model: str) -> set[State]:
    """Select resolved control comparisons with opposite model and loss signs."""
    contrasts = {k: row.contrasts[model, "T"] for k, row in draw.items()}
    return {k for k, c in contrasts.items() if abs(c.ce) > BAND and c.delta * c.ce < 0}


def shared_corrections_by_q(p: pairs.Draw, s: pairs.Draw) -> int:
    """Count shared sign errors of m for which q predicts both measured signs strictly."""
    errors = _sign_errors(p, "m") & _sign_errors(s, "m")

    def corrected(point: pairs.Checkpoint) -> bool:
        """Require strict sign agreement between the unpenalised score and loss."""
        shift = point.contrasts["q", "T"]
        return shift.delta * shift.ce > 0

    return sum(corrected(p[k]) and corrected(s[k]) for k in errors)


def control_predictions(draw: pairs.Draw) -> list[tuple[int, int]]:
    """Count sign errors, positive control shifts and both predicted inequalities."""
    resolved = sum(abs(p.contrasts["m", "T"].ce) > BAND for p in draw.values())
    ordered = [p.contrasts for p in draw.values() if p.ordered]
    result = [(len(_sign_errors(draw, model)), resolved) for model in ("m", "q")]

    for model in ("m", "q"):
        result.append((sum(c[model, "T"].delta > 0 for c in ordered), len(ordered)))

    for model in ("m", "q"):
        both = sum(c[model, "F_same_graph"].delta > 0 > c[model, "D"].delta for c in ordered)
        result.append((both, len(ordered)))
    return result


def _initial(root: Path) -> Record:
    """Use recorded baseline and unit-scale scores for the separate initial series."""
    draws = list(pilot.initial(root).values())
    losses = [pilot.effects(draw.unit).interaction for draw in draws]
    result = {"count": len(draws), "negative_A": sum(x < -BAND for x in losses)}

    for name, field in (("m", "damped"), ("q", "undamped")):
        terms = []

        for draw in draws:
            bases = {row["model"][field] for row in draw.grid[0.0].values()}
            if len(bases) != 1:
                raise ValueError("Inconsistent model scores at the base step")

            values = {k: row["model"][field] for k, row in draw.unit.items()}
            terms.append(pairs.interaction(dict(values, base=bases.pop())))
        result[f"negative_{name}"] = sum(x < -BAND for x in terms)

    return result


def _direct(draw: pairs.Draw) -> Record:
    """Compare each model contrast with its reconstruction in the original basis."""
    result: Record = {}
    for key in next(iter(draw.values())).contrasts:
        rows = [p.contrasts[key] for p in draw.values()]
        errors = [abs(c.delta - c.reconstructed) for c in rows]

        result["_".join(key)] = {
            "sources": dict(Counter(c.source for c in rows)), "max_error": max(errors),
            "sign_changes": sum(c.sign_changed for c in rows),
            "disputed": sum(c.disputed for c in rows),
        }

    for control, name in GAP_CONTRASTS.items():
        result["m_" + name]["gap"] = gap_extremes(draw, control)._asdict()
    return result


def _control_summary(draw: pairs.Draw) -> Record:
    """Compare the model with choices based on control identity or update length."""
    shifts = {k: row.contrasts["m", "T"] for k, row in draw.items()}
    fixed_errors = {k for k, c in shifts.items() if c.ce > BAND}
    result = {"m_favours_control": sum(c.delta < 0 for c in shifts.values())}

    result["always_control_errors"] = len(fixed_errors)
    result["shared_with_m"] = len(fixed_errors & _sign_errors(draw, "m"))
    result["longer_wins_A"] = sum(
        abs(c.ce) > BAND and c.ce * draw[k].control_length_gap < 0 for k, c in shifts.items()
    )

    result["shorter_wins_B"] = sum(
        abs(p.control_loss_b) > BAND and p.control_loss_b * p.control_length_gap > 0
        for p in draw.values()
    )
    return result


def _draw_summary(draw: pairs.Draw) -> Record:
    """Score the longer length and distinguish the extension from the reference."""
    extension = [p for k, p in draw.items() if k[0] != pairs.REFERENCE]
    long = [p.contrasts["m", "R"] for p in draw.values()]
    negative = [p for p in draw.values() if p.interactions["A"] < -BAND]

    result: Record = {"contrasts": _direct(draw), "controls": _control_summary(draw)}
    result["m_favours_full_at_R"] = sum(c.delta < 0 for c in long)
    result["loss_favours_full_at_R"] = sum(c.ce < -BAND for c in long)
    result["negative_A"] = len(negative)
    result["positive_q_with_negative_A"] = sum(p.interactions["q"] > BAND for p in negative)

    result["extension_shorter_than_F"] = sum(p.fraction < 1 for p in extension)
    result["extension_opposed"] = {m: sum(p.opposed(m) for p in extension) for m in ("m", "q")}
    short = [p.contrasts["m", "r"] for p in extension]
    result["extension_agreement"] = sum(abs(c.ce) > BAND and c.ce * c.delta > 0 for c in short)
    return result


def paired_summary(root: Path) -> Record:
    """Report matching sign errors, repeated base scores and the initial interactions."""
    draws = pairs.paired_comparisons(root)
    p, s = draws["P"], draws["S"]
    ordered = {k for k in p if p[k].ordered and s[k].ordered}

    result: Record = {d: _draw_summary(group) for d, group in draws.items()}
    result["max_base_difference"] = max(abs(p[k].baseline - s[k].baseline) for k in p)
    result["initial_interactions"] = _initial(root)
    result["shared_order"] = len(ordered)

    for model in ("m", "q"):
        common = _sign_errors(p, model) & _sign_errors(s, model)
        result[f"shared_{model}_errors_given_order"] = len(common & ordered)

    result["shared_corrections_by_q"] = shared_corrections_by_q(p, s)
    return result
