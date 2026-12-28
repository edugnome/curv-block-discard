"""Render batch-transfer and mass-selection comparisons from checkpoint records."""

import json
from math import ceil, floor
from pathlib import Path

from off_block_hessian.analysis import transfer, transfer_mass
from off_block_hessian.records import article
from off_block_hessian.records.article import Record, States
from off_block_hessian.reporting.rows import body, row, signed

DRAWS = ("P", "S")
SETS = {"all": "All", "gain": "Gain", "accepted_gain": "Gain, $C$"}
OUTCOMES = ("full", "unresolved", "remainder")

RANKS = {
    ("reversed", "reversed"): r"$\ell_B(\cv)<\ell_B(\fv)<\ell_B(\bv_F)$ in P and S",
    ("lowest", "lowest"): r"$\fv$ lower than both controls in P and S",
    ("highest", "highest"): r"$\fv$ higher than both controls in P and S",
}

RANKS["highest", "original"] = (
    r"$\fv$ higher than both in P, original order retained in S"
)

CHOICES = {
    "construction": "Lower loss on $A$",
    "full": "Always full",
    "separate": "Lower loss on a separate minibatch",
}


def _check_draws(p: States, s: States, m: States) -> None:
    """Verify paired snapshots, evaluation batches and extension membership."""
    extension = {k for k in p if k[0] != "resnet50-cars"}
    if p.keys() != s.keys() or extension != m.keys():
        raise ValueError("Inconsistent checkpoint cohorts")

    for key, record in p.items():
        if record["a"]["capture_sha256"] != s[key]["a"]["capture_sha256"]:
            raise ValueError(f"Different frozen snapshots at {key}")
        if record["b"]["batches"] != s[key]["b"]["batches"]:
            raise ValueError(f"Different evaluation minibatches at {key}")


def summary(root: Path) -> Record:
    """Summarise the paired draws and bound the fraction captured by M."""
    p, s = (article.paired_states(root, draw) for draw in DRAWS)
    m = article.mass_states(root)
    _check_draws(p, s, m)

    primary, secondary = transfer.checkpoints(p), transfer.checkpoints(s)
    reduced = article.paired_states(root, "P", reduced=True)
    reference = article.read_data(root, "directions/mass/design/reference.json")
    draws = primary, secondary
    pairs = transfer_mass.observations(draws, m, reduced, json.loads(reference))

    first, second = ([draw[k] for k in sorted(p)] for draw in draws)
    result = {"P": transfer.draw_summary(first, set(m))}
    result["S"] = transfer.draw_summary(second, set(m))

    result["orders"] = transfer.paired_orders(first, second)
    result["shared"] = transfer.paired_events(primary, secondary)
    result["mass"] = transfer_mass.mass_summary(pairs)
    result["mass"]["reversal_rows"] = transfer_mass.reversals(pairs)

    return result


def _original(stats: Record) -> str:
    """Show the full draw, all gain cases and gain cases that pass acceptance, in that order."""
    lines: list[str] = []
    for draw in DRAWS:
        if lines:
            lines.append(r"\addlinespace")

        for name, label in SETS.items():
            counts = stats[draw][name]
            after = [counts["applied"][k] for k in OUTCOMES]
            before = counts["n"], counts["wins"], counts["both"]
            lines.append(row(draw, label, *before, *after))

    return body(lines)


def _joint(stats: Record) -> str:
    """Report transferred preferences and ties from the frozen decisions."""
    fields = ("n", "wins", "remainder", "transverse", "joint", "rejected")
    lines: list[str] = []

    for draw in DRAWS:
        counts = stats[draw]["joint"]
        after = [counts["applied"][k] for k in OUTCOMES]
        lines.append(row(draw, *(counts[k] for k in fields), *after))
    return body(lines)


def _steps(stats: Record) -> str:
    """Show matched switches in the extension and the two unconditional medians."""
    fields = ("n", "remainder", "to_full", "base_lower", "to_remainder")
    lines: list[str] = []

    for draw in DRAWS:
        if lines:
            lines.append(r"\midrule")

        for step, counts in stats[draw]["matched"].items():
            medians = signed(counts["median_A"]), signed(counts["median_B"])
            lines.append(row(draw, step, *(counts[k] for k in fields), *medians))
    return body(lines)


def _rankings(stats: Record) -> str:
    """Include every observed combination of the two three-way rankings."""
    counts = {(x["P"], x["S"]): x for x in stats["orders"]["ranks"]}
    lines: list[str] = []

    for pair in dict.fromkeys((*RANKS, *counts)):
        if pair not in counts:
            continue

        label = RANKS.get(pair, f"P: {pair[0]}, S: {pair[1]}")
        lines.append(row(label, counts[pair]["n"], counts[pair]["below_base"]))
    return body(lines)


def _transitions(stats: Record) -> str:
    """Arrange matched winners on A in rows and those on B in columns."""
    outcomes = ["full", "remainder", "split"]
    matrices = [stats[d]["transitions"]["counts"] for d in DRAWS]

    for matrix in matrices:
        if "unresolved" in matrix or any("unresolved" in v for v in matrix.values()):
            outcomes.append("unresolved")
            break

    lines: list[str] = []
    for name in outcomes:
        cells = [m.get(name, {}).get(k, 0) for m in matrices for k in outcomes]
        lines.append(row(name.title(), *cells))

    totals = [sum(v.get(k, 0) for v in m.values()) for m in matrices for k in outcomes]
    lines.append(r"\midrule")
    lines.append(row("All", *totals))
    return body(lines)


def _choices(stats: Record) -> str:
    """Report matches and mean excess cross-entropy for each selection rule."""
    draws = [stats[d]["choices"] for d in DRAWS]
    lines: list[str] = []

    for rule, label in CHOICES.items():
        matches = [d["matches"][rule] for d in draws]
        excess = [f"{d[rule]:.4f}" for d in draws]
        lines.append(row(label, *matches, *excess))
    return body(lines)


def _label(name: str) -> str:
    """Expand a configuration or subgroup name for the paired comparisons."""
    if name.startswith("resnet"):
        network, dataset = name.removeprefix("resnet").split("-")
        return f"ResNet-{network}/" + ("CUB" if dataset == "cub" else "Cars")

    labels = {"all": "All", "changed": "Different sets of pairs"}
    labels["accepted"] = "Accepted under both rules"
    return labels.get(name, f"Step {name}")


def _paired(stats: Record) -> str:
    """Display joint and marginal disagreements for each selection rule."""
    fields = ("n", "P", "M", "both", "P_only", "M_only", "neither")

    return body(
        row(_label(name), *(counts[k] for k in fields))
        for name, counts in stats["mass"]["paired"].items()
    )


def _reversal_line(record: Record) -> str:
    """Show signed endpoint changes and round the capture interval outwards."""
    cell, seed, step = record["key"]
    contrasts = [signed(record[rule]["proposed"]) for rule in ("P", "M")]
    changes = [signed(record["changes"][key]) for key in ("full", "rest", "off")]

    capture = record["capture"]
    exact = f"${100 * capture['P']:.2f}$"
    low = floor(10_000 * capture["lower"]) / 100
    high = ceil(10_000 * capture["upper"]) / 100
    bounds = f"${low:.2f}$--${high:.2f}$"

    cells = (_label(cell), f"{seed}/{step}", *contrasts, *changes, exact, bounds)
    return " & ".join(cells) + r"\\"


def tables(root: Path) -> dict[str, str]:
    """Build the six transfer and two mass-selection table bodies."""
    stats = summary(root)
    renderers = (_original, _joint, _steps, _rankings, _transitions, _choices)
    result = {f"G.{i}": render(stats) for i, render in enumerate(renderers, 1)}

    result["L.1"] = _paired(stats)
    result["L.2"] = body(map(_reversal_line, stats["mass"]["reversal_rows"]))
    return result
