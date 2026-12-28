"""Compare paired subspace draws from the article data or an independent run."""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from off_block_hessian.analysis import sensitivity as study
from off_block_hessian.analysis import sensitivity_audit, sensitivity_models, transfer
from off_block_hessian.analysis import sensitivity_summary as summary
from off_block_hessian.analysis.sensitivity import DRAWS, THRESHOLDS, Draws, Tables
from off_block_hessian.analysis.sensitivity_summary import Pairs, Rows

# isort: split

from off_block_hessian.records.article import Record
from off_block_hessian.records.integrity import require

from . import article, sensitivity_inputs

_MEASUREMENTS = ("trials", "gates", "model_values", "model_audit", "runs", "states")

_PAIRED = ("paired_states", "transitions", "subsets")
_OUTCOMES = (*_PAIRED, "model_agreement", "model_shift")

_CONTROLS = ("sensitivity", "control_pair", "P_longer_control", "discordant")
_TRANSFER = ("B_individual", "B_counts", "pairs", "pair_strata", "run_transitions")
_CHECKS = ("branches_P", "screened_orders", "penalty_checks", "run_means", "endpoints")

_TABLES = (*_MEASUREMENTS, *_OUTCOMES, *_CONTROLS, *_TRANSFER, *_CHECKS)

_CONTROL = {"cell", "seed", "step", "draw", "epsilon", *study.LENGTHS, "J_relative"}
_CONTROL.update(("control_length", "rest_F_length", "A_T", "B_T", "T_flip"))
_CONTROL.update(("A_order", "B_order", "A_F", "A_D", "B_F", "B_D"))
_CONTROL.update(("m_T", "q_T", "m_shift", "q_shift", "m_cross", "q_cross"))


def _observations(draws: Draws, systems: Draws, tables: Tables) -> Rows:
    """Keep the paired observations together and the reverse reading out of the sample."""
    checkpoints = {name: transfer.checkpoints(data) for name, data in draws.items()}
    raw = []

    for key in study.KEYS:
        primary, repeat = (draws[d][key]["a"] for d in DRAWS)
        reduced = {d: systems[d][key] for d in DRAWS}

        index = dict(cell=key[0], seed=key[1], step=key[2])
        penalties = sensitivity_models.penalties(index, primary, repeat, reduced)
        tables["penalty_checks"].extend(penalties)

        for draw in DRAWS:
            state = checkpoints[draw][key]
            raw.append(study.observe(state, draw, reduced[draw], repeat, tables))

    for draw in DRAWS:
        tables["runs"].extend(summary.periods([r for r in raw if r["draw"] == draw]))
    tables["run_means"].extend(summary.run_means(tables["runs"]))
    return raw


def _paired(raw: Rows, band: float, tables: Tables) -> Pairs:
    """Track discordant orders and fixed primary branches by checkpoint."""
    levels = [study.threshold(r, band) for r in raw]
    tables["states"].extend(levels)

    for row in levels:
        fields = {k: v for k, v in row.items() if k in _CONTROL or "length_J" in k}
        tables["control_pair"].append(fields)

    primary, repeat = ([r for r in levels if r["draw"] == d] for d in DRAWS)
    pairs = list(zip(primary, repeat, strict=True))

    for p, s in pairs:
        geometry = summary.structure(p, s)
        entry = summary.paired(p, s, band, geometry)
        tables["paired_states"].append(entry)

        if p["A_O"] != s["A_O"]:
            tables["discordant"].append(entry)
        if p["C"]:
            tables["branches_P"].append(entry)

        if band == THRESHOLDS[0]:
            tables["pairs"].append(geometry)
            if p["J_recorded"] > 0:
                tables["P_longer_control"].append(entry)
    return pairs


def _batch_counts(group: str, draw: str, rows: Rows, band: float) -> Record:
    """Count orders on single transfer batches, separately from their mean."""
    counts = Counter(r["order"] for r in rows)
    result = dict(group=group, epsilon=band, draw=draw, n=len(rows))
    result.update({k: counts[k] for k in ("O", "reverse", "tie", "same")})

    for name in ("O", "reverse"):
        result[name + "_runs"] = summary.runs([r for r in rows if r["order"] == name])
    return result


def _within_draw(
    group: str, draw: str, rows: Rows, band: float, tables: Tables
) -> None:
    """Compare loss signs, model signs and screened orders for a single draw."""

    tables["model_agreement"].extend(summary.model_score(group, draw, rows, band))
    tables["model_shift"].extend(summary.model_shifts(group, draw, rows, band))
    tables["sensitivity"].append(summary.sensitivity(group, draw, rows, band))
    tables["endpoints"].append(summary.endpoints(group, draw, rows, band))
    tables["screened_orders"].extend(summary.screened_orders(group, draw, rows, band))


def _classify(raw: Rows, individual: Rows, band: float, tables: Tables) -> None:
    """Reapply the tolerance to unrounded observations using the existing Gram-solve results."""
    pairs = _paired(raw, band, tables)
    batches = []

    for row in individual:
        order = study.order(row["F"], row["D"], band)
        batches.append(
            dict(row, epsilon=band, order=order, T_sign=study.sign(row["T"], band))
        )

    tables["B_individual"].extend(batches)

    for group, select in summary.groups():
        subset = [pair for pair in pairs if select(pair[0])]
        tables["transitions"].extend(summary.describe(group, subset, band))
        tables["subsets"].extend(summary.subsets(group, subset, band))
        tables["pair_strata"].extend(summary.pair_strata(group, subset, band))

        for i, draw in enumerate(DRAWS):
            _within_draw(group, draw, [pair[i] for pair in subset], band, tables)
            sample = [r for r in batches if r["draw"] == draw and select(r)]
            tables["B_counts"].append(_batch_counts(group, draw, sample, band))

    tables["run_transitions"].extend(summary.run_transitions(tables["runs"], band))


def _structure(rows: Rows) -> Record:
    """Reconcile the selected pairs, ranks and head involvement across draws."""
    result = dict(same_order=sum(r["equal_sequence"] for r in rows))
    result["same_set"] = sum(r["equal_set"] for r in rows)
    result["same_rank"] = sum(r["rank_diff"] == 0 for r in rows)
    result["shared"] = dict(Counter(r["n_common"] for r in rows))

    ranks = [(r["rank_P"], r["rank_S"]) for r in rows]
    heads = [(r["heads_P"], r["heads_S"]) for r in rows]
    result["ranks"] = summary.transitions(
        ranks, sorted({x for pair in ranks for x in pair})
    )

    return dict(result, head_changes=summary.transitions(heads, [0, 1, 2, 3]))


def _length_band(rows: Rows, draw: str) -> Record:
    """Count near-equal total lengths once per state across all tolerances."""
    sample = [r for r in rows if r["draw"] == draw and r["epsilon"] == THRESHOLDS[0]]
    closest = min(r["J_relative"] for r in sample)
    return dict(min_relative=closest, within=sum(r["J_screened"] == 0 for r in sample))


def _quality(tables: Tables, raw: Rows, result: Record) -> None:
    """Report sign discrepancies and enforce the tolerance on direct penalty checks."""

    changed = {}
    for draw in DRAWS:
        sample = [r for r in raw if r["draw"] == draw]

        changed[draw] = sum(
            study.sign(r["J"]) != study.sign(r["J_recorded"]) for r in sample
        )
    result["recorded_vs_recomputed_length_sign"] = changed

    direct = [r for r in tables["penalty_checks"] if r["source"] == "direct"]
    worst = max(direct, key=lambda x: x["absolute_error"])
    fraction = max(r["ratio"] for r in direct)

    require(fraction <= 1, "A direct q disagrees with the displacement penalty")
    result["penalty_check"] = dict(
        direct=len(direct), max_error=worst, max_fraction=fraction
    )

    values = tables["model_values"]
    result["individual_model_disagreements"] = [
        v for v in values if v["disagreement"] or v["repeat_sign_change"]
    ]

    result["length_band"] = {d: _length_band(tables["states"], d) for d in DRAWS}
    result["pair_structure"] = _structure(tables["pairs"])
    result["sizes"] = {k: len(v) for k, v in tables.items()}


def _summary(draws: Draws, tables: Tables, raw: Rows, receipts: Record) -> Record:
    """Combine the independent replay, numerical diagnostics and paired outcomes."""
    values, checks = tables["model_values"], tables["model_audit"]
    receipts["form_sign_changes"] = sum(v["sign_changed"] for v in checks)
    receipts["extra_HVP_min"] = receipts["extra_HVP_seconds"] / 60
    audit = sensitivity_audit.check(draws, tables)

    numerics = {
        d: sensitivity_models.diagnostics(values, checks, raw, d) for d in DRAWS
    }

    design = dict(
        pairs=len(tables["pairs"]), trials=len(tables["trials"]) * len(study.ARMS)
    )
    design["decisions"] = len(tables["gates"])
    design["individual_B_per_draw"] = design["pairs"] * len(transfer.BATCHES)

    result: Record = dict(
        receipts=receipts, audit=audit, numerics=numerics, design=design
    )

    events = ("A_O", "B_reverse", "T_flip", "C", "regain", "rest_chain", "A_order")

    result["primary"] = [
        r
        for r in tables["transitions"]
        if r["group"] == "all" and r["variable"] in events
    ]

    result["issues"] = [r for r in checks if r["disputed"]]
    _quality(tables, raw, result)
    return result


def _encode(value: Any) -> Any:
    """Store structured fields as compact JSON and missing denominators as NA."""

    if value is None:
        return "NA"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)
    return value


def _write(path: Path, rows: Rows, columns: Rows) -> None:
    """Preserve column order and headers even for an empty selection."""
    fields = list(dict.fromkeys(k for row in columns for k in row))

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: _encode(v) for k, v in row.items()} for row in rows)


def _table(title: str, fields: tuple[str, ...], rows: Rows) -> str:
    """Format the selected columns in the supplied row order."""
    lines = [f"| {title} |", "|" + "---|" * len(fields)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[k]) for k in fields) + " |")
    return "\n".join(lines)


def _changes(rows: Rows) -> str:
    """Show primary orders by group and pooled orders at all thresholds."""
    orders = [r for r in rows if r["variable"] == "A_O"]

    selected = [
        r for r in orders if r["group"] == "all" or r["epsilon"] == THRESHOLDS[0]
    ]
    title = "Group | Tolerance | P | S | Retained | Lost | New | Neither"
    fields = ("group", "epsilon", "P", "S", "retained", "lost", "new", "neither")

    return _table(title, fields, selected)


def _discordant(rows: Rows) -> str:
    """List the primary order changes and the accompanying changes of subspace."""
    selected = [r for r in rows if r["epsilon"] == THRESHOLDS[0]]
    if not selected:
        return "The same checkpoints satisfy O in both constructions."

    title = "Configuration | Seed | Step | P | S | Shared pairs | Rank P | Rank S"
    key = ("cell", "seed", "step", "A_order_P", "A_order_S")
    fields = (*key, "n_common", "rank_P", "rank_S")
    return _table(title, fields, selected)


def _eligible(rows: Rows) -> str:
    """Distinguish changes in eligibility from changes in the transfer loss."""
    pooled = [r for r in rows if r["group"] == "all" and r["epsilon"] == THRESHOLDS[0]]
    sample = [r for r in pooled if r["draw"] == "S" and r["branch"] == "C"]
    selected = [r for r in sample if r["selection"] != "common_fixed_P"]

    title = "Selection | States | Runs | Excluded on S | Raw wins | Wins after fallback"
    counts = ("selection", "n", "trajectories", "excluded")
    fields = (*counts, "B_f0_win", "B_f0_applied_win")
    return _table(title, fields, selected)


def _transfer(rows: Rows) -> str:
    """Show the directly computed event and trajectory counts for the full cohort."""
    title = (
        "Draw | Tolerance | All pass | Reverse on B | Joint | T flips | Runs with flips"
    )
    fields = ("draw", "epsilon", "C", "B_reverse", "joint", "T_flip", "T_flip_runs")

    return _table(title, fields, [r for r in rows if r["group"] == "all"])


def _predictions(rows: Rows) -> str:
    """Report the two prediction criteria on the original and screened samples."""

    orders = [r for r in rows if r["group"] == "all" and r["scope"] == "O"]
    selected = [r for r in orders if r["epsilon"] == THRESHOLDS[0]]
    title = (
        "Draw | Model | Screen | States with O | Included | T sign | Both inequalities"
    )

    sample = ("draw", "model", "screen", "parent", "n")
    fields = (*sample, "direction_correct", "both_predicted")

    return _table(title, fields, selected)


def _report(tables: Tables, result: Record) -> str:
    """Present the paired outcomes with the raw and conditional denominators."""
    audit = result["audit"]
    return f"""# Sensitivity to the choice of subspace

The two draws use the same {result["design"]["pairs"]} checkpoints. P is the original
draw. S changes the seeds used for the coupling estimates and the basis.

## Changes of order on A

The order O means that the scaled remainder has lower loss than full, and
full has lower loss than the control. Both gaps must exceed the tolerance.

{_changes(tables["transitions"])}

### Checkpoints that changed membership at tolerance {THRESHOLDS[0]}

{_discordant(tables["discordant"])}

The draws selected the same pairs at {result["pair_structure"]["same_set"]} checkpoints,
in the same order at {result["pair_structure"]["same_order"]}. See `tables/pair_strata.csv`
for the sign changes within each group.

## Transfer and eligibility

B averages paired differences on the four transfer batches. Gates are fixed
on A. Joint counts O on A followed by the reverse order on B. T is the loss
of the control minus that of the scaled remainder.

{_transfer(tables["sensitivity"])}

On S, a win means that full beats the base on B at tolerance {THRESHOLDS[0]}.
The rows select states where all four proposals pass on S (`own`), on P
(`fixed_P`) or on both (`common_own`). The fixed sample keeps states that
fail a gate on S. Rejected proposals use the base loss on each batch.

{_eligible(tables["subsets"])}

`tables/run_means.csv` gives equal weight to the first two checkpoints of
each run and reports the last checkpoint separately.

## Signed model checks

The damped model m and unpenalised model q score the same corrections.
On states with O at tolerance {THRESHOLDS[0]}, the last two columns count correct
predictions of the sign of T and of both inequalities. The conservative
screen requires resolved loss differences and model margins larger than the
numerical discrepancies.

{_predictions(tables["model_shift"])}

The penalty check used {result["penalty_check"]["direct"]} direct estimates of q.
The largest absolute error was {result["penalty_check"]["max_error"]["absolute_error"]:.6g}.
Values obtained by subtraction are excluded from this check. See
`tables/model_agreement.csv` for comparisons with always choosing full.

The independent calculation checked {audit["fields"]} state fields, {audit["matrices"]}
transition matrices and {audit["subgroups"]} conditional samples. Numerically disputed
model comparisons: {len(result["issues"])}. See `tables/summary.json` for details.
"""


def _publish(folder: Path, tables: Tables, result: Record) -> None:
    """Publish the tables, summary and narrative report, keeping full precision in the tables."""
    directory = folder / "tables"
    directory.mkdir()
    for name, rows in tables.items():
        _write(directory / f"{name}.csv", rows, rows or tables["paired_states"])

    article._save(directory / "summary.json", result)
    (folder / "REPORT.md").write_text(_report(tables, result), encoding="utf-8")


def export(root: Path, output: Path) -> Record:
    """Rebuild the paired study in a new directory and return its numerical summary.

    Supply the project root containing the article data, or a completed run
    with data, reduced, manifest, jobs and qc directories. The comparison uses
    the scalar measurements, signed reduced systems and phase receipts.
    """
    target = output.resolve()
    protected = ("reduced", "manifest", "jobs", "qc", "private")

    if any(".git" in p.parts for p in (root, root.resolve(), output, target)):
        raise ValueError("Keep measurements and output outside Git metadata")
    if any(target.is_relative_to((root / p).resolve()) for p in protected):
        raise ValueError(f"Output overlaps a protected directory: {output}")

    with article.destination(root, output) as folder:
        draws, systems, receipts = sensitivity_inputs.read(root)
        tables: Tables = {name: [] for name in (*_TABLES, "individual")}
        raw = _observations(draws, systems, tables)
        individual = tables.pop("individual")

        for band in THRESHOLDS:
            _classify(raw, individual, band, tables)
        result = _summary(draws, tables, raw, receipts)
        _publish(folder, tables, result)
    return result
