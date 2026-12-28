"""Summarise matched states, trajectories, eligibility and model preferences."""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from itertools import product
from statistics import mean, median
from typing import Any

from off_block_hessian.records.article import Record
from off_block_hessian.records.integrity import require

from . import directions
from . import sensitivity as study
from .sensitivity import CELLS, PAIRS, sign
from .sensitivity_models import CANDIDATES, COMPARISONS, MODELS

Rows = list[Record]
Pairs = list[tuple[Record, Record]]
ORDER = ("O", "reverse", "same", "tie")
SIGNS = [-1, 0, 1]
CONTRASTS = (*PAIRS, "D", "T")

_RAW = (*CONTRASTS, *study.BASE)
_APPLIED = tuple(k + "_applied" for k in (*PAIRS, "f0", "bF0", "rest0"))
LOSSES = tuple(f"{b}_{k}" for b in "AB" for k in (*_RAW, *_APPLIED)) + ("gap",)
SCORES = tuple(f"{m}_{k}" for m in MODELS for k in COMPARISONS)
CONTINUOUS = (*LOSSES, *SCORES, "J", "J_recorded")

_ELIGIBLE = ("C", "C_full", "C_rest", "C_tie", "reversal", "regain", "persist")
_BRANCHES = (*_ELIGIBLE, "rest_persist", "rest_chain")
_ERRORS = ("shift", "cross", "wrong_F", "wrong_r", "wrong_R", "wrong_D", "wrong_T")
_ORDERS = ("A_O", "A_reverse", "B_O", "B_reverse")

_RUN_VALUES = ("A_D", "B_D", "gap", "A_F", "B_F", "A_T", "B_T") + (
    "A_f0",
    "B_f0",
    "B_f0_applied",
)

_TRANSFER = (*_ORDERS, "joint", "T_flip", "T_pos_neg", "T_neg_pos")
_CHAINS = (*_ELIGIBLE, "rest_chain", "rest_persist", "O_admitted", "O_both_rest")
_DOUBLE = tuple("double_" + k for k in PAIRS)
_PASSED = tuple("pass_" + k for k in CANDIDATES)
_MODEL_EVENTS = tuple(f"{model}_{k}" for model in MODELS for k in _ERRORS)

EVENTS = (*_TRANSFER, *_CHAINS, *_DOUBLE, *_PASSED, *_MODEL_EVENTS)


def quartiles(values: list[float]) -> list[float | None]:
    """Interpolate at positions (n − 1)p, including singleton and empty samples."""
    if not values:
        return [None] * 3
    ordered = sorted(values)

    def interpolate(p: float) -> float:
        """Weight the two sample values bracketing the requested position."""
        position = (len(ordered) - 1) * p
        i = int(position)
        weight = position - i

        return (1 - weight) * ordered[i] + weight * ordered[
            min(i + 1, len(ordered) - 1)
        ]

    return [interpolate(p) for p in (0.25, 0.5, 0.75)]


def transitions(pairs: list[tuple[Any, Any]], levels: list) -> Record:
    """Count P rows against S columns, excluding ties from strict inversions."""
    counts = Counter(pairs)
    n = len(pairs)
    matrix = [[counts[i, j] for j in levels] for i in levels]
    require(sum(map(sum, matrix)) == n, "Unknown transition level")

    same = sum(counts[i, i] for i in levels)
    result = dict(
        n=n, levels=levels, matrix=matrix, agree=same, agreement=same / n if n else None
    )

    if levels == [0, 1]:
        (neither, new), (lost, kept) = matrix

        result.update(P=kept + lost, S=kept + new)
        result.update(retained=kept, lost=lost, new=new, neither=neither)

        result["retention"] = kept / (kept + lost) if kept + lost else None
        result["incidence"] = new / (neither + new) if neither + new else None
    if levels == SIGNS:
        result["inversions"] = counts[-1, 1] + counts[1, -1]
        result["to_band"] = counts[1, 0] + counts[-1, 0]

        result["from_band"] = counts[0, 1] + counts[0, -1]
    return result


def _select(
    cell: str | None = None, step: int | None = None
) -> Callable[[Record], bool]:
    """Match a configuration or its replication group at an optional step."""

    def matches(row: Record) -> bool:
        """Apply both restrictions to the same checkpoint."""
        if step is not None and row["step"] != step:
            return False
        if cell == "extension":
            return row["cell"] != CELLS[0]

        return cell is None or row["cell"] == cell

    return matches


def groups() -> Iterator[tuple[str, Callable[[Record], bool]]]:
    """Yield overlapping descriptive groups in the order of the measurement design."""
    yield "all", _select()
    yield "reference", _select(CELLS[0])
    yield "extension", _select("extension")

    for cell in CELLS:
        yield cell, _select(cell)

    for step in directions.STEPS:
        yield f"step_{step}", _select(step=step)
        yield f"extension_{step}", _select("extension", step)
        for cell in CELLS:
            yield f"{cell}_{step}", _select(cell, step)


def runs(rows: Rows) -> int:
    """Count distinct trajectories by the combination of cell and seed."""
    return len({(r["cell"], r["seed"]) for r in rows})


def periods(rows: Rows) -> Iterator[Record]:
    """Give the two early checkpoints equal weight and keep the last separate."""
    by_run: dict[tuple[str, int], Rows] = {}
    for row in rows:
        by_run.setdefault((row["cell"], row["seed"]), []).append(row)

    for (cell, seed), sample in by_run.items():
        sample.sort(key=lambda r: r["step"])

        require(
            tuple(r["step"] for r in sample) == directions.STEPS,
            "Incomplete trajectory",
        )

        for period, group in (("20+60", sample[:2]), ("200", sample[2:])):
            result = dict(cell=cell, seed=seed, period=period, draw=group[0]["draw"])
            yield dict(result, **{k: mean(r[k] for r in group) for k in _RUN_VALUES})


def run_means(rows: Rows) -> Iterator[Record]:
    """Summarise the independent runs within each configuration and period."""

    for cell, period, draw in product(CELLS, ("20+60", "200"), study.DRAWS):
        index = cell, period, draw
        sample = [r for r in rows if (r["cell"], r["period"], r["draw"]) == index]

        require(len(sample) == len(directions.SEEDS), "Incomplete run sample")
        result = dict(cell=cell, period=period, draw=draw, n=len(sample))
        for key in _RUN_VALUES:
            values = [r[key] for r in sample]
            result[key] = mean(values)

            result[key + "_median"] = median(values)
            result[key + "_neg"] = sum(v < -directions.BAND for v in values)
            result[key + "_pos"] = sum(v > directions.BAND for v in values)
        yield result


def run_transitions(rows: Rows, band: float) -> Iterator[Record]:
    """Pair trajectory means before comparing control effects and transfer gaps."""
    primary, repeat = ([r for r in rows if r["draw"] == d] for d in study.DRAWS)
    for p, s in zip(primary, repeat, strict=True):
        index = {k: p[k] for k in ("cell", "seed", "period")}
        require(all(s[k] == v for k, v in index.items()), "Unpaired trajectory means")

        for key in ("A_D", "B_D", "gap"):
            a, b = p[key], s[key]
            row = dict(index, epsilon=band, contrast=key, P=a, S=b, change=b - a)
            yield dict(row, P_sign=sign(a, band), S_sign=sign(b, band))


def pair_set(row: Record) -> set[tuple[str, ...]]:
    """Ignore both pair order and the orientation of a block coupling."""
    return {tuple(sorted(pair)) for pair in row["pairs"]}


def structure(p: Record, s: Record) -> Record:
    """Separate changes of pair membership, sequence, head involvement and rank."""
    index = {k: p[k] for k in ("cell", "seed", "step")}
    require(all(s[k] == v for k, v in index.items()), "Unpaired checkpoints")
    a, b = pair_set(p), pair_set(s)
    common, union = sorted(a & b), sorted(a | b)

    row = dict(index, pairs_P=p["pairs"], pairs_S=s["pairs"])
    row.update(equal_set=a == b, equal_sequence=p["pairs"] == s["pairs"])
    row.update(
        intersection=common, union=union, n_common=len(common), n_union=len(union)
    )

    row.update(
        jaccard=len(common) / len(union),
        heads_P=p["head_pairs"],
        heads_S=s["head_pairs"],
    )

    return dict(
        row, rank_P=p["rank"], rank_S=s["rank"], rank_diff=s["rank"] - p["rank"]
    )


def paired(p: Record, s: Record, band: float, geometry: Record) -> Record:
    """Record each S minus P change and both underlying signed measurements."""
    row = dict(epsilon=band, **geometry)
    for key in CONTINUOUS:
        a, b = p[key], s[key]
        eps = band if key in LOSSES else 0.0

        row[key + "_P"], row[key + "_S"] = a, b
        row[key + "_change"] = b - a
        row[key + "_signs"] = f"{sign(a, eps)}:{sign(b, eps)}"
    for key in (*EVENTS, "A_order", "B_order", "A_both", "B_both", "native_group"):
        row[key + "_P"], row[key + "_S"] = p[key], s[key]

    return row


def _sign_changes(pairs: Pairs, key: str, eps: float) -> Record:
    """Measure sign inversions, uncertainty and the distribution of paired changes."""
    raw = [(p[key], s[key]) for p, s in pairs]
    signs = [(sign(a, eps), sign(b, eps)) for a, b in raw]
    changes = [b - a for a, b in raw]
    result = transitions(signs, SIGNS)

    result.update(
        P_iqr=quartiles([a for a, _ in raw]), S_iqr=quartiles([b for _, b in raw])
    )

    result["delta_iqr"] = quartiles(changes)
    result["abs_delta_median"] = quartiles(list(map(abs, changes)))[1]
    flips = [p for (p, _), (x, y) in zip(pairs, signs, strict=True) if x * y < 0]
    return dict(result, flip_runs=runs(flips))


def _event_changes(pairs: Pairs, key: str) -> Record:
    """Count distinct trajectories contributing to each paired outcome."""
    result = transitions([(int(p[key]), int(s[key])) for p, s in pairs], [0, 1])
    result["P_runs"] = runs([p for p, _ in pairs if p[key]])
    result["S_runs"] = runs([s for _, s in pairs if s[key]])

    result["retained_runs"] = runs([p for p, s in pairs if p[key] and s[key]])
    result["lost_runs"] = runs([p for p, s in pairs if p[key] and not s[key]])
    result["new_runs"] = runs([p for p, s in pairs if s[key] and not p[key]])
    return result


def describe(group: str, pairs: Pairs, band: float) -> Iterator[Record]:
    """Tabulate paired signs, binary events and four-way orderings separately."""
    index = dict(group=group, epsilon=band)
    for key in CONTINUOUS:
        change = _sign_changes(pairs, key, band if key in LOSSES else 0.0)
        yield dict(index, kind="sign", variable=key, **change)

    for key in EVENTS:
        yield dict(index, kind="event", variable=key, **_event_changes(pairs, key))
    for key in ("A_order", "B_order"):
        change = transitions([(p[key], s[key]) for p, s in pairs], list(ORDER))
        yield dict(index, kind="order", variable=key, **change)


def pair_strata(group: str, pairs: Pairs, band: float) -> Iterator[Record]:
    """Stratify changes by whether the two constructions selected the same pairs."""
    for equal in (True, False):
        part = [(p, s) for p, s in pairs if (pair_set(p) == pair_set(s)) == equal]
        row = dict(group=group, epsilon=band, same_pairs=equal, n=len(part))
        row["n_runs"] = runs([p for p, _ in part])

        row["rank_changed"] = sum(p["rank"] != s["rank"] for p, s in part)
        row["order_change"] = sum(p["A_O"] != s["A_O"] for p, s in part)
        for batch in "AB":
            for name in CONTRASTS:
                key = f"{batch}_{name}"

                signs = [(sign(p[key], band), sign(s[key], band)) for p, s in part]
                change = transitions(signs, SIGNS)
                row[key + "_inversions"] = change["inversions"]
                row[key + "_matrix"] = change["matrix"]
        yield row


def _counts(rows: Rows, field: str, levels: Sequence[str]) -> Record:
    """Include unobserved categories in every subgroup."""
    counts = Counter(r[field] for r in rows)
    return {field + "_" + name: counts[name] for name in levels}


def _branches(rows: Rows, band: float) -> Record:
    """Contrast eligibility-conditioned chains with their raw counterparts."""
    eligible = sum(r["C"] for r in rows)
    result = dict(pass4=eligible, excluded=len(rows) - eligible)
    result["raw_full"] = sum(r["A_native"] < -band for r in rows)
    result["raw_rest"] = sum(r["A_native"] > band for r in rows)

    for key in ("A_both", "B_both"):
        result.update(_counts(rows, key, ("full", "rest", "mixed", "tie")))

    control = ("A_D", "B_D", "A_F", "B_F", "B_f0", "B_bF0")
    applied = ("B_f0_applied", "B_bF0_applied", "A_native", "A_native_applied")
    fields = (*control, *applied)

    for key in fields:
        counts = Counter(sign(r[key], band) for r in rows)
        for i, name in zip(SIGNS, ("win", "tie", "loss"), strict=True):
            result[key + "_" + name] = counts[i]

    chains = ("A_O", "B_reverse", "regain", "reversal", "persist", "rest_chain")
    events = (*chains, "rest_persist", "C_full", "C_rest", "C_tie")

    result.update({k: sum(row[k] for row in rows) for k in events})
    rest = [r for r in rows if r["A_both"] == "rest"]
    ahead = [r for r in rest if r["A_D"] < -band]
    result["raw_reversal_and_control"] = len(ahead)

    result["reversal_raw_no_C"] = sum(r["native_group"] == "full" for r in rest)
    result["regain_raw_no_C"] = sum(r["native_group"] == "full" for r in ahead)
    result["rest_chain_raw_no_C"] = sum(r["native_group"] == "rest" for r in ahead)
    return result


def subsets(group: str, pairs: Pairs, band: float) -> Iterator[Record]:
    """Follow fixed P branches even when the corresponding S correction is rejected."""
    common = [(p, s) for p, s in pairs if p["C"] and s["C"]]

    for i, draw in enumerate(study.DRAWS):
        for mode in ("own", "fixed_P", "common_own", "common_fixed_P"):
            selected = common if mode.startswith("common") else pairs
            j = 0 if mode.endswith("P") else i

            for branch in _BRANCHES:
                rows = [pair[i] for pair in selected if pair[j][branch]]
                index = dict(
                    draw=draw, group=group, epsilon=band, selection=mode, branch=branch
                )

                index.update(n=len(rows), trajectories=runs(rows), parent=len(selected))
                yield dict(index, **_branches(rows, band))


def _resolved(row: Record, model: str, name: str, band: float) -> bool:
    """Require both a reliable model sign and a resolved loss difference."""
    key = "F" if name == "F_same_graph" else name
    return row[f"{model}_{name}_safe"] and abs(row["A_" + key]) > band


def _agreement(rows: Rows, model: str, name: str, band: float) -> Record:
    """Cross-tabulate model and loss signs, keeping separate tie counts."""
    key = "A_F" if name == "F_same_graph" else "A_" + name

    signs = [(sign(r[f"{model}_{name}"]), sign(r[key], band)) for r in rows]
    wrong = [r for r, (x, y) in zip(rows, signs, strict=True) if x * y < 0]
    result = dict(
        n=len(rows), n_runs=runs(rows), matrix=transitions(signs, SIGNS)["matrix"]
    )

    result.update(
        negative=sum(x < 0 for x, _ in signs), positive=sum(x > 0 for x, _ in signs)
    )

    result.update(
        model_zero=sum(x == 0 for x, _ in signs), ce_tie=sum(y == 0 for _, y in signs)
    )
    result["agree_strict"] = sum(x * y > 0 for x, y in signs)
    result.update(opposed=len(wrong), opposed_runs=runs(wrong))

    result["predict_neg_but_positive"] = signs.count((-1, 1))
    result["predict_pos_but_negative"] = signs.count((1, -1))
    return dict(
        result, always_full_agree=None if name == "T" else sum(y < 0 for _, y in signs)
    )


def model_score(group: str, draw: str, rows: Rows, band: float) -> Iterator[Record]:
    """Report agreement before and after the conservative numerical screen."""
    for scope in ("all", "O", "C"):
        sample = [
            r for r in rows if scope == "all" or r["A_O" if scope == "O" else "C"]
        ]

        for model in MODELS:
            for name in COMPARISONS:
                index = dict(group=group, draw=draw, epsilon=band)
                index.update(scope=scope, model=model, pair=name)

                screened = [r for r in sample if _resolved(r, model, name, band)]
                for screen, used in (("all", sample), ("conservative", screened)):
                    scores = _agreement(used, model, name, band)
                    yield dict(index, screen=screen, parent=len(sample), **scores)


def _shifts(rows: Rows, model: str, band: float) -> Record:
    """Distinguish the sign of the shift from predicting both inequalities."""
    values = [row[model + "_T"] for row in rows]

    moves = [
        sign(x) * sign(r["A_T"], band) > 0 for x, r in zip(values, rows, strict=True)
    ]
    crossed = [r[model + "_cross"] for r in rows]
    matrix = transitions(list(zip(moves, crossed, strict=True)), [0, 1])["matrix"]

    result = dict(n=len(rows), direction_by_cross=matrix, direction_correct=sum(moves))
    result.update(
        both_predicted=sum(crossed), CE_T_tie=sum(abs(r["A_T"]) <= band for r in rows)
    )
    return dict(result, T_zero=values.count(0), mean_T=mean(values) if values else None)


def model_shifts(group: str, draw: str, rows: Rows, band: float) -> Iterator[Record]:
    """Screen the signs of T, F_same_graph and D jointly on the same graph."""
    names = ("T", "F_same_graph", "D")
    for scope, sample in (("all", rows), ("O", [r for r in rows if r["A_O"]])):
        for model in MODELS:
            index: Record = dict(group=group, draw=draw, scope=scope, model=model)

            selected = [
                r for r in sample if all(_resolved(r, model, k, band) for k in names)
            ]
            index.update(epsilon=band, parent=len(sample))

            for screen, used in (("all", sample), ("conservative", selected)):
                yield dict(index, screen=screen, **_shifts(used, model, band))


def _orders(rows: Rows) -> Record:
    """Count the joint orders of A and B and the runs in which they occur."""
    result: Record = {}
    for batch in "AB":
        result.update(_counts(rows, batch + "_order", ORDER))

    for a in ("O", "reverse"):
        for b in ("O", "reverse"):
            sample = [r for r in rows if r["A_" + a] and r["B_" + b]]
            name = f"AB_{a}_{b}"
            result[name], result[name + "_runs"] = len(sample), runs(sample)

    return result


def sensitivity(group: str, draw: str, rows: Rows, band: float) -> Record:
    """Report endpoint frequencies and numerical sensitivity within a single draw."""
    result = dict(
        group=group, draw=draw, epsilon=band, n=len(rows), trajectories=runs(rows)
    )

    for key in EVENTS:
        sample = [r for r in rows if r[key]]
        result[key], result[key + "_runs"] = len(sample), runs(sample)

    for key in study.LENGTHS:
        result[key + "_longer_ctrl"] = sum(r[key] > 0 for r in rows)
        result[key + "_longer_bF"] = sum(r[key] < 0 for r in rows)
        result[key + "_equal"] = sum(r[key] == 0 for r in rows)

        for batch in "AB":
            levels = ("longer", "shorter", "equal", "tie")
            result.update(_counts(rows, batch + "_length_" + key, levels))

    for key in ("A_T", "B_T", "A_D", "B_D", "gap", "J", "A_F", "B_F"):
        values = [r[key] for r in rows]

        result[key + "_quartiles"] = quartiles(values)
        result[key + "_mean"] = mean(values) if values else None
        result[key + "_min"] = min(values, default=None)
        result[key + "_max"] = max(values, default=None)

    result.update(_orders(rows))
    for name in COMPARISONS[:-1]:
        pairs = [(sign(r["m_" + name]), sign(r["q_" + name])) for r in rows]
        result[name + "_m_to_q"] = transitions(pairs, SIGNS)["matrix"]
        result[name + "_mq_change"] = sum(x != y for x, y in pairs)

    result["head_pairs"] = sum(r["head_pairs"] for r in rows)
    return dict(result, rank=dict(Counter(r["rank"] for r in rows)))


def endpoints(group: str, draw: str, rows: Rows, band: float) -> Record:
    """Count loss signs and changes in preference after removing the penalty."""
    fields = ("A_native", "A_native_applied", "A_r", "A_R", "A_F", "A_D", "A_T", "B_T")
    result = dict(epsilon=band, group=group, draw=draw, n=len(rows))

    for key in (*fields, "B_f0", "B_bF0", "B_f0_applied", "B_bF0_applied"):
        counts = Counter(sign(r[key], band) for r in rows)
        result[key] = [counts[i] for i in SIGNS]

    for event in _ORDERS:
        sample = [r for r in rows if r[event]]

        for name in COMPARISONS[:-1]:
            changes = sum(sign(r["m_" + name]) != sign(r["q_" + name]) for r in sample)
            result[f"{event}_{name}_m_q_sign_changes"] = changes
    return result


def screened_orders(group: str, draw: str, rows: Rows, band: float) -> Iterator[Record]:
    """Separate order membership from acceptance of the two relevant proposals."""

    for scope, key in (("O", "A_O"), ("C", "C"), ("O_admitted", "O_admitted")):
        sample = [r for r in rows if r[key]]
        result = dict(group=group, draw=draw, epsilon=band, scope=scope, n=len(sample))
        result["O"] = sum(r["A_O"] for r in sample)
        result["rest_both"] = sum(r["A_both"] == "rest" for r in sample)

        result["both_admitted"] = sum(
            r["pass_full"] and r["pass_rest_F"] for r in sample
        )
        yield dict(result, f_against_control=sum(r["A_D"] < -band for r in sample))
