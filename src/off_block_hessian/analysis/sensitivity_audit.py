"""Recalculate signs, gate decisions and group membership from the raw readings.

The calculation is independent of the estimators and their classifiers. It
checks the exported state rows, transition matrices and conditional samples.
"""

from collections import Counter
from math import fsum
from statistics import mean

from off_block_hessian.records.article import Record, States
from off_block_hessian.records.integrity import require

Pair = tuple[Record, Record]
Tables = dict[str, list[Record]]


def verify_gate(
    saved: Record, test: Record, base: Record, loss: float, baseline: float
) -> bool:
    """Check every inequality independently, including failure precedence."""

    flags = dict(
        ratio=test["norm"] / 2 <= base["norm"], model=test["model"] <= base["model"]
    )

    flags["loss"] = loss <= baseline
    reason = next((name for name, passed in flags.items() if not passed), None)
    expected = dict(flags, accepted=all(flags.values()), rejected_by=reason)

    require(saved == expected, "Incorrect construction decision")
    return all(flags.values())


def _sign(x: float, band: float) -> int:
    """Resolve signs only strictly outside the stated interval."""
    return -1 if x < -band else 1 if x > band else 0


def _order(f: float, d: float, band: float) -> str:
    """Read the order directly from the two unrounded differences."""
    if abs(f) <= band or abs(d) <= band:
        return "tie"
    if f > 0 > d:
        return "O"

    return "reverse" if f < 0 < d else "same"


def _endpoints(models: Record) -> dict[str, tuple[str, str]]:
    """Identify the shorter correction by its recorded norm in the model data."""
    full, rest = ("full", "rest_F"), ("full_B", "rest")

    shorter = models["full"]["correction"] <= models["rest"]["correction"]
    short, long = (full, rest) if shorter else (rest, full)
    pairs = dict(
        native=("full", "rest"), F=full, D=("full", "ctrl_U"), T=("ctrl_U", "rest_F")
    )

    return dict(pairs, r=short, R=long, f0=("full", "base"), bF0=("rest_F", "base"))


def _losses(record: Record, pairs: dict, decisions: Record, band: float) -> Record:
    """Average the original differences and substitute the local base on rejection."""
    first = record["a"]["reads"]
    others = [record["b"]["reads"][f"B{k}"][0] for k in range(1, 5)]
    out: Record = {}

    for batch, readings in (("A", first), ("B", others)):
        for name, (left, right) in pairs.items():
            key = batch + "_" + name

            out[key] = fsum(r[left] - r[right] for r in readings) / len(readings)
            if "ctrl_U" not in (left, right):
                x = left if decisions.get(left, True) else "base"
                y = right if decisions.get(right, True) else "base"
                out[key + "_applied"] = mean(r[x] - r[y] for r in readings)

        order = _order(out[batch + "_F"], out[batch + "_D"], band)
        out[batch + "_order"] = order
        out[batch + "_O"] = order == "O"
        out[batch + "_reverse"] = order == "reverse"
    return out


def _events(out: Record, decisions: Record, pairs: dict, band: float) -> None:
    """Derive branch membership directly from inequalities at the two lengths."""
    out["C"] = all(decisions.values())
    out.update({"pass_" + k: v for k, v in decisions.items()})
    for k in ("r", "R", "native", "F"):
        out["double_" + k] = not any(decisions[name] for name in pairs[k])

    out["T_flip"] = _sign(out["A_T"], band) * _sign(out["B_T"], band) < 0
    out["joint"] = out["A_O"] and out["B_reverse"]
    out["C_full"] = out["C"] and out["A_native"] < -band
    out["C_rest"] = out["C"] and out["A_native"] > band
    out["C_tie"] = out["C"] and abs(out["A_native"]) <= band

    remainder = min(out["A_r"], out["A_R"]) > band
    full = max(out["A_r"], out["A_R"]) < -band
    out["reversal"] = out["C_full"] and remainder
    out["regain"] = out["reversal"] and out["A_D"] < -band
    out["persist"] = out["C_full"] and full

    out["rest_persist"] = out["C_rest"] and remainder
    out["rest_chain"] = out["rest_persist"] and out["A_D"] < -band
    out["O_admitted"] = out["A_O"] and decisions["full"] and decisions["rest_F"]
    out["O_both_rest"] = out["A_O"] and remainder


def _score(point: Record, model: str) -> float:
    """Use the saved score for q, or recover it by subtracting the measured penalty."""
    if model == "m":
        return point["model"]
    return point.get("undamped", point["model"] - point["norm"] ** 2 / 2)


def _replay(record: Record, direct: Record, band: float) -> Record:
    """Compare projected model and measured loss differences for one draw."""
    a = record["a"]
    models, saved, losses = a["models"], a["gates"], a["reads"][0]
    decisions = {}

    for arm in ("full", "rest", "full_B", "rest_F"):
        decisions[arm] = verify_gate(
            saved[arm], models[arm], models["base"], losses[arm], losses["base"]
        )

    require(saved.keys() == decisions.keys(), "Unexpected gate")
    pairs = _endpoints(models)
    out = _losses(record, pairs, decisions, band)
    _events(out, decisions, pairs, band)

    for model in ("m", "q"):
        for name in ("r", "R", "F", "D", "T", "F_same_graph"):
            x, y = pairs["F" if name == "F_same_graph" else name]

            source = direct if name in ("D", "T", "F_same_graph") else models
            out[model + "_" + name] = _score(source[x], model) - _score(
                source[y], model
            )

        out[model + "_shift"] = out[model + "_T"] > 0
        out[model + "_cross"] = out[model + "_F_same_graph"] > 0 > out[model + "_D"]
    return out


def _check_states(
    draws: dict[str, States], rows: list[Record], band: float
) -> tuple[list[Pair], int]:
    """Join independently on the cell, seed, step and draw identifiers."""

    index = {
        (r["cell"], r["seed"], r["step"], r["draw"]): r
        for r in rows
        if r["epsilon"] == band
    }

    require(len(index) == len(draws["P"]) * 2, "Incomplete paired state table")
    pairs = []
    fields = 0

    for key in sorted(draws["P"], key=lambda k: f"{k[0]}_{k[1]}_{k[2]}.json"):
        a = draws["S"][key]["a"]
        p = _replay(draws["P"][key], a["P_direct"], band)
        s = _replay(draws["S"][key], dict(a["models"], ctrl_U=a["control_model"]), band)
        pairs.append((p, s))

        for draw, state in (("P", p), ("S", s)):
            state.update(cell=key[0], seed=key[1], step=key[2])
            observed = index[*key, draw]

            for k, v in state.items():
                actual = observed[k]
                valid = abs(v - actual) < 1e-12 if isinstance(v, float) else v == actual

                require(valid, f"Inconsistent {k} at {key}, draw {draw}")
                fields += 1
    return pairs, fields


def _belongs(group: str, row: Record) -> bool:
    """Derive reference and extension groups independently of the table filters."""
    cell, step = row["cell"], row["step"]
    reference = cell == "resnet50-cars"
    if group in ("all", cell, f"{cell}_{step}", f"step_{step}"):
        return True

    return (
        group == "reference"
        if reference
        else group in ("extension", f"extension_{step}")
    )


def _matrix(row: Record, pairs: list[Pair], band: float) -> None:
    """Rebuild each contingency table by incrementing one cell per pair."""
    name, levels = row["variable"], row["levels"]
    matrix = [[0 for _ in levels] for _ in levels]

    for pair in pairs:
        values = [r[name] for r in pair]
        if row["kind"] == "sign":
            eps = 0.0 if name.startswith(("m_", "q_")) else band
            values = [_sign(v, eps) for v in values]

        x, y = map(levels.index, values)
        matrix[x][y] += 1
    require(matrix == row["matrix"], f"Inconsistent transition matrix for {name}")


def _membership(row: Record, pairs: list[Pair], band: float) -> None:
    """Recheck conditioning denominators, raw wins and eligibility chains."""
    mode, draw = row["selection"], int(row["draw"] == "S")

    if mode.startswith("common"):
        pairs = [p for p in pairs if all(r["C"] for r in p)]
    source = 0 if mode.endswith("P") else draw
    selected = [p[draw] for p in pairs if p[source][row["branch"]]]

    require(
        len(pairs) == row["parent"] and len(selected) == row["n"],
        "Incorrect subgroup size",
    )

    require(
        sum(r["B_f0"] < -band for r in selected) == row["B_f0_win"],
        "Incorrect transfer count",
    )
    chains = ("regain", "persist", "reversal", "rest_chain", "rest_persist")

    for name in (*chains, "C_full", "C_rest", "C_tie", "A_O", "B_reverse"):
        require(
            row[name] == sum(r[name] for r in selected),
            f"Incorrect subgroup count: {name}",
        )


def _counts(pairs: list[Pair]) -> Record:
    """Keep the joint event counts with the primary indicator first."""
    orders = ("A_O", "B_reverse", "joint", "C", "regain", "rest_chain")
    names = (*orders, "T_flip", "m_cross", "q_cross")
    results = {}

    for name in names:
        results[name] = dict(Counter(f"{int(p[name])}{int(s[name])}" for p, s in pairs))
    return results


def check(draws: dict[str, States], tables: Tables) -> Record:
    """Check the exported rows at every threshold against a separate loss ledger."""
    counts = {}
    fields = matrices = subgroups = 0

    for band in (1e-4, 1e-3, 1e-2):
        pairs, checked = _check_states(draws, tables["states"], band)
        fields += checked

        names = {r["group"] for r in tables["subsets"]}
        grouped = {name: [p for p in pairs if _belongs(name, p[0])] for name in names}

        for row in tables["transitions"]:
            if row["epsilon"] == band and row["variable"] in pairs[0][0]:
                _matrix(row, grouped[row["group"]], band)
                matrices += 1

        for row in tables["subsets"]:
            if row["epsilon"] == band:
                _membership(row, grouped[row["group"]], band)
                subgroups += 1
        counts[str(band)] = _counts(pairs)

    source = "independent calculation from raw A and frozen B receipts"

    result = dict(paired=counts, fields=fields, matrices=matrices)
    return dict(result, subgroups=subgroups, source=source)
