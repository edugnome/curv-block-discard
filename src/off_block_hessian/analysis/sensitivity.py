"""Compare two subspace draws at fixed training states and transfer their decisions."""

from collections.abc import Set
from itertools import product
from math import isfinite
from statistics import mean

from off_block_hessian.records.article import Record, State
from off_block_hessian.records.integrity import require

from . import direction_pairs, directions, quadratic_pairs, transfer
from . import sensitivity_models as models
from .sensitivity_models import CANDIDATES, MODELS, Endpoints
from .transfer import Checkpoint

CELLS = (quadratic_pairs.REFERENCE, *direction_pairs.CELLS)
KEYS = tuple(product(CELLS, directions.SEEDS, directions.STEPS))
THRESHOLDS = (directions.BAND, 1e-3, 1e-2)
DRAWS = {"P": "primary", "S": "sensitivity"}
LENGTHS = ("J", "J_recorded", "J_screened")

_ORIGINAL = ("theta", "base", "full", "rest", "ctrl_U")
ARMS = (*_ORIGINAL, "rest_F", "base_scaled", "full_B", "off")

PAIRS = ("native", "r", "R", "F")
BASE = {"f0": "full", "bF0": "rest_F", "rest0": "rest", "c0": "ctrl_U", "off0": "off"}
Tables = dict[str, list[Record]]
Draws = dict[str, dict[State, Record]]


def sign(value: float, band: float = 0.0) -> int:
    """Use a closed indifference band for loss and exact signs for models."""
    require(isfinite(band) and band >= 0, "Invalid loss tolerance")
    return quadratic_pairs._sign(value, band)


def order(full_vs_rest: float, full_vs_control: float, band: float) -> str:
    """Identify the strict order rest at full length, full, control, or its reverse."""
    f, d = sign(full_vs_rest, band), sign(full_vs_control, band)

    if not f or not d:
        return "tie"
    if f == d:
        return "same"

    return "O" if f > 0 else "reverse"


def _matched(short: float, long: float, band: float) -> str:
    """Compare the same directions at both measured radii."""
    a, b = sign(short, band), sign(long, band)

    if not a or not b:
        return "tie"
    if a != b:
        return "mixed"

    return "full" if a < 0 else "rest"


def _length_winner(length: float, loss: float, band: float) -> str:
    """Opposite signs of the displacement and loss gaps favour the longer step."""

    if not length:
        return "equal"
    if not sign(loss, band):
        return "tie"
    return "longer" if loss * length < 0 else "shorter"


def contrasts(
    loss: Record, accepted: Set[str], pairs: dict[str, transfer.Pair]
) -> Record:
    """Apply decisions from A using the base loss of the current minibatch."""
    result = {key: transfer.difference(loss, pair) for key, pair in pairs.items()}

    for key, (left, right) in pairs.items():
        if left not in CANDIDATES or right not in (*CANDIDATES, "base"):
            continue

        a = left if left in accepted else "base"
        b = right if right in accepted else "base"
        result[key + "_applied"] = loss[a] - loss[b]
    return result


def transfer_mean(rows: list[Record]) -> Record:
    """Average paired differences over all frozen transfer batches before ranking."""
    require(len(rows) == len(transfer.BATCHES), "Incomplete transfer")
    return {name: mean(r[name] for r in rows) for name in rows[0]}


def _gate_rows(index: Record, construction: transfer.Construction) -> list[Record]:
    """Retain the three measured inequalities and the first rejection reason."""
    a = construction.record
    loss, base = construction.loss, a["models"]["base"]
    rows = []

    for arm in CANDIDATES:
        point = a["models"][arm]

        row = dict(
            index, candidate=arm, step_norm=point["norm"], limit=2 * base["norm"]
        )
        row.update(m=point["model"], m0=base["model"], ce=loss[arm], base=loss["base"])
        rows.append(dict(row, **a["gates"][arm]))

    return rows


def _check_design(a: Record, reduced: Record, draw: str) -> None:
    """Bind the rank, spectrum, candidate roles and FP64 base to this draw."""
    geo = a["geometry"]
    require(geo["drawset"] == DRAWS[draw], "Incorrect probe draw")
    require(geo.get("pair_rule", "coupling") == "coupling", "Unexpected pair ranking")
    scores = direction_pairs._field(geo, "coupling")

    eligible = [pair for pair, value in scores.items() if value > 0.1]
    ranked = sorted(eligible, key=scores.__getitem__, reverse=True)[:3]

    require(
        bool(ranked) and ranked == list(map(tuple, geo["selected_pairs"])),
        "Different coupling selection",
    )
    require(set(a["gates"]) == set(CANDIDATES), "Incorrect decision set")

    require(set(a["models"]) == {"base", *CANDIDATES}, "Incorrect model set")
    require(a["spectrum"] == reduced["mu"], "Different reduced spectrum")
    require(len(reduced["mu"]) == a["control"]["rank"], "Different correction rank")
    require(a["models"]["base"]["norm"] > 0, "Undefined base norm")

    base = reduced["displacements"]["base"]
    squared = reduced["d0_sq"]
    require(
        abs(base**2 - squared) <= 1e-8 + 1e-5 * abs(squared), "Inconsistent base norm"
    )


def _geometry(index: Record, a: Record) -> Record:
    """Keep the physical radii distinct from the norms of the total steps."""

    geo = a["geometry"]
    norms = geo["correction_norms"]
    full, rest = norms["full"], norms["rest"]
    row = dict(index, F_norm=full, b_norm=rest)
    row.update(radius=min(full, rest), large_radius=max(full, rest))

    row.update(rank=a["control"]["rank"], gram_before=a["control"]["gram_before"])
    pairs = geo["selected_pairs"]
    return dict(row, pairs=pairs, head_pairs=sum("head" in p for p in pairs))


def _lengths(a: Record, reduced: Record) -> Record:
    """Compare native double-precision and recorded displacement differences."""
    lengths = reduced["displacements"]
    control, rest = lengths["ctrl_U"], lengths["rest_F"]
    recorded = a["control"]["ctrl_norm"] - a["models"]["rest_F"]["norm"]
    require(max(control, rest) > 0, "Undefined relative displacement gap")

    gap = control - rest
    row = dict(J=gap, J_recorded=recorded, J_relative=abs(gap) / max(control, rest))
    row.update(control_length=control, rest_F_length=rest)
    return dict(row, penalty_gap=reduced["checks"]["penalty_difference"])


def _loss_pairs(endpoints: dict[str, transfer.Pair]) -> dict[str, transfer.Pair]:
    """Use the same matched radii for models, construction and transfer."""
    pairs = {"native": transfer.PROPOSED}
    pairs.update({k: endpoints[k] for k in ("r", "R", "F", "D", "T")})
    pairs.update({key: (arm, "base") for key, arm in BASE.items()})
    return pairs


def _trial_rows(
    index: Record, state: Checkpoint, pairs: Endpoints, tables: Tables
) -> Record:
    """Keep individual B contrasts beside the single mean that enters the analysis."""

    accepted = state.a.accepted
    observations = [state.a.loss, *state.batches]
    rows = []

    for batch, loss in zip(directions.BATCHES, observations, strict=True):
        applied = {
            k + "_applied": loss[k if k in accepted else "base"] for k in CANDIDATES
        }

        tables["trials"].append(dict(index, batch=batch, **loss, **applied))
        rows.append(contrasts(loss, accepted, pairs))
        if batch != "A":
            tables["individual"].append(dict(index, batch=batch, **rows[-1]))

    result: Record = {}
    for name, row in (("A", rows[0]), ("B", transfer_mean(rows[1:]))):
        require(
            abs(row["F"] - row["D"] - row["T"]) < 1e-12, "Loss shift does not add up"
        )

        result.update({name + "_" + k: v for k, v in row.items()})
    return dict(result, gap=result["B_D"] - result["A_D"])


def observe(
    state: Checkpoint, draw: str, reduced: Record, repeat: Record, tables: Tables
) -> Record:
    """Reconstruct one draw from the recorded measurements before classifying transfer outcomes."""

    cell, seed, step = state.key
    index = dict(cell=cell, seed=seed, step=step, draw=draw)
    a = state.a.record
    _check_design(a, reduced, draw)
    endpoints = quadratic_pairs._endpoints(a, reduced)

    pairs = _loss_pairs(endpoints)
    row = _geometry(index, a)
    accepted = state.a.accepted
    row.update({"pass_" + k: k in accepted for k in CANDIDATES})
    row.update({"double_" + k: accepted.isdisjoint(pairs[k]) for k in PAIRS})

    row.update(C=len(accepted) == len(CANDIDATES), **_lengths(a, reduced))

    live = (
        repeat["P_direct"]
        if draw == "P"
        else dict(a["models"], ctrl_U=a["control_model"])
    )

    values, checks = models.replay(index, a, reduced, live, endpoints)
    tables["model_values"].extend(values)
    tables["model_audit"].extend(checks)

    metrics = {f"{v['model']}_{v['pair']}": v["delta"] for v in checks}

    for model in MODELS:
        shift = metrics[model + "_F_same_graph"] - metrics[model + "_D"]
        require(
            abs(shift - metrics[model + "_T"]) < 1e-10, "Inconsistent same-graph shift"
        )

    row.update(direct_penalty_gap=metrics["m_D"] - metrics["q_D"], **metrics)
    row.update({f"{v['model']}_{v['pair']}_safe": not v["disputed"] for v in checks})
    tables["gates"].extend(_gate_rows(index, state.a))
    row.update(_trial_rows(index, state, pairs, tables))
    return row


def _branches(row: Record, band: float) -> None:
    """Separate matched reversals from loss of eligibility at either radius."""
    row["native_group"] = {1: "rest", -1: "full", 0: "tie"}[sign(row["A_native"], band)]
    for branch in ("full", "rest", "tie"):
        row["C_" + branch] = row["C"] and row["native_group"] == branch

    row["reversal"] = row["C_full"] and row["A_both"] == "rest"
    row["regain"] = row["reversal"] and row["A_D"] < -band
    row["persist"] = row["C_full"] and row["A_both"] == "full"
    row["rest_persist"] = row["C_rest"] and row["A_both"] == "rest"
    row["rest_chain"] = row["rest_persist"] and row["A_D"] < -band

    row["O_admitted"] = row["A_O"] and row["pass_full"] and row["pass_rest_F"]
    row["O_both_rest"] = row["A_O"] and row["A_both"] == "rest"


def threshold(raw: Record, band: float) -> Record:
    """Classify the same observations at one loss tolerance, leaving gates fixed."""
    row = dict(raw, epsilon=band)
    row["J_screened"] = 0 if row["J_relative"] <= 1e-5 else row["J"]

    for prefix in ("A_", "B_"):
        outcome = order(row[prefix + "F"], row[prefix + "D"], band)
        row[prefix + "order"] = outcome

        row[prefix + "O"] = outcome == "O"
        row[prefix + "reverse"] = outcome == "reverse"

        for key in LENGTHS:
            row[prefix + "length_" + key] = _length_winner(
                row[key], row[prefix + "T"], band
            )
        row[prefix + "both"] = _matched(row[prefix + "r"], row[prefix + "R"], band)

    row["joint"] = row["A_O"] and row["B_reverse"]
    a, b = sign(row["A_T"], band), sign(row["B_T"], band)
    row.update(T_flip=a * b < 0, T_pos_neg=a > 0 > b, T_neg_pos=a < 0 < b)
    _branches(row, band)

    for model in MODELS:
        f, d = row[model + "_F_same_graph"], row[model + "_D"]
        row[model + "_shift"] = f > d
        row[model + "_cross"] = f > 0 > d

        for k in ("r", "R", "F", "D", "T"):
            row[f"{model}_wrong_{k}"] = (
                sign(row[f"{model}_{k}"]) * sign(row[f"A_{k}"], band) < 0
            )
    return row
