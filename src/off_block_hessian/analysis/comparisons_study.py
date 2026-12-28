"""Match stored losses, acceptance decisions and control diagnostics by checkpoint."""

import csv
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from off_block_hessian.analysis import comparisons as cmp
from off_block_hessian.analysis import directions as design
from off_block_hessian.analysis import transfer as tr
from off_block_hessian.records import article
from off_block_hessian.records.article import Record, State, States

REFERENCE = "resnet50-cars"
CONFIGURATIONS = (REFERENCE, "resnet50-cub", "resnet18-cars", "resnet18-cub")
ARMS = ("full", "rest", "rest_F", "full_B")
EXAMPLE = ("resnet18-cub", 105, 20)


class Study(NamedTuple):
    """Paired reconstructions, their numerical errors and the A-only mass event."""

    draws: cmp.Draws
    geometry: dict[str, dict[str, float]]
    mass: cmp.Keys


Index = dict[tuple[str, State, str], dict[str, str]]


def _index(root: Path, table: str, column: str) -> Index:
    """Index the scalar exports solely for comparison with the original records."""
    data = article.read_data(root, f"directions/{table}.csv")
    rows: Index = {}

    for row in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        key = row["cell"], int(row["seed"]), int(row["step"])
        index = row["draw"], key, row[column]
        if index in rows:
            raise ValueError(f"Duplicate {table} observation: {index}")

        rows[index] = row
    return rows


def _check_trial(row: dict[str, str], loss: Record, passed: frozenset[str]) -> None:
    """Compare proposed and applied losses with the independent trial export."""
    if any(float(row[name]) != value for name, value in loss.items()):
        raise ValueError("Exported and recorded endpoint losses differ")

    for arm in ARMS:
        applied = arm if arm in passed else "base"
        if float(row[arm + "_applied"]) != loss[applied]:
            raise ValueError(f"Incorrect fallback for {arm}")


def _check_gate(row: dict[str, str], a: Record, arm: str) -> None:
    """Compare the inputs and outcomes of each acceptance test with the export."""
    models, loss, gate = a["models"], a["reads"][0], a["gates"][arm]
    model, base = models[arm], models["base"]

    values = dict(step_norm=model["norm"], limit=2 * base["norm"])
    values.update(m=model["model"], m0=base["model"], ce=loss[arm], base=loss["base"])
    if any(not isfinite(v) or float(row[k]) != v for k, v in values.items()):
        raise ValueError(f"Inconsistent test inputs for {arm}")

    if any(row[k] != ("NA" if v is None else str(v)) for k, v in gate.items()):
        raise ValueError(f"Inconsistent test outcome for {arm}")


def _check_construction(a: Record, key: State) -> None:
    """Check the recorded lengths and the identity of the construction batch."""
    if a["phase"] != "A" or (a["seed"], a["step"]) != key[1:] or a["qc"] != "PASS":
        raise ValueError(f"Invalid construction batch at {key}")

    control = a["control"]
    lengths = control["f_norm"], control["b_norm"]
    if control["status"] != "ok" or not all(isfinite(x) and x > 0 for x in lengths):
        raise ValueError(f"Missing control or invalid correction length at {key}")

    shorter = "full" if control["f_norm"] <= control["b_norm"] else "rest"
    if a["scales"]["shorter"] != shorter:
        raise ValueError(f"Inconsistent shorter correction at {key}")


def _check_pair(key: State, first: Record, second: Record) -> None:
    """P and S must use the same capture, images and uncorrected losses."""
    if first["a"]["capture_sha256"] != second["a"]["capture_sha256"]:
        raise ValueError(f"Unpaired captures at {key}")
    if first["b"]["batches"] != second["b"]["batches"]:
        raise ValueError(f"Unpaired minibatches at {key}")

    for record in (first, second):
        b = record["b"]
        if (b["seed"], b["step"]) != key[1:]:
            raise ValueError(f"Invalid transfer batch at {key}")

    p = {"A": first["a"]["reads"], **first["b"]["reads"]}
    s = {"A": second["a"]["reads"], **second["b"]["reads"]}
    for batch in design.BATCHES:
        if any(p[batch][0][arm] != s[batch][0][arm] for arm in ("theta", "base")):
            raise ValueError(f"Unpaired reference loss at {key}, batch {batch}")


def _checkpoint(
    draw: str, trial: tr.Checkpoint, trials: Index, gates: Index
) -> cmp.Checkpoint:
    """Rank proposals only after averaging over the four additional batches."""
    key, a = trial.key, trial.a.record
    _check_construction(a, key)

    if a["gates"].keys() != set(ARMS):
        raise ValueError(f"Incomplete decisions at {key}")
    for arm in ARMS:
        _check_gate(gates.pop((draw, key, arm)), a, arm)

    passed = trial.a.accepted
    losses = (trial.a.loss, *trial.batches)
    for batch, loss in zip(("A", *tr.BATCHES), losses, strict=True):
        _check_trial(trials.pop((draw, key, batch)), loss, passed)

    return cmp.Checkpoint(
        trial.a, cmp.contrasts(trial.a.loss, passed), cmp.contrasts(trial.b, passed)
    )


def _capture(a: Record, reduced: Record) -> float:
    """Use the native Gram matrix only for a resolved off-block action."""
    geo = a["geometry"]
    coverage = geo["coverage"]
    if geo["residual_norms"]["off"] <= coverage["resolution_norm"]:
        raise ValueError("Off-block action below reconstruction resolution")

    if not geo["split_checks"]["passed"] or not geo["correction_additivity"]["passed"]:
        raise ValueError("Inconsistent residual or correction split")
    if not all(item["passed"] for item in geo["replay_checks"].values()):
        raise ValueError("Gradient or loss did not reproduce on the construction batch")

    gram, off = reduced["G"], reduced["projections"]["off"]
    if len(gram) != a["control"]["rank"]:
        raise ValueError("Inconsistent basis dimension")
    return cmp.projection_fraction(gram, off, coverage["denominator"])


def _geometry(states: States, reduced: States) -> dict[str, float]:
    """Summarise measured control errors and Gram-corrected action fractions."""
    if states.keys() != reduced.keys():
        raise ValueError("Reduced systems and measurements refer to different states")
    fractions = {k: _capture(r["a"], reduced[k]) for k, r in states.items()}

    controls = [r["a"]["control"] for r in states.values()]
    for c in controls:
        if abs(c["c_norm"] / c["f_norm"] - 1) != c["norm_control_relerr"]:
            raise ValueError("Inconsistent correction length error")

        if abs(c["ctrl_norm"] / c["full_norm"] - 1) != c["norm_displacement_relerr"]:
            raise ValueError("Inconsistent displacement length error")

    # The transformed Gram and recovery errors were measured on the full vectors.
    fields = ("gram_before", "gram_after", *design.ERRORS, "realised_relerr")
    if not all(isfinite(c[f]) and c[f] >= 0 for c in controls for f in fields):
        raise ValueError("Invalid control error")

    stats = {f: max(c[f] for c in controls) for f in fields}
    stats["min_capture"] = min(fractions.values())
    stats["max_capture"] = max(fractions.values())
    stats["example_capture"] = fractions[EXAMPLE]
    stats["within_gram"] = sum(c["gram_before"] <= 1e-4 for c in controls)

    stats["min_rank"] = min(c["rank"] for c in controls)
    stats["max_rank"] = max(c["rank"] for c in controls)
    stats["min_eig"] = min(c["min_eig"] for c in controls)
    stats["max_eig"] = max(c["max_eig"] for c in controls)
    return stats


def _mass_events(primary: States, mass: States) -> cmp.Keys:
    """Pair M to P on the extension only, using M's own shorter length on A."""
    if mass.keys() != {k for k in primary if k[0] != REFERENCE}:
        raise ValueError("The mass-ranked and extension checkpoints differ")

    opposed = set()
    for key, m in mass.items():
        _check_construction(m, key)

        p = primary[key]["a"]
        if m["capture_sha256"] != p["capture_sha256"]:
            raise ValueError(f"Unpaired mass-ranked capture at {key}")

        if any(m["reads"][0][k] != p["reads"][0][k] for k in ("theta", "base")):
            raise ValueError(f"Unpaired mass-ranked base losses at {key}")

        if tr.Construction(m).disagreement():
            opposed.add(key)

    return opposed


def load(root: Path) -> Study:
    """Read both reconstructions and join the mass comparison on common support."""
    p, s = (article.paired_states(root, draw) for draw in "PS")
    expected = {
        (c, i, t) for c in CONFIGURATIONS for i in design.SEEDS for t in design.STEPS
    }

    if p.keys() != expected or s.keys() != expected:
        raise ValueError("Incomplete or unexpected paired study design")

    trials = _index(root, "trials", "batch")
    gates = _index(root, "gates", "candidate")
    geometry = {}
    draws = []

    for draw, states in (("P", p), ("S", s)):
        points = tr.checkpoints(states)
        series = {k: _checkpoint(draw, v, trials, gates) for k, v in points.items()}
        draws.append(series)

        reduced = article.paired_states(root, draw, reduced=True)
        geometry[draw] = _geometry(states, reduced)

    for key in p:
        _check_pair(key, p[key], s[key])

    if trials or gates:
        raise ValueError("Unexpected trial or decision export")
    mass = _mass_events(p, article.mass_states(root))
    return Study((draws[0], draws[1]), geometry, mass)
