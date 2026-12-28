"""Validate coupling-ranked and mass-ranked corrections on the same batch A."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from itertools import combinations, product

# isort: split
from pathlib import Path

from off_block_hessian.analysis import direction_matrix as matrix
from off_block_hessian.analysis import directions as study
from off_block_hessian.analysis.directions import Row
from off_block_hessian.records.integrity import require, sha

CELLS = ("resnet18-cars", "resnet18-cub", "resnet50-cub")
GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")
PAIRS = tuple(combinations(GROUPS, 2))
Pair = tuple[str, str]


def keys() -> list[tuple[str, int, int]]:
    """List the paired checkpoints in receipt order."""
    return list(product(CELLS, study.SEEDS, study.STEPS))


def label(cell: str, seed: int, step: int) -> str:
    """Give the receipt identifier for a checkpoint."""
    return f"{cell}_{seed}_{step}"


def _reference_state(folder: Path, capture: Row, step: int) -> Row:
    """Bind the construction record to the saved checkpoint and input inventory."""
    raw = (folder / f"{step}-A.json").read_bytes()
    entry = dict(A=json.loads(raw), A_sha256=sha(raw))
    info = capture["states"][str(step)]
    hashes = ("manifest_sha256", "gradient_sha256", "step_sha256", "capture_sha256")

    entry.update({name: info[name] for name in hashes})
    entry["inventory_sha256"] = capture["provenance"]["input_sha256"]
    return entry


def reference(cells: Path) -> Row:
    """Validate the verified cell records and export the coupling-ranked A partners."""
    records = {}
    for cell in CELLS:
        root = cells / cell
        matrix.checked_cell(root, cell)

        for seed in study.SEEDS:
            folder = root / matrix.OBSERVATIONS / f"seed_{seed}"

            capture = json.loads((folder / "capture.json").read_bytes())
            for step in study.STEPS:
                records[label(cell, seed, step)] = _reference_state(
                    folder, capture, step
                )

    return records


def endpoint(a: Row, band: float = study.BAND) -> Row:
    """Classify model and loss preferences before any acceptance filter."""
    row = matrix.rank_state(a, None, historical=False)
    model, undamped, loss = row["model_r"], row["undamped_r"], row["A_r"]
    row.update(event=model < 0 and loss > band, reverse=model > 0 and loss < -band)
    row["unresolved"] = model == 0 or abs(loss) <= band

    row["q_event"] = undamped < 0 and loss > band
    row["q_opposite"] = row["q_event"] or (undamped > 0 and loss < -band)
    row["order"] = row["A_F"] > band and row["A_control"] < -band
    return row


def transitions(events: Sequence[tuple[bool | None, bool | None]]) -> Row:
    """Count all four combinations of event status under P and M for matched observations."""
    require(all(type(x) is bool for pair in events for x in pair), "Unmeasured event")
    outcomes = product((True, False), repeat=2)
    both, lost, new, neither = (events.count(pair) for pair in outcomes)

    counts = dict(n=len(events), P=both + lost, M=both + new)
    counts.update(both=both, lost=lost, new=new, neither=neither, agree=both + neither)
    return counts


def _field(geo: Row, name: str) -> dict[Pair, float]:
    """Read a complete ordered list of finite non-negative pair scores."""
    scores = geo[name]
    require([tuple(x["pair"]) for x in scores] == list(PAIRS), "Invalid block pairs")
    valid = all(math.isfinite(x["value"]) and x["value"] >= 0 for x in scores)
    require(valid, f"Invalid pair score in {name}")

    return {(x["pair"][0], x["pair"][1]): x["value"] for x in scores}


def _check_ranking(
    geo: Row, scores: dict[Pair, float], threshold: float | None
) -> None:
    """Retain up to three eligible pairs, with a threshold only for coupling."""
    eligible = [pair for pair in PAIRS if threshold is None or scores[pair] > threshold]
    expected = sorted(eligible, key=scores.__getitem__, reverse=True)[:3]

    selected = list(map(tuple, geo["selected_pairs"]))
    require(bool(expected) and expected == selected, "Invalid selected pairs")


def _check_fractions(geo: Row, diag: Row, off: float) -> None:
    """Reconstruct the off-block fraction, separation threshold and their margin."""
    diagonal = sum(v * v for v in diag.values())
    phi, sep = off / (diagonal + off), 1 - diagonal / sum(diag.values()) ** 2
    for name, value in [("phi", phi), ("phi_sep", sep), ("margin", sep - phi)]:
        matches = math.isclose(geo[name], value, abs_tol=1e-12, rel_tol=1e-12)

        require(matches, f"Invalid {name}")


def check_geometry(p: Row, m: Row) -> None:
    """Check both pair rankings and reconstruct the geometry from raw block norms."""
    if "probe_layout" in p:
        require(p["probe_layout"] == m.get("probe_layout"), "Different block probe requests")

    raw = _field(m, "offdiag_sq")
    coupling, old = _field(m, "coupling"), _field(p, "coupling")
    diag = m["diag_frob"]
    valid = all(math.isfinite(x) and x > 0 for x in diag.values())

    require(set(diag) == set(GROUPS) and valid, "Invalid diagonal block norms")

    for v, w in PAIRS:
        score = math.sqrt(raw[v, w]) / math.sqrt(diag[v] * diag[w])
        require(math.isclose(coupling[v, w], score, rel_tol=1e-12), "Coupling mismatch")
        drift = abs(coupling[v, w] - old[v, w])
        require(drift <= 1e-6 + 1e-4 * old[v, w], "Coupling probe drift")

    _check_ranking(p, old, 0.1)
    _check_ranking(p, coupling, 0.1)
    _check_ranking(m, raw, None)
    _check_fractions(m, diag, 2 * sum(raw.values()))

    for name in ("full", "rest", "off"):
        previous = p["residual_norms"][name]
        drift = abs(m["residual_norms"][name] - previous)
        require(drift <= 1e-6 + 1e-4 * previous, f"Residual drift for {name}")


def _check_invariance(seed: int, step: int, digest: str, a: Row) -> None:
    """Require the same saved state and a read that leaves state and RNG unchanged."""
    identity = a["seed"], a["step"], a["phase"], a["capture_sha256"], a["qc"]
    expected = seed, step, "A", digest, "PASS"
    require(identity == expected and a["state_and_rng_unchanged"], "State differs")


def _check_probes(a: Row, seed: int, rule: str) -> None:
    """Check selection, reduced rank, Hessian products and replay diagnostics."""
    g = a["geometry"]
    selection = g.get("pair_rule", "coupling"), g["drawset"], g["seeds"]
    expected = rule, "primary", dict(coupling=100003 + seed, basis=200003 + seed)
    require(selection == expected, "Invalid selection rule, draw set or seeds")

    count = len(g["selected_pairs"])
    spectrum = a["spectrum"]
    rank = len(spectrum)
    valid = 1 <= count <= 3 and 0 < rank <= 10 * count and rank == a["control"]["rank"]

    require(
        valid and all(map(math.isfinite, spectrum)), "Invalid basis rank or spectrum"
    )

    budget = dict(masked_and_base=7, power_and_basis=68 * count, reduced=rank)
    budget.update(models=4, block_probes=210)
    require(g["hvp"] == budget, "Invalid probe budget")
    replay = all(x["passed"] for x in g["replay_checks"].values())
    require(g["split_checks"]["passed"] and replay, "Split or replay check failed")


def _check_losses(a: Row) -> None:
    """Validate the control tolerances, the loss roster and all acceptance decisions."""
    control = a["control"]
    valid = all(0 <= control[k] <= 1e-5 for k in (*study.ERRORS, "realised_relerr"))
    require(valid and control["gram_after"] <= 1e-9, "Control geometry check failed")

    loss = a["reads"][0]
    valid = len(a["reads"]) == 1 and set(loss) == set(study.MEASURES)
    require(
        valid and all(math.isfinite(x) and x >= 0 for x in loss.values()), "A roster"
    )

    models, gates = a["models"], a["gates"]
    require(set(models) == {"base", *study.GATED}, "Invalid model roster")
    require(set(gates) == set(study.GATED), "Invalid gate roster")
    for arm in study.GATED:
        matrix.verify_decision(arm, models, loss, gates[arm])


def _check_radii(a: Row) -> None:
    """Verify native correction norms and their matched-radius counterparts."""
    norms = a["geometry"]["correction_norms"]
    full, rest = norms["full"], norms["rest"]
    shorter = "full" if full <= rest else "rest"
    require(min(full, rest) > 0 and a["scales"]["shorter"] == shorter, "Invalid radius")

    expected = dict(full=full, rest=rest, rest_F=full, full_B=rest)
    for arm, radius in expected.items():
        actual = a["models"][arm]["correction"]

        require(
            math.isclose(actual, radius, rel_tol=1e-5), f"Correction norm for {arm}"
        )


def check_shared_losses(p: Row, m: Row) -> None:
    """Allow the registered absolute replay error on the two unchanged endpoints."""
    for name in ("theta", "base"):
        drift = abs(p["reads"][0][name] - m["reads"][0][name])
        require(drift <= 1e-4, f"Drift in shared loss for {name}")


def validate_pair(cell: str, seed: int, step: int, ref: Row, m: Row) -> None:
    """Check provenance and numerical agreement before comparing the two proposals."""
    p = ref["A"]
    partner = m["cell"] == cell and m["P_sha256"] == ref["A_sha256"]
    require(partner, "Wrong coupling-ranked partner")

    for a, rule in ((p, "coupling"), (m, "mass")):
        _check_invariance(seed, step, ref["capture_sha256"], a)

        _check_probes(a, seed, rule)
        _check_losses(a)
        _check_radii(a)
        endpoint(a)

    check_shared_losses(p, m)
    check_geometry(p["geometry"], m["geometry"])
