"""Scale grids and pair-specific shorter lengths for the initial ablation."""

import math
from itertools import combinations, product
from pathlib import Path
from statistics import median
from typing import NamedTuple

from off_block_hessian.analysis import pilot
from off_block_hessian.analysis.pilot import Case, Contrast, Effects
from off_block_hessian.records.article import Record, json_rows, read_study
from off_block_hessian.records.residual_geometry import gram_spectrum, validated_basis

ARMS = ("full", "off", "rest")
PAIRS = tuple(combinations(ARMS, 2))
Trials = dict[str, Record]


def effects(trials: Trials) -> Effects:
    """Use a common base loss for the three measured candidates."""
    base = trials["full"]["loss_d0"]
    return Effects(*(trials[arm]["loss"] - base for arm in ARMS))


def comparison(trials: Trials) -> Contrast:
    """Compare a pair of full and remaining corrections, including fallback."""
    f, b = trials["full"], trials["rest"]

    return pilot.contrast(
        f["loss"] - f["loss_d0"], b["loss"] - b["loss_d0"],
        f["gates"]["accepted"], b["gates"]["accepted"],
    )


class Ablation(NamedTuple):
    """Grid, three shorter-length pairs and basis diagnostics for one draw."""
    grid: dict[float, Trials]
    matched: dict[tuple[str, str], Trials]
    norms: Record

    basis: Record
    eta: float | None
    cosine: float

    @property
    def unit(self) -> Trials:
        """Original candidates before any rescaling."""
        return self.grid[1.0]

    @property
    def ratio(self) -> float:
        """Full correction length divided by the remainder length."""
        return self.norms["full"] / self.norms["rest"]

    def spectrum(self) -> tuple[float, float, float, float]:
        """Return the Gram spectral error, extremal eigenvalues and condition number."""
        return gram_spectrum(self.basis["represented_factor"])

    def minimum(self, arm: str) -> float:
        """Smallest change from the base on the sampled ray, including zero."""
        return min(row[arm]["loss"] - row[arm]["loss_d0"] for row in self.grid.values())

    def difference(self, first: str, second: str) -> float:
        """Unadjusted loss contrast at the shorter length of this pair."""
        pair = self.matched[first, second]
        return pair[first]["loss"] - pair[second]["loss"]


def _check_trial(trial: Record, measurements: Record) -> None:
    """Check repeats and reproduce all three acceptance tests independently."""
    base = measurements["baselines"]
    key = trial["arm"], trial["candidate"]
    original = measurements["arms"][key[0]][key[1]]

    if any(trial[k] != v for k, v in original.items()):
        raise ValueError(f"Candidate export differs from the measured trial: {key}")

    loss, reference = trial["loss"], trial["loss_d0"]
    if not math.isfinite(loss) or trial["loss_repeats"] != [loss] * 3:
        raise ValueError(f"Invalid repeated loss at {key}")
    if reference != base["d0"][0] or trial["raw_delta_loss"] != loss - reference:
        raise ValueError(f"Inconsistent base loss at {key}")

    tests = pilot.gates(
        trial["step_norm"], base["norm_d0"], trial["model"]["damped"],
        base["model_d0"], loss, reference,
    )

    if trial["gates"] != tests:
        raise ValueError(f"Inconsistent acceptance decision at {key}")


def _check_lengths(pair: Trials, unit: Trials, geometry: Record) -> None:
    """Check both the intended scale and the realised norm for one pair."""
    # Scale the corrections by their solved norms before adding the base step.
    norms = geometry["correction_norms"]
    norm_d0 = geometry["measurements"]["baselines"]["norm_d0"]
    length = min(norms[name] for name in pair)

    if length <= 0 or length < 1e-3 * norm_d0:
        raise ValueError("Unresolved correction length")

    for name, trial in pair.items():
        factor = length / norms[name]
        if trial["norm_match_scale"] != factor or trial["near_zero_correction"]:
            raise ValueError(f"Invalid matched scale for {name}")

        if not math.isclose(length, trial["correction_norm"], rel_tol=1e-5):
            raise ValueError(f"Incorrect matched length for {name}")
        if factor == 1 and trial["loss"] != unit[name]["loss"]:
            raise ValueError(f"Unscaled matched endpoint changed for {name}")


def _cosine(geometry: Record) -> float:
    """Check the squared length identity and recover the off–remainder angle."""
    norms = geometry["correction_norms"]
    dot = geometry["off_rest_dot"]
    difference = norms["full"] ** 2 - norms["rest"] ** 2
    implied = norms["off"] ** 2 + 2 * dot

    if abs(difference - implied) >= 1e-4 or difference * implied <= 0:
        raise ValueError("Inconsistent lengths in the correction sum")
    return dot / (norms["off"] * norms["rest"])


def _ablation(trials: list[Record], geometry: Record, basis: Record) -> Ablation:
    """Separate grid points from trials that share a pair-specific radius."""
    grid: dict[float, Trials] = {alpha: {} for alpha in pilot.GRID}
    matched: dict[tuple[str, str], Trials] = {pair: {} for pair in PAIRS}
    labels = {"matched_" + "__".join(pair): pair for pair in PAIRS}

    for trial in trials:
        _check_trial(trial, geometry["measurements"])
        arm = trial["arm"]

        if trial["kind"] == "scale":
            group = grid[trial["alpha"]]
        else:
            group = matched[labels[trial["candidate"]]]

        if arm in group:
            raise ValueError(f"Duplicate measurement for {arm}")
        group[arm] = trial

    if any(set(group) != set(ARMS) for group in grid.values()):
        raise ValueError("Incomplete grid of candidate losses")

    for pair, group in matched.items():
        if set(group) != set(pair):
            raise ValueError(f"Incomplete matched pair: {pair}")
        _check_lengths(group, grid[1.0], geometry)

    coverage = geometry["coverage"]
    screen = basis["native_screen"]
    if screen["max_entry_error"] != coverage["orthonormality_error"]:
        raise ValueError("Inconsistent single-precision basis screen")

    if screen["status"] != coverage["status"] or screen["eta_action"] != coverage["eta_action"]:
        raise ValueError("Basis screen differs from the original projection")
    eta = pilot.coverage(geometry)
    if eta != screen["eta_action"] or not geometry["correction_additivity"]["passed"]:
        raise ValueError("Inconsistent projection or correction sum")

    return Ablation(grid, matched, geometry["correction_norms"], basis, eta, _cosine(geometry))


def initial(root: Path) -> dict[Case, Ablation]:
    """Join scalar measurements, basis diagnostics and the original draw roster."""
    study = read_study(root, "residual_ablation_v2")
    protocol = study["protocol"]
    keys = set(product(protocol["seeds"], protocol["steps"], pilot.DRAWS.values()))
    states = study["states"]

    draws = [q for s in states for q in s["result"]["drawsets"].values()]
    bases = validated_basis(read_study(root, "residual_basis_geometry"))
    geometry = {pilot.case(q): q for q in draws}
    checks = {pilot.case(q): q for q in bases}

    records: dict[Case, list[Record]] = {}
    for trial in json_rows(root, "tables/residual-ablation.jsonl"):
        records.setdefault(pilot.case(trial), []).append(trial)

    if not (len(bases) == len(draws) == len(keys)):
        raise ValueError("Missing or duplicate initial draw")
    if not (keys == records.keys() == geometry.keys() == checks.keys()):
        raise ValueError("Initial studies cover different constructions")

    return {k: _ablation(records[k], geometry[k], checks[k]) for k in sorted(keys)}


def _reverse_error(root: Path) -> float:
    """Measure repeatability under reversed evaluation order in calibration only."""
    calibration = read_study(root, "residual_ablation_v2")["calibration"]
    draws = calibration["smoke_results"]["drawsets"].values()
    arms = (a for d in draws for a in d["measurements"]["arms"].values())
    return max(abs(v["loss"] - v["reverse_order_loss"]) for a in arms for v in a.values())


def _disagreements(draws: list[Ablation], model: str) -> int:
    """Count opposite model and observed rankings at the shorter length."""
    pairs = [v.matched["full", "rest"] for v in draws]

    return sum(
        (p["full"]["model"][model] - p["rest"]["model"][model])
        * (p["full"]["loss"] - p["rest"]["loss"]) < 0 for p in pairs
    )


def _grid_summary(draws: dict[Case, Ablation]) -> Record:
    """Compare the interaction and its sign change across common multipliers."""
    series = {a: [effects(v.grid[a]) for v in draws.values()] for a in pilot.GRID if a}
    interactions = [x.interaction for group in series.values() for x in group]
    changes = {str(a): sum("sign_change" in x.events() for x in rows) for a, rows in series.items()}

    minima = {}
    for draw in pilot.DRAWS.values():
        group = [v for k, v in draws.items() if k[2] == draw]
        minima[draw] = {a: sum(v.minimum(a) < -pilot.EPS for v in group) for a in ARMS}

    return dict(
        negative=sum(x < 0 for x in interactions),
        below_band=sum(x < -pilot.EPS for x in interactions),
        sign_changes=changes, minima_below_base=minima,
    )


def initial_summary(root: Path, records: dict[Case, Ablation]) -> Record:
    """Summarise the original repeats, scale controls, angles and basis checks."""
    draws = list(records.values())
    grid = [row for v in draws for group in v.grid.values() for row in group.values()]
    matched = [row for v in draws for pair in v.matched.values() for row in pair.values()]
    measured = grid + matched

    changes = [r["raw_delta_loss"] for r in measured if r["alpha"] != 0]
    rank = [v.difference("full", "rest") for v in draws]
    improvements = [v for v in draws if "sign_change" in effects(v.unit).events()]
    kept = [v for v in improvements if comparison(v.unit).applied < -pilot.EPS]

    out: Record = dict(
        grid_evaluations=len(grid), paired_evaluations=len(matched),
        zero_scale_ties=sum(r["alpha"] == 0 and r["raw_delta_loss"] == 0 for r in grid),
        other_unresolved=sum(abs(x) <= pilot.EPS for x in changes),
    )

    out["max_repeat_error"] = max(max(r["loss_repeats"]) - min(r["loss_repeats"]) for r in measured)
    out["reverse_order_error"] = _reverse_error(root)
    out["scale_effects"] = _grid_summary(records)
    out["model_disagreements"] = {q: _disagreements(draws, q) for q in ("damped", "undamped")}

    out["shorter_wins"] = sum(x < -pilot.EPS for x in rank)
    out["isolated_above_remainder"] = sum(v.difference("off", "rest") > pilot.EPS for v in draws)
    out["gains_after_fallback"] = len(kept)

    out["both_accepted_remainder_wins"] = sum(
        comparison(v.matched["full", "rest"]).decisions == "AA"
        and v.difference("full", "rest") > pilot.EPS for v in kept
    )

    out["resolved_bases"] = sum(v.eta is not None for v in draws)
    out["resolved_states"] = len({k[:2] for k, v in records.items() if v.eta is not None})
    factors = [v.basis["represented_factor"] for v in draws]
    out["max_map_difference"] = max(f["map_relative_difference"] for f in factors)
    out["median_cosine"] = median(v.cosine for v in draws)

    out["component_angles"] = [
        dict(seed=s, step=t, draw=d, cosine=v.cosine, degrees=math.degrees(math.acos(v.cosine)))
        for (s, t, d), v in records.items()
    ]
    return out


def basis_extremes(bundle: Record) -> Record:
    """Keep the native projection error separate from the represented Gram spectrum."""
    rows = validated_basis(bundle)
    errors = [row["native_screen"]["max_entry_error"] for row in rows]
    factors = [row["represented_factor"] for row in rows]

    bounds = dict(native_min=min(errors), native_max=max(errors))
    bounds["gram_min"] = min(f["gram_eigen_min"] for f in factors)
    bounds["gram_max"] = max(f["gram_eigen_max"] for f in factors)
    bounds["condition_max"] = max(f["gram_condition"] for f in factors)
    return bounds
