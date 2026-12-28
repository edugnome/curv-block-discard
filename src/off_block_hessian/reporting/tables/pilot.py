"""Endpoint and residual ablations at the pilot and main-series checkpoints."""

from collections import Counter
from pathlib import Path

from off_block_hessian.analysis import pilot, pilot_ablation, pilot_comparison
from off_block_hessian.analysis.pilot_replay import FollowUp, follow_up
from off_block_hessian.records.article import Record, json_rows, read_study
from off_block_hessian.reporting.rows import body, row, signed

EXAMPLE = ("resnet18-cub", 104, 20)

MAIN = {
    "isolated_harm": "$o$ raises loss relative to K-FAC",
    "conditional_gain": "Adding $o$ to $b$ lowers loss",
    "sign_change": "Both of the preceding conditions",

    "full_improves": r"\quad Of these, $f$ also improves on K-FAC",
    "only_full": "$o$ and $b$ each raise loss, but $f$ lowers it",
}

COMPONENTS = {
    "negative_interaction": r"$I_A<-\eps$",
    "isolated_harm": r"$\ell_A(\ovc)>\eps$",
    "conditional_gain": r"$\ell_A(\fv)-\ell_A(\bv)<-\eps$",
    "sign_change": "Both of the preceding two conditions",

    "full_improves": r"\quad Also $\ell_A(\fv)<-\eps$",
    "both_improve": r"\quad Also $\ell_A(\fv),\ell_A(\bv)<-\eps$",
    "only_full": r"Only $\fv$ improves on K-FAC",
}


def _main(totals: dict[str, Counter[str]]) -> str:
    """Show marginal counts for the initial and two paired constructions."""
    lines = []

    for event, label in MAIN.items():
        cells = (f"{totals[d][event]:2d}" for d in ("initial", "P", "S"))
        width = max(50, len(label) + 5)
        lines.append(row(label.ljust(width), *cells))

    return body(lines)


def _components(totals: dict[str, Counter[str]]) -> str:
    """Include the intersection of the two main constructions by checkpoint."""
    groups = ("initial", "P", "S", "both")
    return body(
        row(label, *(totals[d][event] for d in groups)) for event, label in COMPONENTS.items()
    )


def _refresh(key: pilot.Checkpoint, v: pilot.Refresh) -> str:
    """Show the measured slope signs and refreshed-minus-original losses."""
    sign = "$-$" if v.predicted < 0 else "$+$" if v.predicted > 0 else "$0$"
    return row(*key, sign, "Yes" if v.actual > 0 else "No", signed(v.grid), signed(v.matched))


def _relu(key: pilot.Checkpoint, v: pilot.Refresh) -> str:
    """Measure each gain relative to the base of the corresponding network."""
    values = v.gain, -v.grid, v.relu_gain, v.base_shift, v.full_shift
    return row(*key, *(f"${x:.4f}$" for x in values))


def _initial(key: pilot.Case, draw: pilot_ablation.Ablation, repeat: FollowUp) -> str:
    """Combine the original grid with the two native follow-up radii."""
    unit = pilot_ablation.comparison(draw.unit)
    lower, upper = repeat.lower[key], repeat.upper[key]
    grid = draw.minimum("full") - draw.minimum("rest")
    values = (unit.raw, unit.applied, grid, lower.raw, upper.raw)

    return row(*key, f"{draw.ratio:.4f}", *map(signed, values), lower.decisions, upper.decisions)


def _basis(key: pilot.Case, draw: pilot_ablation.Ablation) -> str:
    """Distinguish the native projection test from the represented Gram matrix."""
    error = draw.basis["native_screen"]["max_entry_error"]
    geometry = draw.basis["represented_factor"]
    size = f"{geometry['retained_columns']}/{geometry['raw_columns']}"
    test = "$+$" if error <= 1e-4 else "$-$"

    spectral_error, *spectrum = draw.spectrum()
    return row(
        *key, size, f"{1e4 * error:.3f}", test, f"{1e4 * spectral_error:.3f}",
        *(f"{x:.6f}" for x in spectrum), f"{100 * geometry['map_relative_difference']:.4f}",
    )


def _combination(draw: str, v: pilot_ablation.Ablation) -> str:
    """Compare each component with the sum and the shortened remainder."""
    unit = pilot_ablation.effects(v.unit)
    rest = v.matched["full", "rest"]["rest"]
    change = rest["loss"] - rest["loss_d0"]

    return row(
        draw, signed(unit.off), signed(unit.rest), signed(unit.full), f"{v.ratio:.4f}",
        signed(change), signed(v.difference("full", "rest")),
    )


def _compact(*cells: object) -> str:
    """Omit the space before the row terminator in narrow tables."""
    return " & ".join(map(str, cells)) + r"\\"


def _arms(key: pilot.Case, v: pilot_ablation.Ablation) -> str:
    """Pair each unit loss and decision with the minimum along the same ray."""
    cells: list[str] = []

    for arm in pilot_ablation.ARMS:
        trial = v.unit[arm]
        decision = "A" if trial["gates"]["accepted"] else "R"
        change = trial["loss"] - trial["loss_d0"]

        best = v.minimum(arm)
        cells.extend((f"{signed(change)} {decision}", signed(best) if best else f"${best:.5f}$"))
    return _compact(*key, *cells)


def _matches(key: pilot.Case, v: pilot_ablation.Ablation) -> str:
    """Use a separate shorter length for each pair and leave unresolved energy blank."""
    full_rest = v.difference("full", "rest")
    full_off = v.difference("full", "off")
    off_rest = v.difference("off", "rest")
    estimate = "--" if v.eta is None else f"{v.eta:.4f}"

    return _compact(
        *key, signed(full_rest), signed(full_off),
        signed(off_rest, 4 if abs(off_rest) >= 1 else 5), estimate,
    )


def _example(draw: str, a: Record) -> str:
    """Compare a single paired checkpoint with its transverse control."""
    losses, = a["reads"]
    f, b = pilot_comparison.shorter_pair(a)
    endpoints = (f"{losses[k]:.6f}" for k in ("base", "full", "rest"))

    gaps = (
        losses["full"] - losses["rest"], losses[f] - losses[b], losses["full"] - losses["ctrl_U"],
    )
    cells = (signed(x).replace("+0.", "+.").replace("-0.", "-.") for x in gaps)
    return _compact(draw, *endpoints, *cells)


def tables(root: Path) -> dict[str, str]:
    """Build the component comparison and all nine pilot tables from scalar trials."""
    probes = pilot.refreshes(root)
    draws = pilot_ablation.initial(root)
    series = pilot_comparison.main_series(root)
    totals = pilot_comparison.counts(draws, series)

    if {k[:2] for k in draws} != probes.keys():
        raise ValueError("Endpoint and ablation studies cover different checkpoints")
    repeat = follow_up(root, draws)
    result = {"main.3": _main(totals)}

    result["D.1"] = body(_refresh(k, v) for k, v in probes.items())
    result["D.2"] = body(_relu(k, v) for k, v in probes.items())
    result["D.3"] = body(_initial(k, v, repeat) for k, v in draws.items())
    result["D.4"] = body(_basis(k, v) for k, v in draws.items())
    result["D.5"] = _components(totals)

    result["D.6"] = body(_combination(d, draws[42, 60, d]) for d in series)
    result["D.7"] = body(_arms(k, v) for k, v in draws.items())
    result["D.8"] = body(_matches(k, v) for k, v in draws.items())
    result["D.9"] = body(_example(d, states[EXAMPLE]["a"]) for d, states in series.items())
    return result


def summary(root: Path) -> Record:
    """Collect supporting measurements for the intervention and basis comparisons."""
    draws = pilot_ablation.initial(root)
    series = pilot_comparison.main_series(root)

    probes = pilot.refreshes(root)
    results: Record = dict(
        interventions=pilot.intervention_summary(probes),
        ablation=pilot_ablation.initial_summary(root, draws),

        follow_up=follow_up(root, draws).diagnostics,
        comparison=pilot_comparison.comparison_summary(root, draws, series),
    )

    results["paired_example"] = {
        draw: pilot_comparison.example_diagnostics(states[EXAMPLE]["a"])
        for draw, states in series.items()
    }

    results["calibrated"] = pilot.calibrated_preferences(read_study(root, "causal_pilot"))
    basis = read_study(root, "residual_basis_geometry")
    results["basis_extremes"] = pilot_ablation.basis_extremes(basis)

    checks = "records/pilot-checks.jsonl"
    if (root / "data" / checks).is_file():
        results["hook_controls"] = pilot.hook_summary(json_rows(root, checks), probes)

    return results
