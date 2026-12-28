"""LaTeX rows for correction rankings, step agreement and block spectra."""

from pathlib import Path

from off_block_hessian.analysis import quadratic_pairs as pairs
from off_block_hessian.analysis import quadratic_steps as steps
from off_block_hessian.analysis import quadratic_summary as stats
from off_block_hessian.analysis.quadratic import reciprocal_example
from off_block_hessian.reporting.rows import body, row, signed


def _scientific(value: float) -> str:
    """Show a three-significant-figure mantissa and a decimal exponent."""
    mantissa, power = f"{value:.2e}".split("e")
    exponent = str(int(power))
    if len(exponent) > 1:
        exponent = "{" + exponent + "}"

    return rf"${mantissa}\times10^{exponent}$"


def _gaps(draws: dict[str, pairs.Draw]) -> str:
    """Normalised gap terms for each draw and control."""
    lines = []
    controls = {"rest_F": r"$\mathbf b_F$", "ctrl_U": r"$\mathbf c_U$"}

    for draw, group in draws.items():
        for control, label in controls.items():
            gaps = stats.gap_extremes(group, control)
            q = _scientific(gaps.max_abs_q_over_l)
            e = _scientific(gaps.max_abs_e_over_l)

            terms = f"{gaps.max_d_over_l:.5f}", q, e, f"{gaps.min_gap_over_l:.5f}"
            lines.append(row(draw, label, *terms))

    return body(lines)


def _intervals(draws: dict[str, pairs.Draw]) -> str:
    """Common-length coefficients and discrepancies at the short length."""
    lines = []
    for draw, group in draws.items():
        slope, value, error = stats.interval(group)
        cells = f"{slope:.8f}", f"{value:.8f}", f"{error:.6f}"

        lines.append(row(draw, len(group), *cells))

    return body(lines)


def _ranks(draw: pairs.Draw) -> str:
    """Short-length rankings in the reference and extension configurations."""
    lines = []
    for cell in pairs.CELLS:
        network, dataset = cell.split("-")
        name = network.replace("resnet", "ResNet-")

        label = f"{name}, {'Cars' if dataset == 'cars' else 'CUB'}"
        m, q, both, n, loss, ratio = stats.ranks(draw, cell)
        lines.append(row(label, m, q, f"{both}/{n}", signed(loss), f"{ratio:.4f}"))
    return body(lines)


def _interactions(draws: dict[str, pairs.Draw]) -> str:
    """Negative component interactions in each draw and at matching checkpoints."""
    measured = {
        "A": "Measured on the construction batch",
        "B": "Measured on four other training batches",
    }

    models = {
        "m": "Damped quadratic model",
        "q": "Quadratic model without explicit penalty",
    }

    return body(
        row(f"{label}, $I_{k}$", *stats.negative_interactions(draws, k))
        for k, label in (measured | models).items()
    )


def _predictions(draws: dict[str, pairs.Draw]) -> str:
    """Control sign errors and predictions conditional on the observed order."""
    patterns = (
        "$T_{}$ opposite in sign to $T_A$", "Positive $T_{}$ given $O_A$",
        "Both inequalities predicted by ${}$ given $O_A$",
    )

    labels = [pattern.format(model) for pattern in patterns for model in ("m", "q")]
    columns = [stats.control_predictions(draws[d]) for d in "PS"]

    return body(
        row(label, *(f"{n}/{total}" for n, total in counts))
        for label, *counts in zip(labels, *columns, strict=True)
    )


def _reciprocal() -> str:
    """Exact loss changes for the two choices of axial projection."""
    values = reciprocal_example()["changes"]

    first = signed(values["full"]["q"]), signed(values["ctrl_U"]["q"])
    second = signed(values["reciprocal"]["q"]), signed(values["rest_F"]["q"])
    return body((row(r"$\mathbf f$", *first), row(r"$\mathbf b_F$", *second)))


def _extents(probes: list[steps.Probe], step: int) -> str:
    """Order defined extents numerically, marking a first-point failure separately."""
    extents = [p.prefix("m").extent for p in probes if p.step == step]
    defined = sorted(t for t in extents if t is not None)
    cells = [f"{t:g}".removeprefix("0") for t in defined]

    cells.extend(r"\text{--}" for t in extents if t is None)
    return "$" + r",\ ".join(cells) + "$"


def _curvature(probes: list[steps.Probe], step: int) -> str:
    """Format the population mean and standard deviation across K-FAC runs."""
    cells = []
    for index, (centre, spread) in enumerate(steps.seed_statistics(probes, step)):
        digits = 3 if index < 2 else 1
        cells.append(rf"${centre:.{digits}f}\pm{spread:.{digits}f}$")

    return row(step, *cells)


def _eigenvalue(value: float) -> str:
    """Use fixed precision except for very large or very small extrema."""
    if 0 < abs(value) < 0.001 or abs(value) >= 1000:
        return _scientific(value)
    digits = f"{abs(value):.3f}".removeprefix("0")
    return f"$-{digits}$" if value < 0 else digits


def _spectra(root: Path) -> str:
    """Pair initial and final spectra by operator name."""
    spectra = steps.block_spectra(root)
    operators = ["full", "stem", *(f"layer{i}" for i in range(1, 5)), "head"]
    lines = []

    for name in operators:
        label = name.capitalize().replace("Layer", "Stage ")
        values = spectra["init"][name] + spectra["final"][name]
        lines.append(row(label, *map(_eigenvalue, values)))
    return body(lines)


def tables(root: Path) -> dict[str, str]:
    """Build the quadratic-model and step-diagnostic table bodies."""
    draws = pairs.paired_comparisons(root)
    methods = steps.step_measurements(root)
    extents = []

    for step in steps.STEPS:
        cells = (_extents(group, step) for group in methods.values())
        extents.append(row(step, *cells))

    corrections = {
        "H.1": _gaps(draws), "H.2": _intervals(draws), "H.3": _ranks(draws["P"]),
        "H.4": _interactions(draws), "H.5": _predictions(draws), "H.6": _reciprocal(),
    }

    return corrections | {
        "K.1": body(extents),
        "K.2": body(_curvature(methods["kfac"], t) for t in steps.STEPS),
        "K.3": _spectra(root),
    }


def summary(root: Path) -> dict:
    """Return numerical diagnostics for the correction and base-step comparisons."""
    corrections = {"paired": stats.paired_summary(root), "example": reciprocal_example()}

    return corrections | {
        "agreement": steps.step_summary(root),
        "finite_conditions": steps.finite_conditions(root),
    }
