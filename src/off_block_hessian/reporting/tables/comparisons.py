"""Table rows for matched correction lengths and paired subspace comparisons."""

from collections.abc import Iterator
from math import log10
from pathlib import Path
from statistics import mean, median

from off_block_hessian.analysis import comparisons as cmp
from off_block_hessian.analysis import comparisons_study as study
from off_block_hessian.analysis import comparisons_summary as estimates
from off_block_hessian.analysis.directions import BAND, preference
from off_block_hessian.reporting.rows import body, row, signed

NAMES = dict(
    zip(study.CONFIGURATIONS, ("50/Cars", "50/CUB", "18/Cars", "18/CUB"), strict=True)
)


def _reference(result: dict) -> str:
    """Report the reference mean and the number of positive run means."""
    n, lower = result["runs"], result["control_runs"]
    count = f"{lower} of {n}"
    if n == lower:
        count = "All " + ("five" if n == 5 else str(n))

    return f"{signed(result['mean'])} in cross-entropy units. {count} run means favoured $c_U$."


def _planned(data: study.Study) -> Iterator[str]:
    """Present the four comparisons in the order in which they were specified."""
    results = estimates.planned(data)
    early, extension = results["reference"], results["extension"]
    order, mass = results["order"], results["mass"]

    count, model = extension["states"], extension["model_full"]
    favoured = f"all {count}" if model == count else f"{model} of {count}"
    yield f"Reference (P) & Mean $D_B$ over steps 20 and 60, then over runs & {_reference(early)}"

    yield (
        r"Extension (P) & At $r$, lower $m$ for $f_r$ and lower measured loss on $A$ for $b_r$ & "
        f"{extension['opposed']} of {count} states, represented in {extension['opposed_runs']} "
        f"of {extension['runs']} runs. The model favoured $f_r$ in {favoured}."
    )

    ordering = r"$\ell_A(b_F)<\ell_A(f)<\ell_A(c_U)$"
    outcome = f"{order['both']} of {order['P']} repeated ({order['S']} of {order['states']} in S)."

    yield (
        f"Rebuilt map (S) & Recurrence of {ordering} among the {order['P']} P states displaying this order & "
        f"{outcome} In {order['remainder_both']} of the {order['both']} "
        "shared cases the remainder already won at the original lengths in both constructions."
    )

    yield (
        f"Mass rule (M), same {mass['states']} extension states & Lower $m$ for $f_r$ and lower loss on $A$ "
        f"for $b_r$, with $r$ set within each construction & {mass['both']} in both, "
        f"{mass['P_only']} in P only, {mass['M_only']} in M only, {mass['neither']} in neither."
    )


def _scientific(value: float) -> str:
    """Format the error with four significant figures."""
    mantissa, exponent = f"{value:.3e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def _geometry(data: study.Study) -> str:
    """List the largest control errors separately for each reconstruction."""

    labels = {
        "gram_before": r"Native Gram matrix, $\max_{ij}|(G-I)_{ij}|$",
        "gram_after": r"Transformed Gram matrix, $\max_{ij}|(G_Q-I)_{ij}|$",
        "norm_control_relerr": r"Correction length, $|\|\mathbf c_U\|/F-1|$",
    }

    lengths = {
        "norm_displacement_relerr": r"Update length, $|\|\mathbf d_0+\mathbf c_U\|/\|\mathbf d_0+\mathbf f\|-1|$",
        "outside_U_relerr": r"Component outside the span, $\|(\mathbf I-\mathbf P_U)\mathbf c_U\|/\|\mathbf c_U\|$",
        "realised_relerr": "Relative error of the recovered correction length",
    }

    return body(
        row(label, *(_scientific(data.geometry[d][field]) for d in "PS"))
        for field, label in (labels | lengths).items()
    )


def _matching(group: list[cmp.Contrasts]) -> tuple[int, int, int]:
    """Separate consistent preferences from mixed and unresolved comparisons."""
    winners = [x.both() for x in group]
    return winners.count(-1), winners.count(1), winners.count(0)


def _architecture(group: list[cmp.Checkpoint]) -> tuple[int, ...]:
    """Condition matched preferences on the original gain."""
    gains = [x.a for x in group if x.a.original < -BAND]
    full, rest, _ = _matching(gains)
    return len(group), len(gains), full, rest, sum(x.joint() for x in gains)


def _depths(draws: cmp.Draws) -> Iterator[str]:
    """Compare all checkpoints and those passing all four tests within each depth."""
    for draw, series in zip("PS", draws, strict=True):
        if draw == "S":
            yield r"\midrule"

        for depth in ("18", "50", "All"):
            prefix = "" if depth == "All" else f"resnet{depth}-"
            group = [v for k, v in series.items() if k[0].startswith(prefix)]
            accepted = [x for x in group if x.accepted]
            yield row(draw, depth, *_architecture(group), *_architecture(accepted))


def _outcome(group: list[cmp.Contrasts]) -> tuple[int | str, ...]:
    """Use the entire selected group for both medians."""
    control = sum(x.transverse < -BAND for x in group)
    ordered = sum(x.order() for x in group)

    at_f = signed(median(x.at_f for x in group))
    transverse = signed(median(x.transverse for x in group))
    return len(group), *_matching(group), control, ordered, at_f, transverse


def _outcomes(draws: cmp.Draws) -> Iterator[str]:
    """Group by the original preference on A, including unresolved cases."""
    labels = {-1: r"$\mathbf f$", 1: r"$\mathbf b$", 0: "Unresolved"}

    for draw, series in zip("PS", draws, strict=True):
        if draw == "S":
            yield r"\midrule"

        for winner, label in labels.items():
            group = [x for x in series.values() if preference(x.a.original) == winner]

            for scope in ("All", "$C$"):
                sample = [x.a for x in group if scope == "All" or x.accepted]
                if sample:
                    yield row(draw, label, scope, *_outcome(sample))


def _joint(draws: cmp.Draws) -> Iterator[str]:
    """Keep every joint outcome on A, including rejected proposals."""

    for cell, seed, step in sorted(draws[0]):
        for draw, series in zip("PS", draws, strict=True):
            x = series[cell, seed, step]
            if not x.a.joint():
                continue

            decisions = "".join(
                "A" if arm in x.construction.accepted else "R" for arm in study.ARMS
            )

            a = (x.a.original, x.a.at_f, x.a.at_h, x.a.transverse)
            values = (*a, x.b.original, x.b.applied)
            yield row(NAMES[cell], seed, step, draw, decisions, *map(signed, values))


def _example(draws: cmp.Draws) -> Iterator[str]:
    """Compare the same worked example across draws and evaluation batches."""
    p, s = (series[study.EXAMPLE] for series in draws)
    labels = dict(isolated=r"$\ell_X(\mathbf o)$", original="$V_X$")
    labels.update(at_f=r"$\Delta_X(F)$", at_h=r"$\Delta_X(h)$")
    labels.update(transverse="$D_X$", full=r"$\ell_X(\mathbf f)$")

    for name, label in labels.items():
        yield row(label, *(signed(getattr(x, name)) for x in (p.a, s.a, p.b, s.b)))


def _thresholds(draws: cmp.Draws) -> Iterator[str]:
    """Show marginal and paired counts as the strict loss band increases."""

    for band in estimates.TOLERANCES:
        events = cmp.sensitivity(draws, band)
        label = "0" if not band else rf"$10^{{{int(log10(band))}}}$"
        groups = (events["joint"], events["accepted_joint"], events["order"])
        yield row(label, *(n for pair in groups for n in cmp.overlap(*pair)))


def _overlap(draws: cmp.Draws) -> Iterator[str]:
    """Apply each acceptance restriction in its own draw before taking overlaps."""
    extension = {k for k in draws[0] if k[0] != study.REFERENCE}
    p, s = cmp.select(draws, lambda x: x.a.order())

    yield _counts(f"$O_A$ (all {len(draws[0])})", p, s)
    yield _counts(
        f"$O_A$ in the extension ({len(extension)})", p & extension, s & extension
    )

    def count(label: str, event: cmp.Event) -> str:
        """Count one event by draw and by common checkpoint."""
        return _counts(label, *cmp.select(draws, event))

    yield count(
        r"$O_A$ with $\fv$ and $\bv_F$ accepted",
        lambda x: x.a.order() and {"full", "rest_F"} <= x.construction.accepted,
    )

    yield count("$O_A$ within $C$", lambda x: x.a.order() and x.accepted)
    yield count("All four accepted ($C$)", lambda x: x.accepted)

    yield count(
        r"$V_A<-\eps$ within $C$", lambda x: x.a.original < -BAND and x.accepted
    )
    yield count(r"$\mathcal J_A$ within $C$", lambda x: x.a.joint() and x.accepted)

    yield count(
        "Opposite resolved signs of $T_A$ and $T_B$",
        lambda x: preference(x.a.controls) * preference(x.b.controls) < 0,
    )

    yield count("Reverse of $O_B$", lambda x: x.b.reverse())
    yield count("$O_A$ and reverse of $O_B$", lambda x: x.a.order() and x.b.reverse())


def _counts(label: str, p: cmp.Keys, s: cmp.Keys) -> str:
    """Report marginal, shared and draw-specific counts."""
    return row(label, *cmp.overlap(p, s), len(p - s), len(s - p))


def _runs(draws: cmp.Draws) -> tuple[str, str]:
    """Report the run-level and configuration means with step 200 kept separate."""
    runs: list[str] = []
    means: list[str] = []
    opposed = cmp.select(draws, lambda x: x.opposed)
    order = cmp.select(draws, lambda x: x.a.order())

    for cell, name in NAMES.items():
        if runs:
            runs.append(r"\addlinespace[3pt]")

        groups = [cmp.runs(d, cell) for d in draws]
        averages = [
            mean(values) for g in groups for values in zip(*g.values(), strict=True)
        ]
        means.append(row(name, *map(signed, averages)))

        for seed in sorted(groups[0]):
            values = [
                v for g in groups for v in (g[seed].a, g[seed].b, cmp.omit(g, seed))
            ]

            keys = {k for k in draws[0] if k[:2] == (cell, seed)}
            counts = [f"{len(p & keys)}/{len(s & keys)}" for p, s in (opposed, order)]
            runs.append(row(name, seed, *map(signed, values), *counts))

    return body(runs), body(means)


def _configurations(draws: cmp.Draws) -> Iterator[str]:
    """Distinguish the reference configuration from the three extension groups."""
    for cell, name in NAMES.items():
        keys = {k for k in draws[0] if k[0] == cell}
        label = "ResNet-" + name.replace("/", ", ")

        if cell == study.REFERENCE:
            label += " (reference)"

        yield row(label, *cmp.recurrence(draws, keys))
        if cell == study.REFERENCE:
            yield r"\midrule"

    yield r"\midrule"
    extension = {k for k in draws[0] if k[0] != study.REFERENCE}
    yield row("Extension", *cmp.recurrence(draws, extension))
    yield row("All configurations", *cmp.recurrence(draws, set(draws[0])))


def tables(root: Path) -> dict[str, str]:
    """Build the planned, geometric, ablation and sensitivity table bodies."""
    data = study.load(root)
    draws = data.draws
    runs, means = _runs(draws)

    results = {"main.4": body(line + r"\\" for line in _planned(data))}
    results["C.1"] = _geometry(data)

    results["E.1"] = body(_depths(draws))
    results["E.2"] = body(_outcomes(draws))
    results["E.3"] = body(_joint(draws))
    results["E.4"] = body(_example(draws))

    results["F.1"] = body(_thresholds(draws))
    results["F.2"] = body(_overlap(draws))
    results["F.3"], results["F.4"] = runs, means
    results["F.5"] = body(_configurations(draws))
    return results


def summary(root: Path) -> dict:
    """Return unrounded estimates for the comparisons discussed in the text."""
    return estimates.describe(study.load(root))
