"""Summarise the planned comparisons and changes when the subspace is rebuilt."""

from collections import Counter
from statistics import mean, quantiles

from off_block_hessian.analysis import comparisons as cmp
from off_block_hessian.analysis import comparisons_study as study
from off_block_hessian.analysis.directions import BAND, STEPS, preference
from off_block_hessian.analysis.transfer import winner
from off_block_hessian.records.article import Record, State

TOLERANCES = (0.0, BAND, 1e-3, 1e-2)


def _run_count(keys: cmp.Keys) -> int:
    """Count the training runs represented by the selected checkpoint keys."""
    return len({key[:2] for key in keys})


def _extension(series: cmp.Series, keys: cmp.Keys) -> Record:
    """Describe the ranking at the shorter length over all three steps."""
    opposed = {k for k in keys if series[k].opposed}
    losses = [series[k].short_loss for k in keys]
    result = dict(states=len(keys), runs=_run_count(keys), opposed=len(opposed))

    result["opposed_runs"] = _run_count(opposed)
    result["model_full"] = sum(series[k].construction.model_gap() < 0 for k in keys)
    result["early"] = sum(k[2] in STEPS[:-1] for k in opposed)
    result["late"] = sum(k[2] == STEPS[-1] for k in opposed)

    result["remainder_at_F"] = sum(series[k].a.at_f > BAND for k in keys)
    result["full_vs_control"] = sum(series[k].a.transverse < -BAND for k in keys)
    result["order_and_opposed"] = sum(series[k].a.order() for k in opposed)
    return dict(result, quartiles=quantiles(losses, n=4, method="inclusive"))


def order_summary(draws: cmp.Draws) -> Record:
    """Cross-tabulate native preferences on the same ordered checkpoints in P and S."""
    p, s = draws
    original, rebuilt = cmp.select(draws, lambda x: x.a.order())
    common = original & rebuilt
    labels = ("full", "unresolved", "remainder")

    counts = Counter((winner(p[k].a.original), winner(s[k].a.original)) for k in common)
    native = {a: {b: counts[a, b] for b in labels} for a in labels}
    result: Record = dict(states=len(p), P=len(original), S=len(rebuilt), both=len(common))
    result.update(native=native, remainder_both=counts["remainder", "remainder"])

    result["by_draw"] = {}
    for name, series, keys in (("P", p, original), ("S", s, rebuilt)):
        marginal = Counter(winner(series[k].a.original) for k in keys)
        stats = {label: marginal[label] for label in labels}
        stats["remainder_at_h"] = sum(series[k].a.at_h > BAND for k in keys)

        result["by_draw"][name] = stats
    return result


def planned(data: study.Study) -> dict[str, Record]:
    """Keep the reference mean, extension event and two recurrence tests separate."""
    p, _ = data.draws
    ref = cmp.runs(p, study.REFERENCE)
    reference = dict(runs=len(ref), mean=mean(x.b for x in ref.values()))
    reference["control_runs"] = sum(x.b > BAND for x in ref.values())

    extension = {k for k in p if k[0] != study.REFERENCE}
    opposed = {k for k in extension if p[k].opposed}
    mass = dict(states=len(extension), both=len(opposed & data.mass))
    mass.update(P_only=len(opposed - data.mass), M_only=len(data.mass - opposed))
    mass["neither"] = len(extension - opposed - data.mass)

    order = order_summary(data.draws)
    return dict(
        reference=reference, extension=_extension(p, extension), order=order, mass=mass
    )


def _pairs(series: cmp.Series) -> dict[State, set[tuple[str, str]]]:
    """Compare selected pairs as sets, independently of their ranking."""
    pairs = {}
    for k, point in series.items():
        selected = point.construction.record["geometry"]["selected_pairs"]
        pairs[k] = {(a, b) for a, b in selected}

    return pairs


def _persistent(series: cmp.Series, runs: list[tuple[str, int]]) -> Record:
    """Compare first and last steps of runs retaining the order in both draws."""
    first = [series[c, i, STEPS[0]].construction.loss for c, i in runs]
    last = [series[c, i, STEPS[-1]].construction for c, i in runs]
    arms = ("full", "ctrl_U", "rest_F")

    gains = sum(max(x[k] for k in arms) < x["base"] - BAND for x in first)
    increases = sum(
        min(x.loss["full"], x.loss["ctrl_U"]) > x.loss["base"] + BAND for x in last
    )

    rejected = sum("full" not in x.accepted for x in last)
    return dict(
        first_all_lower=gains, last_both_higher=increases, last_rejected=rejected
    )


def _reconstruction(data: study.Study) -> Record:
    """Separate changes of selected pairs, basis dimension and order membership."""
    p, s = data.draws
    left, right = _pairs(p), _pairs(s)
    different = {k for k in p if left[k] != right[k]}

    a, b = cmp.select(data.draws, lambda x: x.a.order())
    changed = a ^ b
    runs = Counter(k[:2] for k in a & b)

    result: Record = dict(
        P_runs=_run_count(a), S_runs=_run_count(b), shared_runs=len(runs)
    )

    persistent = [k for k, n in runs.items() if n == len(STEPS)]
    result["every_step"] = len(persistent)
    result["P"] = _persistent(p, persistent)
    result["S"] = _persistent(s, persistent)

    result["different_pairs"] = len(different)
    result["order_changed_same_pairs"] = len(changed - different)
    result["order_changed_different_pairs"] = len(changed & different)

    ranks = [
        {k: x.construction.record["control"]["rank"] for k, x in d.items()}
        for d in data.draws
    ]
    result["different_rank"] = sum(ranks[0][k] != ranks[1][k] for k in p)

    for draw, pairs in (("P", left), ("S", right)):
        heads: Counter[str] = Counter()
        for (cell, _, step), selected in pairs.items():
            if step in STEPS[:-1]:
                heads[cell] += sum("head" in pair for pair in selected)

        result[draw]["early_classifier_pairs"] = dict(heads)

    for name in ("at_f", "transverse", "controls"):
        result[name + "_changes"] = sum(
            preference(getattr(p[k].a, name)) != preference(getattr(s[k].a, name))
            for k in changed
        )

    p_event, s_event = cmp.select(data.draws, lambda x: x.opposed)
    shared = Counter(k[:2] for k in sorted(p_event & s_event) if k[0] != study.REFERENCE)
    result["shared_extension_steps"] = sum(shared.values())

    result["runs_with_two_or_more"] = dict(
        Counter(c for (c, _), n in shared.items() if n >= 2)
    )
    return result


def _ablation(series: cmp.Series) -> Record:
    """Relate the original gain, the isolated effect and the decisions on A."""
    gains = [x for x in series.values() if x.a.original < -BAND]
    isolated = [x for x in gains if x.a.isolated > BAND]
    kept = [x for x in isolated if x.a.applied < -BAND]
    result = dict(original=len(gains), sign_change=len(isolated), surviving=len(kept))

    result["joint_isolated_increase"] = sum(x.a.joint() for x in isolated)
    result["accepted_joint_isolated_increase"] = sum(
        x.a.joint() and x.accepted for x in isolated
    )

    result["surviving_accepted"] = sum(x.accepted for x in kept)
    result["surviving_remainder_both"] = sum(x.a.both() == 1 for x in kept)
    result["surviving_full_both_higher_B"] = sum(
        x.a.both() == -1 and x.b.full > BAND for x in kept
    )

    result["remainder_both"] = sum(x.a.both() == 1 for x in series.values())
    result["accepted_remainder_both"] = sum(
        x.accepted and x.a.both() == 1 for x in series.values()
    )

    result["matched_reversals"] = sum(
        preference(x.a.at_f) * preference(x.a.at_h) == -1 for x in series.values()
    )
    return result


def _example(series: cmp.Series) -> Record:
    """Split the example's original contrast into rescaling and control comparisons."""
    x = series[study.EXAMPLE].a
    proposal = series[study.EXAMPLE].construction
    geometry = proposal.record["geometry"]
    result = dict(losses=proposal.loss, original=x.original)

    result["off_norm"] = geometry["residual_norms"]["off"]
    result["hessian_action_norm"] = geometry["hd_norm"]
    result.update(
        rescaling=x.original - x.at_f, controls=x.controls, transverse=x.transverse
    )

    other = series["resnet18-cub", 102, 20].a
    result["comparison"] = dict(original=other.original, at_f=other.at_f)
    return result


def _retained(p: cmp.Keys, s: cmp.Keys) -> Record:
    """Report marginal counts and the trajectories represented by the intersection."""
    shared = p & s
    result: Record = dict(shared=sorted(shared), runs=_run_count(shared))
    return dict(result, P=len(p), S=len(s), both=len(shared))


def describe(data: study.Study) -> Record:
    """Report unrounded estimates and the checkpoints retained at each tolerance."""
    results: Record = dict(
        planned(data), geometry=data.geometry, reconstruction=_reconstruction(data)
    )

    thresholds = {}
    for band in TOLERANCES:
        groups = cmp.sensitivity(data.draws, band)

        thresholds[str(band)] = {
            name: _retained(p, s) for name, (p, s) in groups.items()
        }

    results["sensitivity"] = thresholds

    first, second = cmp.select(
        data.draws, lambda x: x.a.isolated > BAND and x.a.joint()
    )
    shared = first & second
    results["joint_isolated_both"] = len(shared)

    p, s = data.draws
    results["accepted_joint_isolated_both"] = sum(
        p[k].accepted and s[k].accepted for k in shared
    )

    extension = {k for k in data.draws[0] if k[0] != study.REFERENCE}
    for draw, series in zip("PS", data.draws, strict=True):
        section = _ablation(series)
        section["example"] = _example(series)

        section["extension"] = (
            results["extension"] if draw == "P" else _extension(series, extension)
        )
        results[draw] = section

    return results
