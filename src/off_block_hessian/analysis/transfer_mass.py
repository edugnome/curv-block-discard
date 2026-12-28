"""Compare mass-ranked and coupling-ranked subspaces at the same checkpoints."""

from collections import Counter
from math import isfinite, sqrt
from statistics import median

from off_block_hessian.analysis import transfer as tr
from off_block_hessian.analysis.comparisons import projection_fraction
from off_block_hessian.analysis.direction_pairs import check_shared_losses
from off_block_hessian.records.article import Record, State, States


def capture_bounds(rho: float, smallest: float, largest: float) -> tuple[float, float]:
    """Bound the projected fraction using the extreme eigenvalues of UᵀU."""
    if not (0 < smallest <= largest and isfinite(largest)):
        raise ValueError("Invalid Gram eigenvalue bounds")
    if not (isfinite(rho) and rho >= 0):
        raise ValueError("Expected a finite, non-negative squared norm ratio")

    return rho / largest, rho / smallest


def _coverage(record: Record) -> Record:
    """Exclude actions indistinguishable from the measurement error."""
    coverage = record["geometry"]["coverage"]
    norm_sq, resolution = coverage["denominator"], coverage["resolution_norm"]

    if not (isfinite(norm_sq) and norm_sq > 0 and 0 <= resolution < sqrt(norm_sq)):
        raise ValueError("Unresolved off-block action")
    return coverage


def _capture(primary: Record, mass: Record, reduced: Record) -> Record:
    """Use the complete reduced system for P and the available spectral bounds for M."""
    norm_sq = _coverage(primary)["denominator"]
    eta = projection_fraction(reduced["G"], reduced["projections"]["off"], norm_sq)
    coverage = _coverage(mass)
    rho = coverage["numerator"] / coverage["denominator"]

    control = mass["control"]
    low, high = capture_bounds(rho, control["min_eig"], control["max_eig"])
    change = "increased" if low > eta else "decreased" if high < eta else "overlap"
    return dict(P=eta, lower=low, upper=high, change=change)


def _blocks(primary: Record, mass: Record) -> Record:
    """Measure selected mass and the separation margin from the block estimates."""
    geometry = mass["geometry"]
    diagonal = geometry["diag_frob"].values()
    weights = {tuple(x["pair"]): 2 * x["value"] for x in geometry["offdiag_sq"]}
    total = sum(weights.values())

    p = {tuple(pair) for pair in primary["geometry"]["selected_pairs"]}
    m = {tuple(pair) for pair in geometry["selected_pairs"]}
    couplings = {tuple(x["pair"]): x["value"] for x in geometry["coupling"]}
    sq = sum(x**2 for x in diagonal)
    margin = sq / (sq + total) - sq / sum(diagonal) ** 2

    result = dict(margin=margin, overlap=len(p & m), changed=p != m)
    result["minimum_coupling"] = min(couplings[k] for k in m)
    result["P_share"] = sum(weights[k] for k in weights if k in p) / total
    result["M_share"] = sum(weights[k] for k in weights if k in m) / total
    return result


def _endpoints(a: tr.Construction) -> Record:
    """Measure the two rankings and the isolated off-block effect on A."""
    loss = a.loss
    proposed = tr.difference(loss)
    off = loss["off"] - loss["base"]
    matched = tr.difference(loss, a.pair)

    geometry = a.record["geometry"]
    pairs = geometry["selected_pairs"]
    spectrum = a.record["spectrum"]
    result = dict(proposed=proposed, matched=matched, off=off)
    result["interaction"] = proposed - off

    result.update(model=a.model_gap(), undamped=a.model_gap("undamped"))
    result["disagrees"] = a.disagreement()
    result["original_order"] = tr.order(loss) == "original"
    result.update(eligible=a.eligible, accepted=a.accepted == tr.PROPOSALS)
    result.update(pairs=len(pairs), head_pairs=sum("head" in pair for pair in pairs))

    result["length"] = min(geometry["correction_norms"][k] for k in tr.PROPOSED)
    result["rank"] = len(spectrum)
    result["indefinite"] = min(spectrum) < 0 < max(spectrum)
    return result


def _check_pair(primary: Record, mass: Record, reference: Record) -> None:
    """Require the same snapshot, construction minibatch and base step."""
    if primary != reference["A"] or reference["A_sha256"] != mass["P_sha256"]:
        raise ValueError("The mass comparison refers to another construction")

    capture = reference["capture_sha256"]
    if not primary["capture_sha256"] == mass["capture_sha256"] == capture:
        raise ValueError("Unmatched construction snapshots")
    if mass["qc"] != "PASS" or mass["phase"] != "A":
        raise ValueError("Expected a verified construction-batch measurement")

    if primary["geometry"]["seeds"] != mass["geometry"]["seeds"]:
        raise ValueError("Different random streams for the two selection rules")
    check_shared_losses(primary, mass)


Draw = dict[State, tr.Checkpoint]


def observations(
    draws: tuple[Draw, Draw], mass: States, reduced: States, references: Record
) -> list[Record]:
    """Join rules by checkpoint, retaining B measurements for P alone."""
    primary, secondary = draws
    names = {key: "_".join(map(str, key)) for key in mass}

    if set(names.values()) != references.keys() or not mass.keys() <= reduced.keys():
        raise ValueError("Incomplete mass comparison or reduced systems")

    results = []
    for key in sorted(mass):
        p = primary[key]
        m = tr.Construction(mass[key])
        _check_pair(p.a.record, m.record, references[names[key]])

        endpoints = ("full", "rest", "off")
        record: Record = dict(key=key, P=_endpoints(p.a), M=_endpoints(m))
        record["changes"] = {n: m.loss[n] - p.a.loss[n] for n in endpoints}
        record["S_proposed"] = tr.difference(secondary[key].a.loss)
        record["P_on_B"] = p.short_gap

        record["blocks"] = _blocks(p.a.record, m.record)
        record["capture"] = _capture(p.a.record, m.record, reduced[key])
        results.append(record)
    return results


def _overlap(p: set, m: set, n: int) -> Record:
    """Count the joint outcomes and the least possible overlap at fixed marginals."""
    both = len(p & m)
    counts = dict(n=n, P=len(p), M=len(m), both=both)
    counts["minimum"] = max(0, len(p) + len(m) - n)
    counts.update(P_only=len(p - m), M_only=len(m - p), neither=n - len(p | m))

    return counts


def disagreements(
    group: list[Record], tolerance: float = tr.EPS, score: str = "model"
) -> Record:
    """Compare events at each rule's own shorter length."""

    def events(rule: str) -> set[State]:
        """The model strictly prefers full; measured loss favours the remainder."""
        candidates = [x for x in group if x[rule][score] < 0]
        return {x["key"] for x in candidates if x[rule]["matched"] > tolerance}

    p, m = events("P"), events("M")
    return _overlap(p, m, len(group))


def paired_counts(rows: list[Record]) -> Record:
    """Partition matched disagreements by configuration, step and eligibility."""
    cells = sorted({x["key"][0] for x in rows})
    steps = sorted({x["key"][2] for x in rows})
    changed = [x for x in rows if x["blocks"]["changed"]]
    accepted = [x for x in rows if x["P"]["eligible"] and x["M"]["eligible"]]

    counts = {"all": disagreements(rows)}
    for name in cells:
        counts[name] = disagreements([r for r in rows if r["key"][0] == name])
    for step in steps:
        counts[str(step)] = disagreements([r for r in rows if r["key"][2] == step])

    counts["changed"] = disagreements(changed)
    counts["accepted"] = disagreements(accepted)
    return counts


def _reversal(first: float, second: float, tolerance: float) -> bool:
    """Require two resolved loss differences with opposite signs."""
    return min(abs(first), abs(second)) > tolerance and first * second < 0


def reversals(rows: list[Record]) -> list[Record]:
    """Select reversals between P and M at the original proposal lengths."""
    return [
        r for r in rows if _reversal(r["P"]["proposed"], r["M"]["proposed"], tr.EPS)
    ]


def persistence(rows: list[Record]) -> Record:
    """Use the observed P contrasts to bound joint persistence on B, where M is unmeasured."""
    joint = [r for r in rows if r["P"]["disagrees"] and r["M"]["disagrees"]]
    possible = [r["key"] for r in joint if r["P_on_B"] > tr.EPS]
    full = sum(r["P_on_B"] < -tr.EPS for r in joint)

    counts = dict(joint_on_A=len(joint), P_full_on_B=full, possible=possible)
    return dict(counts, lower_bound=0, upper_bound=len(possible))


def _structure(rows: list[Record]) -> Record:
    """Summarise subspace rank, classifier incidence and discarded mass."""
    margins = [x["blocks"]["margin"] for x in rows]
    result: Record = dict(margin=[min(margins), median(margins), max(margins)])
    result["minimum_coupling"] = min(x["blocks"]["minimum_coupling"] for x in rows)

    result["overlap"] = Counter(x["blocks"]["overlap"] for x in rows)
    result["rank_changes"] = sum(x["P"]["rank"] != x["M"]["rank"] for x in rows)

    for rule in ("P", "M"):
        ranks = [x[rule]["rank"] for x in rows]
        stats: Record = dict(rank=[min(ranks), max(ranks)])
        stats["indefinite"] = sum(x[rule]["indefinite"] for x in rows)
        stats["median_mass_share"] = median(x["blocks"][rule + "_share"] for x in rows)

        for cell in sorted({x["key"][0] for x in rows}):
            group = [x for x in rows if x["key"][0] == cell]
            fields = ("head_pairs", "pairs")
            stats[cell] = {k: sum(x[rule][k] for x in group) for k in fields}

            shares = [x["blocks"][rule + "_share"] for x in group]
            stats[cell]["median_mass_share"] = median(shares)
            stats[cell]["full_wins"] = sum(x[rule]["proposed"] < -tr.EPS for x in group)
        result[rule] = stats
    return result


def _capture_summary(rows: list[Record]) -> Record:
    """Group proposed loss changes by the direction of change in capture."""
    fields = ("P", "lower", "upper")
    medians = {k: median(x["capture"][k] for x in rows) for k in fields}
    stats: Record = dict(medians=medians)

    for label in ("increased", "decreased", "overlap"):
        group = [x for x in rows if x["capture"]["change"] == label]
        if not group:
            continue
        changes = [r["M"]["proposed"] - r["P"]["proposed"] for r in group]

        counts = dict(n=len(group), median=median(changes))
        counts["towards_full"] = sum(delta < -tr.EPS for delta in changes)
        counts["unresolved"] = sum(abs(delta) <= tr.EPS for delta in changes)
        counts["same_pairs"] = sum(not r["blocks"]["changed"] for r in group)
        stats[label] = counts

    return stats


def _reversal_summary(rows: list[Record]) -> Record:
    """Separate per-endpoint changes, interaction signs and changes in capture."""
    flips = reversals(rows)
    movements: Counter[str] = Counter()
    signs = {"full": "lower", "remainder": "higher", "unresolved": "unresolved"}

    for x in flips:
        full, rest = (signs[tr.winner(x["changes"][k])] for k in ("full", "rest"))
        movements[f"full {full}, remainder {rest}"] += 1

    lower = [x for x in flips if x["changes"]["off"] < -tr.EPS]
    stats: Record = dict(n=len(flips), changes=movements, lower_isolated=len(lower))
    stats["capture"] = Counter(x["capture"]["change"] for x in flips)

    stats["increased_and_lower"] = sum(
        r["capture"]["change"] == "increased" for r in lower
    )
    stats["isolated_above_base"] = sum(x["M"]["off"] > tr.EPS for x in flips)

    accepted = [x for x in flips if x["P"]["accepted"] and x["M"]["accepted"]]
    stats["accepted"] = [x["key"] for x in accepted]

    stats["negative_P"] = sum(x["P"]["interaction"] < -tr.EPS for x in flips)
    stats["negative_M"] = sum(x["M"]["interaction"] < -tr.EPS for x in flips)
    stats["positive_M"] = sum(x["M"]["interaction"] > tr.EPS for x in flips)
    return stats


def _sensitivity(rows: list[Record]) -> Record:
    """Vary the loss tolerance while keeping the observed endpoints fixed."""
    result: Record = dict(undamped=disagreements(rows, score="undamped"))
    p = [x["P"]["proposed"] for x in rows]
    m = [x["M"]["proposed"] for x in rows]
    s = [x["S_proposed"] for x in rows]

    for tol in (tr.EPS, 1e-3, 1e-2):
        counts = disagreements(rows, tol)
        for name, other in (("M", m), ("S", s)):
            pairs = zip(p, other, strict=True)
            counts["reversals_" + name] = sum(_reversal(a, b, tol) for a, b in pairs)

        result[str(tol)] = counts
    return result


def mass_summary(rows: list[Record]) -> Record:
    """Summarise model decisions, reversals and structural measurements."""
    lengths = [x["M"]["length"] / x["P"]["length"] for x in rows]
    stats: Record = dict(length_ratio=[min(lengths), max(lengths)])
    stats["paired"] = paired_counts(rows)
    stats["persistence"] = persistence(rows)

    runs = {x["key"][:2] for x in rows}
    p, m = ({x["key"] for x in rows if x[k]["disagrees"]} for k in ("P", "M"))
    stats["runs"] = _overlap({k[:2] for k in p}, {k[:2] for k in m}, len(runs))
    stats["runs"]["same_step"] = len({k[:2] for k in p & m})

    for name in ("P", "M"):
        eligible = [r[name] for r in rows if r[name]["eligible"]]
        events = sum(x["disagrees"] for x in eligible)
        stats[name] = dict(eligible=len(eligible), disagreements=events)
        stats[name]["model_prefers_full"] = sum(r[name]["model"] < 0 for r in rows)

    ordered = [{x["key"] for x in rows if x[k]["original_order"]} for k in ("P", "M")]
    negative = [
        {x["key"] for x in rows if x[k]["interaction"] < -tr.EPS} for k in ("P", "M")
    ]

    stats["original_order"] = _overlap(ordered[0], ordered[1], len(rows))
    stats["negative_interaction"] = _overlap(negative[0], negative[1], len(rows))

    transitions: Counter[str] = Counter()
    for x in rows:
        first, second = (tr.winner(x[k]["proposed"]) for k in ("P", "M"))
        transitions[f"{first} to {second}"] += 1

    stats["proposed_transitions"] = transitions
    stats["reversals"] = _reversal_summary(rows)
    stats["sensitivity"] = _sensitivity(rows)

    stats["structure"] = _structure(rows)
    stats["capture"] = _capture_summary(rows)
    return stats
