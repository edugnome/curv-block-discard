"""Measure how much squared Hessian mass a single merge brings onto the diagonal."""

import csv
from collections.abc import Iterator, Mapping
from itertools import combinations
from math import fsum, isfinite, sqrt
from pathlib import Path

# isort: split

from statistics import mean
from typing import NamedTuple

from off_block_hessian.hessian import phi_null, phi_sep
from off_block_hessian.records.article import Record

from . import merge_inputs, merge_selection
from .merge_selection import ADJACENT, GROUPS, PAIRS, Comparison, Pair

TOLERANCE = 1e-12


class _Estimate(NamedTuple):
    """One-sided squared norms, full squared norm and two-sided reductions."""

    coupling: Mapping[Pair, float]
    mass: dict[Pair, float]
    total: float
    gains: dict[Pair, float]


def _estimate(
    diagonal: Mapping[str, float], coupling: Mapping[Pair, float]
) -> _Estimate:
    """Reconstruct cross-block norms from a complete unordered coupling map."""
    if len(diagonal) < 2 or any(x <= 0 or not isfinite(x) for x in diagonal.values()):
        raise ValueError("Each group needs a finite positive diagonal norm")

    expected = set(map(frozenset, combinations(diagonal, 2)))
    present = {frozenset(key) for key in coupling}
    if present != expected or len(coupling) != len(expected):
        raise ValueError("Expected one coupling per unordered pair")

    mass = {}
    for (left, right), value in coupling.items():
        if not isfinite(value) or value < 0:
            raise ValueError(f"Invalid coupling: {left}, {right}")

        scale = diagonal[left] * diagonal[right]
        mass[left, right] = value * value * scale

    try:
        total = fsum(x * x for x in diagonal.values()) + 2 * fsum(mass.values())
    except OverflowError as exc:
        raise ValueError("Squared norm overflow") from exc

    if total <= 0 or not isfinite(total):
        raise ValueError("Undefined total squared norm")
    gains = {key: 2 * x / total for key, x in mass.items()}
    return _Estimate(coupling, mass, total, gains)


def reductions(
    diagonal: Mapping[str, float], coupling: Mapping[Pair, float]
) -> dict[Pair, float]:
    """Return the drop in off-block fraction for each pair of groups.

    Supply unsquared diagonal Frobenius norms and one normalised coupling
    per unordered pair. The two orientations of a block have equal mass.
    """
    return _estimate(diagonal, coupling).gains


def _panel(root: Path) -> Iterator[tuple[merge_inputs.Key, Record]]:
    """Select training endpoints and initialisations of a fresh head."""
    for name in merge_inputs.PANELS:
        if name != merge_inputs.SENSITIVITY:
            yield from merge_inputs.read_panel(root, name).items()


def _components(values: Record, field: str, expected: set[str]) -> Record:
    """Require every named component exactly once in the recorded orientation."""
    data = values.get(field)
    if not isinstance(data, dict) or data.keys() != expected:
        raise ValueError(f"Incomplete or unexpected {field} components")

    if any(type(x) not in (int, float) for x in data.values()):
        raise ValueError(f"Expected numeric {field} components")
    return data


def _scores(values: Record) -> _Estimate:
    """Check the producer's denominator limits and the recorded mass fraction."""
    diagonal = _components(values, "diag_frob", set(GROUPS))
    coupling = _components(values, "coupling", {f"{a}->{b}" for a, b in PAIRS})
    scores = {(a, b): coupling[f"{a}->{b}"] for a, b in PAIRS}

    estimate = _estimate(diagonal, scores)
    if estimate.total < 1e-12 or any(
        sqrt(diagonal[a] * diagonal[b]) < 1e-12 for a, b in PAIRS
    ):
        raise ValueError("Undefined denominator for the measured blocks")

    phi = values.get("phi")
    if phi is None or type(phi) not in (int, float) or not 0 <= phi <= 1:
        raise ValueError("Expected an off-block fraction in [0, 1]")
    if abs(2 * fsum(estimate.mass.values()) / estimate.total - phi) > TOLERANCE:
        raise ValueError("Cross-block masses disagree with the off-block fraction")

    return estimate


def observations(root: Path) -> Iterator[Record]:
    """Yield the normalised coupling and mass reduction at the same weights."""
    for key, record in _panel(root):
        estimate = _scores(record)
        peak = max(estimate.gains.values())
        strongest = max(estimate.coupling.values())

        meta = dict(study=key.bundle, network=key.model, seed=f"seed_{key.seed}")
        for pair, gain in estimate.gains.items():
            score = estimate.coupling[pair]
            row = dict(meta, pair="+".join(pair), coupling=score, gain=gain)

            yield dict(
                row, largest_mass=gain == peak, largest_coupling=score == strongest
            )


def summary(root: Path) -> Record:
    """Compare maximisers and find the best adjacent merge by mean gain."""
    count = different = 0
    inner: dict[str, dict[str, list[float]]] = {}

    for key, record in _panel(root):
        estimate = _scores(record)
        gains = estimate.gains
        count += 1

        winners = merge_selection.best_choices(gains, gains).winners
        strongest = merge_selection.best_choices(estimate.coupling, gains).winners
        different += int(set(winners).isdisjoint(strongest))

        if key.bundle == "exp8":
            series = inner.setdefault(key.model, {})
            for k in ADJACENT:
                series.setdefault("+".join(k), []).append(gains[k])

    means = {k: {p: mean(x) for p, x in v.items()} for k, v in inner.items()}
    return dict(measurements=count, different_pairs=different, adjacent_gains=means)


def allocate(phi: float, weights: Mapping[Pair, float]) -> dict[Pair, float]:
    """Allocate the recorded fraction across all pairs before restricting choices."""
    if weights.keys() != set(PAIRS) or any(
        not isfinite(w) or w < 0 for w in weights.values()
    ):
        raise ValueError("Expected a complete set of finite, non-negative weights")

    total = fsum(weights.values())
    if total <= 0 or not isfinite(total) or not 0 <= phi <= 1:
        raise ValueError("Invalid allocation mass or weight sum")
    result = {key: phi * (w / total) for key, w in weights.items()}

    if abs(fsum(result.values()) - phi) > TOLERANCE:
        raise ValueError("Allocation does not conserve the off-block fraction")
    return result


def _merge(
    pair: Pair, sizes: dict[str, int], diagonal: Record, estimate: _Estimate
) -> Record:
    """Recompute the merged norm, remaining cross-block mass and both references."""
    a, b = pair
    size = sizes[a] + sizes[b]

    mass = estimate.mass[pair]
    norm = sqrt(fsum((diagonal[a] ** 2, diagonal[b] ** 2, 2 * mass)))
    remaining = fsum(x for k, x in estimate.mass.items() if k != pair)
    row = dict(merged_size=size, merged_norm=norm)

    others = [g for g in GROUPS if g not in pair]
    row["merged_phi_null"] = phi_null([size, *(sizes[g] for g in others)])
    row["merged_phi_sep"] = phi_sep([norm, *(diagonal[g] for g in others)])
    row["gain"] = estimate.gains[pair]
    return dict(row, phi_after=2 * remaining / estimate.total)


def _pair_rows(
    values: Record, sizes: dict[str, int], estimate: _Estimate
) -> dict[Pair, Record]:
    """Compare measured gains with size, norm-profile and uniform allocations."""
    phi, diagonal = values["phi"], values["diag_frob"]

    weights = {(a, b): diagonal[a] * diagonal[b] for a, b in PAIRS}
    counts = {(a, b): sizes[a] * sizes[b] for a, b in PAIRS}

    profile = allocate(phi, weights)
    size = allocate(phi, counts)
    density = phi / (2 * sum(counts.values()))
    pairs: dict[Pair, Record] = {}

    for pair in PAIRS:
        a, b = pair
        row: Record = dict(pair="+".join(pair), inner=pair in ADJACENT)
        row.update(p_i=sizes[a], p_j=sizes[b], a_i=diagonal[a], a_j=diagonal[b])
        row.update(coupling=estimate.coupling[pair], mass_sq=estimate.mass[pair])

        row.update(size_weight=counts[pair], profile_weight=weights[pair])
        row.update(_merge(pair, sizes, diagonal, estimate))
        if abs(row["phi_after"] - (phi - row["gain"])) > TOLERANCE:
            raise ValueError(f"Inconsistent residual fraction for {pair}")

        error = row["gain"] - profile[pair]
        row.update(profile_gain=profile[pair], profile_phi_after=phi - profile[pair])
        row.update(profile_error=error, profile_abs_error=abs(error))
        row.update(uniform_gain=phi / len(PAIRS), size_gain=size[pair])

        entries = 2 * counts[pair]
        row.update(extra_entries=entries, gain_per_entry=row["gain"] / entries)
        pairs[pair] = dict(row, size_gain_per_entry=density)

    if abs(fsum(row["profile_error"] for row in pairs.values())) > TOLERANCE:
        raise ValueError("Signed profile errors do not sum to zero")
    return pairs


def compare_map(values: Record) -> Comparison:
    """Compare all single merges of one six-group measurement in units of full mass.

    Supply the measured ``phi``, diagonal norms (``diag_frob``), forward
    ``coupling`` entries keyed by ``a->b`` and ``group_sizes`` in GROUPS order.
    The adjacent and unrestricted decisions share the same calibrated gains.
    """
    estimate = _scores(values)
    counts = values.get("group_sizes")
    if not isinstance(counts, list) or len(counts) != len(GROUPS):
        raise ValueError("Expected one group size per diagonal block")

    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Expected positive integer group sizes")
    sizes = dict(zip(GROUPS, counts, strict=True))
    pairs = _pair_rows(values, sizes, estimate)

    base = dict(total_sq=estimate.total, phi=values["phi"])
    base.update(phi_null=phi_null(counts), phi_sep=phi_sep(values["diag_frob"]))

    choices = {
        k: base | merge_selection.choices(pairs, k) for k in merge_selection.DOMAINS
    }
    return Comparison({k: base | row for k, row in pairs.items()}, choices)


def audit(root: Path) -> dict[merge_inputs.Key, Comparison]:
    """Verify the measurements and compare networks at matching snapshots and seeds."""
    results = {}

    for key, values in merge_inputs.verified(root).items():
        try:
            comparison = compare_map(values)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc

        meta = merge_inputs.metadata(key, values)
        pairs = {k: meta | row for k, row in comparison.pairs.items()}
        choices = {k: meta | row for k, row in comparison.choices.items()}
        results[key] = Comparison(pairs, choices)

    residual, plain = merge_inputs.PAIRED
    for key, result in results.items():
        other = key._replace(model=plain)
        if key.model == residual and other in results:
            merge_selection.network_contrasts(result, results[other])

    return results


def _write(path: Path, rows: list[Record]) -> None:
    """Write inapplicable network or stage contrasts as blank cells, distinct from zero."""
    fields = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(root: Path, output: Path) -> None:
    """Write pair and decision tables for each probe panel to a new directory."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")

    tables: dict[str, list[Record]] = {}
    for key, result in audit(root).items():
        prefix = "sensitivity-" if key.bundle == merge_inputs.SENSITIVITY else ""
        tables.setdefault(prefix + "pairs.csv", []).extend(result.pairs.values())
        tables.setdefault(prefix + "choices.csv", []).extend(result.choices.values())

    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        _write(output / name, rows)
