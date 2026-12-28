"""Estimate conditional uncertainty for paired stage and layer measurements."""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from off_block_hessian.experiments.crossing import verify

if TYPE_CHECKING:
    import numpy as np

Record = dict[str, Any]
_METRICS = ("S", "Phi", "Phi_sep")
_FAMILY_METRICS = ("S_stage", "S_layer", "DeltaS")
_PARTITIONS = ("stage", "layer")

_SCOPE = [
    "Intervals quantify probe variation at fixed weights and inputs.",
    "Floating-point errors in forward passes, Hessian products and reductions are separate sources of uncertainty.",
    "The two batches illustrate input variation at one training state.",
]

_LIMITATIONS = [
    "The maximum bootstrap statistic gives an approximate simultaneous interval.",
    "The jackknife measures sensitivity to individual probes; the probe budget is fixed.",
]


def quantile(values: Iterable[float], probability: float) -> float:
    """Compute a linearly interpolated empirical quantile."""
    x = sorted(float(z) for z in values)
    if not x or not 0 <= probability <= 1 or not all(math.isfinite(z) for z in x):
        raise ValueError("invalid quantile domain")

    position = (len(x) - 1) * probability
    low, high = math.floor(position), math.ceil(position)
    return x[low] + (position - low) * (x[high] - x[low])


def sample_sd(values: Iterable[float]) -> float:
    """Calculate the sample standard deviation."""
    xs = [float(x) for x in values]
    if len(xs) < 2 or not all(math.isfinite(x) for x in xs):
        raise ValueError("invalid SD domain")

    mean = math.fsum(xs) / len(xs)
    return math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (len(xs) - 1))


def _arrays(components: list[Record]) -> tuple[np.ndarray, np.ndarray]:
    """Convert component records to validated float64 arrays."""
    import numpy as np

    if not components:
        raise ValueError("empty components")

    try:
        d = np.asarray([c["diag_sq"] for c in components], dtype=np.float64)
        f = np.asarray([c["full_sq"] for c in components], dtype=np.float64)
    except (TypeError, ValueError, KeyError) as e:
        raise ValueError("malformed components") from e

    if d.ndim != 2 or d.shape[1] < 1 or not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("invalid diagonal squared components")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("invalid full squared components")

    return d, f


def _metrics(d: np.ndarray | np.float64, f: np.ndarray | np.float64) -> np.ndarray:
    """Calculate the profile ratio and curvature mass from pooled components."""
    import numpy as np

    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError("Pooled squared diagonal norms must be finite and positive")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("invalid pooled full denominator")

    total = np.sum(d, axis=-1, dtype=np.float64)
    separable_sq = np.sum(np.sqrt(d), axis=-1, dtype=np.float64) ** 2
    result = np.stack(
        (separable_sq / f, 1 - total / f, 1 - total / separable_sq), axis=-1
    )

    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite value in a pooled metric")
    return result


def pool(components: list[Record]) -> dict[str, float]:
    """Pool the squared norms before computing the profile ratios."""
    import numpy as np

    d, f = _arrays(components)
    result = _metrics(
        np.mean(d, axis=0, dtype=np.float64), np.mean(f, dtype=np.float64)
    )
    return {k: float(x) for k, x in zip(_METRICS, result, strict=False)}


def resample_indices(
    rng: np.random.Generator, cells: int, resamples: int = 10000
) -> list[np.ndarray]:
    """Draw independent indices for each cell and share them within a pair."""
    return [rng.integers(0, 30, size=(resamples, 30)) for _ in range(cells)]


def bootstrap_cell(
    stage: list[Record], layer: list[Record], indices: np.ndarray
) -> dict[str, np.ndarray]:
    """Recompute both partitions and their difference on common resamples."""
    import numpy as np

    result = {}
    for name, components in (("stage", stage), ("layer", layer)):
        d, f = _arrays(components)
        if len(f) != 30:
            raise ValueError("30 complete pairs required")

        result[name] = _metrics(
            np.mean(d[indices], axis=1, dtype=np.float64),
            np.mean(f[indices], axis=1, dtype=np.float64),
        )

    result["delta"] = result["stage"][:, 0] - result["layer"][:, 0]
    return result


def _leave_one_out(d: np.ndarray, f: np.ndarray, i: int) -> np.ndarray:
    """Pool the remaining vectors after removing the same replicate from both norms."""
    import numpy as np

    return _metrics(
        np.delete(d, i, axis=0).mean(axis=0, dtype=np.float64),
        np.delete(f, i).mean(dtype=np.float64),
    )


def jackknife(components: list[Record]) -> dict[str, dict[str, float]]:
    """Report leave-one-out bias and uncertainty diagnostics for one partition."""
    import numpy as np

    d, f = _arrays(components)
    r = len(f)
    if r < 2:
        raise ValueError("jackknife needs at least two vectors")

    point = _metrics(d.mean(axis=0, dtype=np.float64), f.mean(dtype=np.float64))
    loo = np.stack([_leave_one_out(d, f, i) for i in range(r)])
    mean = loo.mean(axis=0, dtype=np.float64)

    diagnostics = {}
    for j, k in enumerate(_METRICS):
        bias = float((r - 1) * (mean[j] - point[j]))
        spread = np.sum((loo[:, j] - mean[j]) ** 2, dtype=np.float64)
        diagnostics[k] = {"bias": bias, "se": float(np.sqrt((r - 1) / r * spread))}

    return diagnostics


def paired_delta_jackknife(
    stage: list[Record], layer: list[Record]
) -> dict[str, float]:
    """Report leave-one-out diagnostics for the paired difference."""
    import numpy as np

    values = [
        pool(stage[:i] + stage[i + 1 :])["S"] - pool(layer[:i] + layer[i + 1 :])["S"]
        for i in range(30)
    ]

    point = pool(stage)["S"] - pool(layer)["S"]
    mean = float(np.mean(values, dtype=np.float64))

    return {
        "bias": 29 * (mean - point),
        "se": math.sqrt(29 / 30 * math.fsum((x - mean) ** 2 for x in values)),
    }


def max_screen(observed: np.typing.ArrayLike, boot: np.typing.ArrayLike) -> Record:
    """Construct simultaneous intervals using the maximum standardised deviation."""
    import numpy as np

    observed = np.asarray(observed, dtype=np.float64)
    boot = np.asarray(boot, dtype=np.float64)

    if observed.shape != (36,) or boot.ndim != 2 or boot.shape[1] != 36:
        raise ValueError("fixed 36-metric family required")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(boot)):
        raise ValueError("Non-finite value in the family of metrics")

    sd = np.std(boot, axis=0, ddof=1, dtype=np.float64)
    # A constant column can have a round-off residue after mean reduction.
    constant = np.any(np.ptp(boot, axis=0) == 0)
    if constant or np.any(sd <= 0) or not np.all(np.isfinite(sd)):
        raise ValueError("Each bootstrap standard deviation must be finite and positive")

    maxima = np.max(np.abs(boot - observed) / sd, axis=1)
    critical = quantile(maxima, 0.95)
    bounds = np.stack((observed - critical * sd, observed + critical * sd), axis=1)

    return {
        "critical_value": critical,
        "fixed_sd": sd.tolist(),
        "intervals": bounds.tolist(),
    }


def classify(stage_interval: list[float], layer_interval: list[float]) -> str:
    """Resolve a crossing only when both intervals exclude one on opposite sides."""
    if stage_interval[0] > 1 and layer_interval[1] < 1:
        return "resolved_crossing"

    if stage_interval[1] < 1 and layer_interval[0] > 1:
        return "resolved_reverse_crossing"
    return "unresolved"


def _marginal(point: float, values: np.ndarray) -> Record:
    """Report the estimate, percentile interval and bootstrap standard deviation."""
    interval = [quantile(values, p) for p in (0.025, 0.975)]
    half_width = (interval[1] - interval[0]) / 2

    result: Record = {
        "estimate": point,
        "bootstrap_mc_se": sample_sd(values),
        "percentile_95": interval,
    }

    result.update(
        half_width=half_width,
        descriptive_half_width_target=0.03,
        target_met=half_width <= 0.03,
    )

    return result


def _paired_components(
    row: Record, pairs: list[Record]
) -> tuple[list[Record], list[Record]]:
    """Require a complete, ordered pair of observations for each replicate."""

    if row["reasons"]:
        raise ValueError("record integrity errors")
    if row["status"] != "complete" or len(pairs) != 30:
        raise ValueError("incomplete cell: 30 complete pairs required")

    if [p["replicate"] for p in pairs] != list(range(30)):
        raise ValueError("replicate identity/order mismatch")
    return [p["stage"] for p in pairs], [p["layer"] for p in pairs]


def _diagnostics(stage: list[Record], layer: list[Record]) -> Record:
    """Keep valid bootstrap results even when a leave-one-out domain is irregular."""
    diagnostics: Record = {}

    for name, components in (("stage", stage), ("layer", layer)):
        try:
            diagnostics[name] = jackknife(components)
        except ValueError as e:
            diagnostics[name] = {"unavailable": str(e)}

    try:
        diagnostics["DeltaS"] = paired_delta_jackknife(stage, layer)
    except ValueError as e:
        diagnostics["DeltaS"] = {"unavailable": str(e)}
    return diagnostics


def _partition_intervals(point: dict[str, float], draws: np.ndarray) -> Record:
    """Match each pooled metric to its column of paired bootstrap draws."""
    return {k: _marginal(point[k], draws[:, j]) for j, k in enumerate(_METRICS)}


def _pooled_components(components: list[Record]) -> Record:
    """Retain the mean squared norms underlying each point estimate."""
    import numpy as np

    d, f = _arrays(components)
    return {
        "diag_sq": d.mean(axis=0, dtype=np.float64).tolist(),
        "full_sq": float(f.mean(dtype=np.float64)),
    }


def _estimate_cell(
    row: Record, pairs: list[Record], indices: np.ndarray
) -> tuple[list[float], list[np.ndarray]]:
    """Add marginal intervals and return the three columns for the family screen."""
    stage, layer = _paired_components(row, pairs)
    components = {"stage": stage, "layer": layer}

    points = {k: pool(v) for k, v in components.items()}
    draws = bootstrap_cell(stage, layer, indices)
    diagnostics = _diagnostics(stage, layer)

    row["partitions"] = {
        name: _partition_intervals(points[name], draws[name]) for name in _PARTITIONS
    }
    row["pooled_components"] = {k: _pooled_components(v) for k, v in components.items()}

    delta = points["stage"]["S"] - points["layer"]["S"]
    row["DeltaS"] = _marginal(delta, draws["delta"])
    row["jackknife"] = diagnostics

    row["marginal_domain"] = (
        "Complete cell; all original and bootstrap pooled domains finite and regular. "
        "Approximate conditional MC intervals."
    )

    observed = [points["stage"]["S"], points["layer"]["S"], delta]
    columns = [draws["stage"][:, 0], draws["layer"][:, 0], draws["delta"]]
    return observed, columns


def _screen_family(
    rows: list[Record], points: list[float], draws: list[np.ndarray], reasons: list[str]
) -> Record:
    """Screen the whole roster or report the reason simultaneous intervals are unavailable."""
    import numpy as np

    registry = [f"{c['id']}:{k}" for c in rows for k in _FAMILY_METRICS]
    family: Record = {"metrics": registry}

    if not reasons:
        try:
            screen = max_screen(points, np.stack(draws, axis=1))
        except ValueError as e:
            reasons.append(str(e))

    if reasons:
        family.update(status="unavailable", reasons=reasons, critical_value=None)
        return family

    family.update(status="available", **screen)
    for i, row in enumerate(rows):
        intervals = screen["intervals"][3 * i : 3 * i + 3]
        row["screen_95"] = dict(zip(_FAMILY_METRICS, intervals, strict=False))
        row["crossing"] = classify(intervals[0], intervals[1])

    return family


def _analyse_roster(
    order: list[Record], cells: list[Record], indices: list[np.ndarray]
) -> tuple[list[Record], Record]:
    """Keep the assigned stream and failure reasons for every scheduled cell."""
    lookup = {c["id"]: c for c in cells}
    reasons = []

    if len(lookup) != len(cells) or set(lookup) != {c["id"] for c in order}:
        reasons.append("input cell roster differs from fixed 12")

    rows, observed, columns = [], [], []
    for index, fixed in enumerate(order):
        cell = lookup.get(fixed["id"], {"status": "not_started", "pairs": []})
        pairs = cell.get("pairs", [])

        row = dict(fixed, status=cell["status"], complete_pairs=len(pairs))
        row["reasons"] = list(cell.get("integrity_errors", []))
        row["crossing"] = "screen_unavailable"
        rows.append(row)

        try:
            points, draws = _estimate_cell(row, pairs, indices[index])
        except (ValueError, TypeError, KeyError) as e:
            row["reasons"].append(str(e))
            reasons.append(f"{fixed['id']}: {e}")

            row["marginal_domain"] = (
                "Unavailable; all draws retained at their original values."
            )
            continue

        observed.extend(points)
        columns.extend(draws)

    return rows, _screen_family(rows, observed, columns, reasons)


def _compare_batches(a: Record, b: Record) -> Record:
    """Report descriptive differences between two disjoint batches at the same checkpoint."""
    row: Record = dict(seed=a["seed"], model=a["model"])
    row["interpretation"] = (
        "Two disjoint input batches evaluated at the same saved checkpoint."
    )

    if "partitions" not in a or "partitions" not in b:
        row["unavailable"] = "one or both cells incomplete/invalid"
        return row

    row["B1_minus_B0_S"] = {
        p: b["partitions"][p]["S"]["estimate"] - a["partitions"][p]["S"]["estimate"]
        for p in _PARTITIONS
    }
    row["B1_minus_B0_DeltaS"] = b["DeltaS"]["estimate"] - a["DeltaS"]["estimate"]

    return row


def _input_comparisons(rows: list[Record]) -> list[Record]:
    """Pair the two fixed batches in seed and architecture order."""
    lookup = {(c["seed"], c["model"], c["batch"]): c for c in rows}
    comparisons = []

    for seed in (42, 43, 44):
        for model in ("resnet18", "plain_resnet18"):
            a, b = (lookup[seed, model, batch] for batch in ("B0", "B1"))
            comparisons.append(_compare_batches(a, b))
    return comparisons


def analyze(cells: list[Record]) -> Record:
    """Calculate conditional intervals and compare the fixed input batches."""
    import numpy as np

    order = verify.roster()
    rng = np.random.default_rng(20261020)
    # Allocate streams to missing cells too, keeping subsequent draws independent of outcomes.
    indices = resample_indices(rng, 12)
    rows, family = _analyse_roster(order, cells, indices)

    result: Record = dict(statistics=dict(verify.STATISTICS), cells=rows, family=family)
    result["input_comparisons"] = _input_comparisons(rows)
    result["interpretation"] = _SCOPE + _LIMITATIONS

    result["complete"] = all(
        c["status"] == "complete" and c["complete_pairs"] == 30 and not c["reasons"]
        for c in rows
    )

    return result


def parser() -> argparse.ArgumentParser:
    """Define the manifest, measurement and output paths."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", required=True, type=Path, help="prepared crossing manifest"
    )

    run_help = "completed or partial measurement directory"
    p.add_argument("--run-dir", required=True, type=Path, help=run_help)
    p.add_argument("--output", required=True, type=Path, help="new JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    """Check the measurement campaign and write its uncertainty analysis."""
    args = parser().parse_args(argv)
    m = verify.read_json(args.manifest)
    metadata = verify.metadata_check(m)

    if metadata["status"] != "PASS":
        raise ValueError(metadata["errors"])
    cells, _ = verify.read_run(m, args.run_dir, verify.digest(args.manifest))

    result: Record = {
        "manifest_sha256": verify.digest(args.manifest),
        "campaign_sha256": verify.digest(args.run_dir / "campaign.json"),
        "metadata_verification": metadata,
    }

    analysis = analyze(cells)
    result["analysis"] = analysis
    verify.write_json(args.output, result)

    print(
        f"Analysis saved exclusively to {args.output}; complete={analysis['complete']}; "
        f"family={analysis['family']['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
