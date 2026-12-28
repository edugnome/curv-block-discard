"""Estimate off-block fractions and compare partitions and training schedules."""

import math
from operator import itemgetter
from pathlib import Path
from statistics import mean, pstdev, stdev
from typing import NamedTuple

import numpy as np
from scipy.stats import t

from off_block_hessian.records.article import Record, read_study

ARCHITECTURES = ("resnet18", "plain_resnet18")
STAGES = ("init", "mid", "final")


class Profile(NamedTuple):
    """Off-block mass fraction, diagonal-profile reference and scale of one Hessian."""

    phi: float
    sep: float
    scale: float


def _reference(values: list[float]) -> float:
    """Return the fraction outside the diagonal of the normalised outer product."""
    if not any(values) or any(x < 0 or not math.isfinite(x) for x in values):
        raise ValueError("Expected a finite non-negative profile of positive mass")
    return 1 - math.fsum(x * x for x in values) / math.fsum(values) ** 2


def measured_profile(record: Record, partition: str = "stage") -> Profile:
    """Use a fraction and diagonal norms from the same probe run and partition."""

    if partition == "stage":
        phi, norms = record["phi"], record["diag_frob"]
    else:
        phi = record["phi_by_granularity"][partition]
        norms = record["diag_frob_by_granularity"][partition]

    sep = _reference(list(norms.values()))
    if not math.isfinite(phi) or phi >= 1:
        raise ValueError("A positive diagonal requires a finite fraction below one")
    return Profile(phi, sep, (1 - phi) / (1 - sep))


def profile(seeds: Record, partition: str = "stage") -> Record:
    """Average the three within-seed quantities, using divisor n for the spread."""
    sample = [measured_profile(r, partition) for r in seeds.values()]
    phi, sep, scale = zip(*sample, strict=True)
    result = dict(phi=mean(phi), sd=pstdev(phi), sep=mean(sep), scale=mean(scale))

    if partition == "stage":
        (sizes,) = {tuple(r["group_sizes"]) for r in seeds.values()}
        lengths = {len(r["diag_frob"]) for r in seeds.values()}

        if min(sizes) <= 0 or lengths != {len(sizes)}:
            raise ValueError("Inconsistent group sizes and diagonal blocks")
        result["null"] = _reference(list(sizes))

    return result


def recorded_profile(seeds: Record, observed: float) -> Record:
    """Keep the recorded stage mean for strict comparisons after checking the probes."""
    stats = profile(seeds)
    if not math.isclose(stats["phi"], observed, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Recorded Phi disagrees with the seed mean")
    return dict(stats, phi=observed)


def toy_extremes(study: Record) -> Record:
    """Pair the lowest and highest mean toy fractions with those models' size references."""
    candidates: list[Record] = []
    for model, entry in study.items():
        if model == "meta":
            continue

        stats = recorded_profile(entry["seeds"], entry["phi"]["mean"])
        candidates.append(dict(model=model, phi=stats["phi"], size_reference=stats["null"]))

    if not candidates:
        raise ValueError("Expected at least one toy decoder profile")
    key = itemgetter("phi")
    return dict(minimum=min(candidates, key=key), maximum=max(candidates, key=key))


def _paired(residual: Record, plain: Record) -> list[tuple[Record, Record]]:
    """Align two architectures by training seed, rejecting incomplete pairs."""
    a, b = residual["seeds"], plain["seeds"]
    if not a or a.keys() != b.keys():
        raise ValueError("Training seeds differ between architectures")
    return [(a[name], b[name]) for name in sorted(a)]


def _long_phi(record: Record) -> float:
    """Read Phi from the 300-probe sweep, which uses more probes than the training estimate."""
    return record["phi_by_probes"]["300"]


def paired_checkpoint(residual: Record, plain: Record) -> Record:
    """Use sample spread for paired differences and population spread for each model."""
    pairs = _paired(residual, plain)
    if len(pairs) < 2:
        raise ValueError("A paired sample spread needs at least two training seeds")

    a, b = np.array([(_long_phi(x), _long_phi(y)) for x, y in pairs]).T
    delta = a - b

    accuracy = np.mean([[x["test_acc"], y["test_acc"]] for x, y in pairs], axis=0)
    result = dict(resnet=(a.mean(), a.std()), plain=(b.mean(), b.std()))
    return dict(
        result, accuracy=accuracy.tolist(), delta=(delta.mean(), delta.std(ddof=1))
    )


def trajectory(study: Record) -> dict[int, Record]:
    """Compare architectures at identical epochs along the longer schedule."""
    end = study["meta"]["config"]["training"]["epochs"]
    aliases = dict(init=0, mid=end // 2, final=end)
    residual, plain = (study[arch] for arch in ARCHITECTURES)

    if residual.keys() != plain.keys():
        raise ValueError("Checkpoint grids differ between architectures")

    results = {}
    for key, checkpoint in residual.items():
        epoch = aliases[key] if key in aliases else int(key)

        if epoch in results:
            raise ValueError(f"Duplicate checkpoint for epoch {epoch}")
        results[epoch] = paired_checkpoint(checkpoint, plain[key])

    return dict(sorted(results.items()))


def _interval(values: list[float]) -> Record:
    """Two-sided Student interval over independent seed summaries."""
    centre = mean(values)
    if len(values) < 2:
        return dict(mean=centre, interval=None)

    half = float(t.ppf(0.975, len(values) - 1)) * stdev(values) / math.sqrt(len(values))
    return dict(mean=centre, interval=[centre - half, centre + half])


def matched_accuracy(study: Record, tolerance: float) -> Record:
    """Match post-initial Plain checkpoints by nearest ResNet accuracy within seed."""
    residual, plain = (study[arch] for arch in ARCHITECTURES)
    differences: dict[str, list[float]] = {}

    for label, checkpoint in plain.items():
        if label == "init":
            continue

        for seed, target in checkpoint["seeds"].items():
            candidates = [r["seeds"][seed] for r in residual.values()]
            accuracy = target["test_acc"]
            best = min(candidates, key=lambda x: abs(x["test_acc"] - accuracy))

            if abs(best["test_acc"] - accuracy) <= tolerance:
                delta = _long_phi(best) - _long_phi(target)
                differences.setdefault(seed, []).append(delta)

    means = {seed: mean(values) for seed, values in differences.items()}
    if not means:
        return dict(mean=None, interval=None, count=0, seed_means={})

    result = _interval(list(means.values()))
    return dict(result, count=sum(map(len, differences.values())), seed_means=means)


def _partition_contrast(study: Record, partition: str) -> Record:
    """Estimate paired differences in fractions, references and log scales."""
    checkpoints = [study[arch]["final"] for arch in ARCHITECTURES]
    pairs = _paired(*checkpoints)
    a, b = [[measured_profile(pair[i], partition) for pair in pairs] for i in (0, 1)]

    scales = {
        arch: _interval([p.scale for p in arm])
        for arch, arm in zip(ARCHITECTURES, (a, b), strict=True)
    }

    paired = list(zip(a, b, strict=True))
    phi = _interval([r.phi - p.phi for r, p in paired])
    sep = _interval([r.sep - p.sep for r, p in paired])
    log_scale = _interval([math.log(r.scale / p.scale) for r, p in paired])
    return dict(scale=scales, delta_phi=phi, delta_sep=sep, delta_log_scale=log_scale)


def _replication(first: Record, repeat: Record, label: str) -> Record:
    """Average corresponding CIFAR executions before forming the seed interval."""
    differences = []
    for study in (first, repeat):
        residual, plain = (study[arch][label] for arch in ARCHITECTURES)
        pairs = _paired(residual, plain)

        keys = sorted(residual["seeds"])
        delta = [a["phi"] - b["phi"] for a, b in pairs]
        differences.append(dict(zip(keys, delta, strict=True)))

    a, b = differences
    if a.keys() != b.keys():
        raise ValueError("CIFAR executions differ in their training seeds")
    paired = _interval([(a[k] + b[k]) / 2 for k in a])
    return dict(first=a, repeat=b, paired=paired)


def head_contribution(record: Record) -> Record:
    """Recover the mass incident on a fresh classifier and the body-only scale."""
    norms = record["diag_frob"]
    edges: dict[frozenset[str], float] = {}

    for key, coupling in record["coupling"].items():
        a, b = key.split("->")
        pair = frozenset((a, b))

        if a == b or pair in edges or not pair.issubset(norms):
            raise ValueError(f"Invalid or repeated coupling pair: {key}")
        edges[pair] = coupling**2 * norms[a] * norms[b]

    if "head" not in norms or len(edges) != math.comb(len(norms), 2):
        raise ValueError("The classifier share requires every unordered block pair")
    if not all(math.isfinite(x) and x >= 0 for x in edges.values()):
        raise ValueError("Invalid squared block mass")

    body = [x for name, x in norms.items() if name != "head"]
    off = math.fsum(x for pair, x in edges.items() if "head" not in pair)
    total = math.fsum(edges.values())
    squared = math.fsum(x * x for x in body) + 2 * off

    if not total or not squared:
        raise ValueError("Undefined classifier share or body profile")
    return dict(head_share=1 - off / total, body_scale=math.fsum(body) ** 2 / squared)


def _mean_couplings(seeds: Record) -> dict[str, float]:
    """Average couplings over runs for the common set of observed pairs."""
    samples = [run["coupling"] for run in seeds.values()]
    keys = samples[0].keys()
    if any(sample.keys() != keys for sample in samples):
        raise ValueError("Coupling pairs differ between probe runs")

    return {k: mean(sample[k] for sample in samples) for k in keys}


def _head_summary(root: Path) -> Record:
    """Separate independent head initialisations from the three-partition study."""
    heads = read_study(root, "exp8_a2")["resnet50"]["init"]["seeds"]
    coupled = {name: head_contribution(r) for name, r in heads.items()}
    seeds = read_study(root, "exp8_a2_gran_v3")["resnet50"]["init"]["seeds"]
    partitions = {}

    for level in ("stage", "block", "layer"):
        sample = [measured_profile(r, level) for r in seeds.values()]
        summary = profile(seeds, level)
        summary["mass_ratio"] = mean(p.phi / (p.scale * p.sep) for p in sample)
        partitions[level] = summary

    ratio = partitions["stage"]["phi"] / partitions["layer"]["phi"]
    result = dict(initialisations=coupled, coupling=_mean_couplings(heads))
    return dict(result, partitions=partitions, stage_over_layer=ratio)


def _decoder_pairs(root: Path) -> Record:
    """Rank measured pairs by mean coupling for the decoder role comparison."""
    result = {}

    for study in ("exp9", "exp9_a3_llm"):
        for name, entry in read_study(root, study).items():
            if name == "meta":
                continue

            coupling = _mean_couplings(entry["seeds"])
            ranked = sorted(coupling.items(), key=lambda item: -item[1])
            result[name] = ranked[:3]

    return result


def structural_summary(root: Path) -> Record:
    """Report training-seed contrasts separately from conditional probe uncertainty."""
    first = read_study(root, "exp8")
    repeat = read_study(root, "exp8_a1_v2")
    long = read_study(root, "exp8_a1_long")
    final = read_study(root, "exp8_a1_long_gran_m3000")

    cifar = {label: _replication(first, repeat, label) for label in ("mid", "final")}
    grid = (0.005, 0.01, 0.02, 0.03, 0.05, 0.10)
    matched = {str(tol): matched_accuracy(long, tol) for tol in grid}
    contrasts = {part: _partition_contrast(final, part) for part in ("stage", "layer")}
    result = dict(cifar=cifar, accuracy_matched=matched, partitions=contrasts)

    return dict(
        result, classifier=_head_summary(root), decoder_pairs=_decoder_pairs(root)
    )
