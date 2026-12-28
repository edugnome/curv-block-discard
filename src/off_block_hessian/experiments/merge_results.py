"""Merge disjoint result shards and aggregate the combined per-seed records."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from off_block_hessian.experiments import provenance

Bundle = dict[str, Any]


def _seed_key(name: str) -> tuple[int, str]:
    """Sort numbered seeds numerically and retain deterministic tie-breaking."""
    import sys

    _, _, number = name.partition("_")
    return (int(number), name) if number.isdigit() else (sys.maxsize, name)


def _sorted_seeds(seeds: dict[str, Any]) -> dict[str, Any]:
    """Order seed records numerically before aggregation."""
    return dict(sorted(seeds.items(), key=lambda item: _seed_key(item[0])))


def _add_seeds(target: dict[str, Any], seeds: dict[str, Any], where: str) -> None:
    """Collect per-seed records, refusing a second result for the same seed."""
    for seed, payload in seeds.items():
        if seed in target:
            raise ValueError(f"{where}: seed {seed!r} appears in two shards")
        target[seed] = payload


def _require_shared_value(
    seen: dict[str, Any], key: str, value: Any, label: str, where: str
) -> None:
    """Record a shared value and reject conflicting values from later shards."""

    if key in seen and seen[key] != value:
        mismatch = f"{seen[key]} vs {value}"
        raise ValueError(f"{where}: {label} differs between shards ({mismatch})")

    seen[key] = value


def _with_meta(meta: Bundle | None, merged: Bundle) -> Bundle:
    """Place available provenance before the merged measurement data."""
    return merged if meta is None else {provenance.META_KEY: meta, **merged}


def merge_exp7(shards: Sequence[Bundle]) -> Bundle:
    """Merge and aggregate training runs by optimiser."""
    from .training_comparison import aggregate_method

    meta = provenance.merge_provenance(shards)
    seeds_by_method: dict[str, dict[str, Any]] = {}
    target_by_method: dict[str, float] = {}

    for shard in shards:
        for method, entry in provenance.data_items(shard):
            _add_training_entry(method, entry, seeds_by_method, target_by_method)

    results = {
        method: aggregate_method(_sorted_seeds(seeds), target_by_method[method])
        for method, seeds in seeds_by_method.items()
    }
    return _with_meta(meta, results)


def _add_training_entry(
    method: str, entry: Bundle,
    seeds_by_method: dict[str, Bundle], target_by_method: dict[str, float],
) -> None:
    """Collect an optimiser's seeds under a single validation accuracy target."""

    where = f"exp7 method {method!r}"
    seeds = seeds_by_method.setdefault(method, {})
    _add_seeds(seeds, entry["seeds"], where)
    _require_shared_value(target_by_method, method, entry["target_acc"], "target_acc", where)


def merge_exp8(shards: Sequence[Bundle]) -> Bundle:
    """Merge and aggregate block measurements by model and checkpoint."""
    from .block_profiles import aggregate

    meta = provenance.merge_provenance(shards)
    seeds_by_checkpoint: dict[str, dict[str, Bundle]] = {}

    for shard in shards:
        for arch, checkpoints in provenance.data_items(shard):
            _add_checkpoints(arch, checkpoints, seeds_by_checkpoint.setdefault(arch, {}))

    ordered = {
        arch: {label: _sorted_seeds(seeds) for label, seeds in checkpoints.items()}
        for arch, checkpoints in seeds_by_checkpoint.items()
    }
    return _with_meta(meta, aggregate(ordered))


def _add_checkpoints(arch: str, checkpoints: Bundle, target: dict[str, Bundle]) -> None:
    """Collect each checkpoint's seeds within one architecture."""
    for label, entry in checkpoints.items():
        seeds = target.setdefault(label, {})
        _add_seeds(seeds, entry["seeds"], f"exp8 {arch}/{label}")


def merge_exp9(shards: Sequence[Bundle]) -> Bundle:
    """Merge and aggregate frozen-decoder measurements by model."""
    from .decoder_profiles import aggregate

    meta = provenance.merge_provenance(shards)
    seeds_by_model: dict[str, Bundle] = {}
    parameter_counts: dict[str, int] = {}

    for shard in shards:
        for model, entry in provenance.data_items(shard):
            _add_decoder_entry(model, entry, seeds_by_model, parameter_counts)

    ordered = {model: _sorted_seeds(seeds) for model, seeds in seeds_by_model.items()}
    return _with_meta(meta, aggregate(ordered, parameter_counts))


def _add_decoder_entry(
    model: str, entry: Bundle,
    seeds_by_model: dict[str, Bundle], parameter_counts: dict[str, int],
) -> None:
    """Collect a decoder's seeds and require agreement on the parameter count."""

    where = f"exp9 model {model!r}"
    seeds = seeds_by_model.setdefault(model, {})
    _add_seeds(seeds, entry["seeds"], where)
    _require_shared_value(parameter_counts, model, entry["n_params"], "n_params", where)


def _protocol_fields(meta: Bundle) -> list[str]:
    """Return the ordered protocol keys, excluding optional environment fields."""
    return [key for key in meta if key not in provenance.SORTED_DISTINCT_FIELDS]


def _require_matching_protocol_fields(metas: Sequence[Bundle]) -> None:
    """Require every validity shard to label its protocol in the same order."""
    if not metas:
        return
    expected = _protocol_fields(metas[0])

    for meta in metas[1:]:
        fields = _protocol_fields(meta)
        if fields != expected:

            mismatch = f"{expected} vs {fields}"
            raise ValueError(f"exp11 meta: shards record different protocol fields ({mismatch})")


def _merge_exp11_meta(shards: Sequence[Bundle]) -> Bundle:
    """Merge flat validity metadata, keeping distinct optional environment values."""
    metas = [shard["meta"] for shard in shards]
    _require_matching_protocol_fields(metas)

    protocol: Bundle = {}
    seed_union: set[int] = set()
    environment: dict[str, list[Any]] = {}

    for meta in metas:
        for key, value in meta.items():
            if key == "seeds":
                seed_union.update(value)
                continue

            if key in provenance.SORTED_DISTINCT_FIELDS:
                environment.setdefault(key, []).append(value)
            else:
                _require_shared_value(protocol, key, value, key, "exp11 meta")

    protocol["seeds"] = sorted(seed_union)
    return protocol | {key: provenance._distinct(values) for key, values in environment.items()}


def _coordinates(rows: list[Bundle], field: str, expected: list) -> None:
    """Forbid averaging observations from different steps or evaluation points."""
    values = [row[field] for row in rows]
    if values != expected or len(set(values)) != len(values):
        raise ValueError(f"Expected {field} coordinates {expected}, got {values}")


def _check_trajectory(shard: Bundle) -> None:
    """Bind every trajectory to its declared seeds, steps and displacement grids."""
    meta = shard["meta"]
    seeds = shard["seeds"]
    expected = [f"seed_{seed}" for seed in meta["seeds"]]

    if sorted(seeds) != sorted(expected):
        raise ValueError("Seed roster differs from validity measurements")

    for run in seeds.values():
        probes = run["probes"]
        _coordinates(probes, "step", meta["probe_steps"])

        for probe in probes:
            for field in ("curve_d0", "curve_vmax"):
                if field in probe:
                    _coordinates(probe[field], "t", meta["t_grid"])

            if "kinks" in probe:
                _coordinates(probe["kinks"]["rows"], "t", meta["kink_t_grid"])


def merge_exp11(shards: Sequence[Bundle]) -> Bundle:
    """Merge the step-validity measurements and their flat protocol metadata."""
    from .step_validity import _aggregate

    seeds: Bundle = {}
    for shard in shards:
        _check_trajectory(shard)
        _add_seeds(seeds, shard["seeds"], "exp11")

    ordered = _sorted_seeds(seeds)

    return {
        "meta": _merge_exp11_meta(shards),
        "seeds": ordered,
        "aggregate": _aggregate(ordered),
    }


MERGERS: dict[str, Callable[[Sequence[Bundle]], Bundle]] = {
    "exp7": merge_exp7, "exp8": merge_exp8,
    "exp9": merge_exp9, "exp11": merge_exp11,
}


def _describe(kind: str, merged: Bundle) -> str:
    """Summarise how many seeds contribute to each merged group."""
    if kind == "exp11":
        return f"  seeds: {len(merged['seeds'])}"

    entries = provenance.data_items(merged)
    if kind == "exp8":
        return "\n".join(_describe_checkpoints(arch, entry) for arch, entry in entries)

    return "\n".join(f"  {key}: {len(entry['seeds'])} seeds" for key, entry in entries)


def _describe_checkpoints(arch: str, checkpoints: Bundle) -> str:
    """List the seed counts of an architecture's checkpoints in record order."""
    counts = ", ".join(f"{label}: {len(entry['seeds'])}" for label, entry in checkpoints.items())
    return f"  {arch}: {counts}"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Select a result type, its shard paths and the destination JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="merged results.json to write")
    parser.add_argument("shards", type=Path, nargs="+", help="shard results.json files")

    parser.add_argument(
        "--kind", required=True, choices=sorted(MERGERS),
        help="result type: training (exp7), blocks (exp8), decoders (exp9), validity (exp11)",
    )
    return parser.parse_args(argv)


def _read_shard(path: Path) -> Bundle:
    """Read the per-seed records and metadata from one shard file."""
    with path.open() as stream:
        return json.load(stream)


def main(argv: Sequence[str] | None = None) -> None:
    """Read result shards and write a merged bundle of the selected kind."""
    args = _parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Choose a new merged output: {args.out}")

    shards = [_read_shard(path) for path in args.shards]
    merged = MERGERS[args.kind](shards)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(merged, stream, indent=2)

    print(f"{args.kind}: merged {len(shards)} shards -> {args.out}")
    print(_describe(args.kind, merged))


if __name__ == "__main__":
    main()
