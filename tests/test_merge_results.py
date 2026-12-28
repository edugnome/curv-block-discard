"""Compare merged shards with unsplit synthetic measurements."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

from off_block_hessian.experiments import merge_results
from off_block_hessian.experiments.config import Exp7Config, Exp8Config, Exp9Config
from off_block_hessian.experiments.provenance import META_KEY, data_keys, provenance

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_DEVICE = torch.device("cpu")


def _records_equal(a: Any, b: Any) -> bool:
    """Compare nested records, treating two undefined rates as equal."""
    import math

    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_records_equal(a[k], b[k]) for k in a)

    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _records_equal(x, y) for x, y in zip(a, b, strict=True)
        )

    return bool(a == b)


def _json_roundtrip(bundle: Any) -> Any:
    """The bundle as read back from results.json (tuples -> lists, NaN preserved)."""
    return json.loads(json.dumps(bundle))


_EXP8_CONFIG = replace(Exp8Config.a1_from_scratch(), n_probes=4, hessian_batch_size=8)
_EXP9_CONFIG = replace(Exp9Config.a3_toy(), models=["tiny", "small"], n_probes=4)


def _seed_numbers(seeds: Sequence[str]) -> list[int]:
    """Translate seed record keys into the ordered integers in the protocol."""
    return sorted(int(name.partition("_")[2]) for name in seeds)


def _exp7_meta(
    bundle: dict[str, Any], methods: Sequence[str], seeds: Sequence[str]
) -> dict[str, Any]:
    """The run's provenance narrowed to one job's methods and seeds."""
    import copy

    meta = copy.deepcopy(bundle[META_KEY])
    meta["config"]["methods"] = list(methods)
    meta["config"]["training"]["seeds"] = _seed_numbers(seeds)
    return meta


def _exp8_meta(archs: Sequence[str], seeds: Sequence[str]) -> dict[str, Any]:
    """Record the model and seed axes for one block profile shard."""
    meta = provenance(_EXP8_CONFIG, experiment="exp8")
    meta["config"]["archs"] = list(archs)
    meta["config"]["training"]["seeds"] = _seed_numbers(seeds)
    return meta


def _exp9_meta(models: Sequence[str], seeds: Sequence[str]) -> dict[str, Any]:
    """Record the model and seed axes for one decoder profile shard."""
    meta = provenance(_EXP9_CONFIG, experiment="exp9")
    meta["config"]["models"] = list(models)
    meta["config"]["seeds"] = _seed_numbers(seeds)
    return meta


def _without_meta(shard: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the shard with its provenance removed."""
    return {key: value for key, value in shard.items() if key != META_KEY}


def _with_config_override(shard: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """A copy of ``shard`` whose provenance config field at ``path`` is ``value``."""
    import copy

    out = copy.deepcopy(shard)
    node = out[META_KEY]["config"]
    *parents, leaf = path.split(".")

    for name in parents:
        node = node[name]
    node[leaf] = value
    return out


def synthetic_exp7_config() -> Exp7Config:
    """Use a small probe and training budget for the synthetic comparison."""
    base = Exp7Config.b1_mlp()
    training = replace(base.training, epochs=1, max_steps=12, seeds=[42, 43])

    return replace(
        base, methods=["kfac", "kfac+overlay"], training=training,

        measure_period=4, coupling_n_probes_online=2, coupling_n_probes=1,
        overlay_rank=1, overlay_n_power_iter=1, hessian_batch_size=8,
    )


@cache
def synthetic_exp7_bundle() -> dict[str, Any]:
    """Generate a shared comparison bundle from short synthetic runs."""
    from off_block_hessian.experiments.training_comparison import Exp7Runner

    config = synthetic_exp7_config()
    return _json_roundtrip(Exp7Runner(config, _DEVICE).run())


def exp7_shard(
    bundle: dict[str, Any], methods: list[str], seeds: list[str]
) -> dict[str, Any]:
    """Model a runner restricted to the specified methods and seeds."""
    from off_block_hessian.experiments.training_comparison import aggregate_method

    shard = {META_KEY: _exp7_meta(bundle, methods, seeds)}
    for method in methods:
        entry = bundle[method]
        chosen = {seed: entry["seeds"][seed] for seed in seeds}
        shard[method] = aggregate_method(chosen, entry["target_acc"])

    return _json_roundtrip(shard)


@cache
def merged_synthetic_exp7() -> dict[str, Any]:
    """A synthetic bundle split by seed and merged back."""
    bundle = synthetic_exp7_bundle()
    methods = data_keys(bundle)
    seeds = list(bundle[methods[0]]["seeds"])

    return merge_results.merge_exp7([exp7_shard(bundle, methods, [seed]) for seed in seeds])


def _raises_value_error(fn: Callable[..., Any], *args: Any) -> None:
    """Require a merge to reject incompatible shards."""
    with pytest.raises(ValueError):
        fn(*args)


def test_merge_exp7_split_by_method() -> None:
    """Recover the unsplit bundle from optimiser shards."""
    bundle = synthetic_exp7_bundle()
    seeds = list(bundle["kfac"]["seeds"])
    shards = [exp7_shard(bundle, [m], seeds) for m in data_keys(bundle)]

    assert _records_equal(merge_results.merge_exp7(shards), bundle)
    assert _records_equal(merge_results.merge_exp7(shards[::-1]), bundle)


def test_merge_exp7_split_by_seed() -> None:
    """Recover the unsplit bundle from seed shards."""
    bundle = synthetic_exp7_bundle()
    assert _records_equal(merged_synthetic_exp7(), bundle), "seed shards must re-merge"

    methods = data_keys(bundle)
    seeds = list(bundle[methods[0]]["seeds"])

    reversed_shards = [exp7_shard(bundle, methods, [seed]) for seed in reversed(seeds)]
    assert _records_equal(merge_results.merge_exp7(reversed_shards), bundle)


def test_merge_exp7_split_by_method_and_seed() -> None:
    """Recover the unsplit bundle from optimiser and seed shards."""
    bundle = synthetic_exp7_bundle()
    seeds = list(bundle["kfac"]["seeds"])

    shards = [
        exp7_shard(bundle, ["kfac"], seeds[:1]),
        exp7_shard(bundle, ["kfac", "kfac+overlay"], seeds[1:]),
        exp7_shard(bundle, ["kfac+overlay"], seeds[:1]),
    ]

    assert _records_equal(merge_results.merge_exp7(shards), bundle)


def test_merge_exp7_rejects_duplicate_seed() -> None:
    """Reject duplicate optimiser and seed results."""
    bundle = synthetic_exp7_bundle()
    seeds = list(bundle["kfac"]["seeds"])
    whole = exp7_shard(bundle, data_keys(bundle), seeds)
    again = exp7_shard(bundle, ["kfac"], seeds[:1])

    _raises_value_error(merge_results.merge_exp7, [whole, again])


def test_merge_exp7_rejects_target_mismatch() -> None:
    """Reject competing accuracy targets for the same optimiser."""
    bundle = synthetic_exp7_bundle()
    seeds = list(bundle["kfac"]["seeds"])
    first = exp7_shard(bundle, ["kfac"], seeds[:1])
    second = exp7_shard(bundle, ["kfac"], seeds[1:])

    second["kfac"]["target_acc"] += 0.1
    _raises_value_error(merge_results.merge_exp7, [first, second])


def _block_observation(arch_index: int, step_index: int, seed: int) -> dict[str, Any]:
    """Provide distinct block measurements for each model, checkpoint and seed."""

    return {
        "phi": 0.2 * (arch_index + 1) + 0.01 * step_index + 0.001 * seed,
        "diag_frob": {"stem": 1.0 + seed, "head": 2.0 + step_index},
        "coupling": {"stem->head": 0.3 + 0.01 * seed}, "test_acc": 0.5 + 0.01 * seed,
    }


def _exp8_raw(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    """Build a block profile with independent observations at each checkpoint."""
    raw: dict[str, Any] = {}
    checkpoints = ["init", "mid", "final"]

    for arch_index, arch in enumerate(["resnet18", "plain_resnet18"]):
        raw[arch] = {
            label: {f"seed_{seed}": _block_observation(arch_index, step, seed) for seed in seeds}
            for step, label in enumerate(checkpoints)
        }

    return raw


def _exp8_shard(raw: dict[str, Any], archs: list[str], seeds: list[str]) -> dict[str, Any]:
    """Aggregate a subset of the block observations into a result shard."""
    from off_block_hessian.experiments.block_profiles import aggregate

    chosen = {
        arch: {label: {seed: records[seed] for seed in seeds} for label, records in raw[arch].items()}
        for arch in archs
    }

    meta = _exp8_meta(archs, seeds)
    return _json_roundtrip({META_KEY: meta, **aggregate(chosen)})


def _exp8_unsplit(
    raw: dict[str, Any], archs: list[str] | None = None
) -> dict[str, Any]:
    """Build the complete block profile in the requested architecture order."""
    keys = list(raw) if archs is None else archs
    return _exp8_shard(raw, keys, list(raw[keys[0]]["init"]))


def test_merge_exp8_matches_unsplit() -> None:
    """Compare re-aggregation with an unsplit block profile."""
    raw = _exp8_raw()
    unsplit = _exp8_unsplit(raw)
    archs = list(raw)
    seeds = list(raw[archs[0]]["init"])

    by_seed = [_exp8_shard(raw, archs, [s]) for s in seeds]
    assert _records_equal(merge_results.merge_exp8(by_seed), unsplit), "seed shards"
    assert _records_equal(merge_results.merge_exp8(by_seed[::-1]), unsplit), "seed shards, any order"

    # Split axes are sorted independently of the shard order.
    sorted_axis = _exp8_unsplit(raw, sorted(archs))
    by_arch = [_exp8_shard(raw, [a], seeds) for a in archs]
    assert _records_equal(merge_results.merge_exp8(by_arch), sorted_axis), "arch shards"

    mixed = [
        _exp8_shard(raw, ["resnet18"], seeds[:2]),
        _exp8_shard(raw, ["resnet18"], seeds[2:]),
        _exp8_shard(raw, ["plain_resnet18"], seeds),
    ]

    assert _records_equal(merge_results.merge_exp8(mixed), sorted_axis), "arch x seed shards"


def test_merge_exp8_rejects_duplicate_seed() -> None:
    """Reject duplicate block measurements."""
    raw = _exp8_raw()
    whole = _exp8_shard(raw, list(raw), ["seed_42", "seed_43", "seed_44"])
    again = _exp8_shard(raw, ["plain_resnet18"], ["seed_43"])

    _raises_value_error(merge_results.merge_exp8, [whole, again])


def _decoder_observation(model_index: int, seed: int) -> dict[str, Any]:
    """Generate synthetic probe results that vary by decoder index and seed."""

    return {
        "phi": 0.1 * (model_index + 1) + 0.001 * seed,
        "diag_frob": {"embed": 1.0 + seed, "head": 2.0},
        "coupling": {"embed->head": 0.2 + 0.01 * seed},
    }


def _exp9_raw(seeds: tuple[int, ...] = (42, 43, 44)) -> tuple[dict[str, Any], dict[str, int]]:
    """Build distinct decoder measurements for each model and seed."""
    raw = {
        model: {f"seed_{seed}": _decoder_observation(index, seed) for seed in seeds}
        for index, model in enumerate(["tiny", "small"])
    }

    return raw, {"tiny": 1000, "small": 4000}


def _exp9_shard(
    raw: dict[str, Any], n_params: dict[str, int], models: list[str], seeds: list[str],
) -> dict[str, Any]:
    """Aggregate a subset of decoder measurements into a result shard."""
    from off_block_hessian.experiments.decoder_profiles import aggregate

    chosen = {model: {seed: raw[model][seed] for seed in seeds} for model in models}
    counts = {model: n_params[model] for model in models}
    return _json_roundtrip({META_KEY: _exp9_meta(models, seeds), **aggregate(chosen, counts)})


def _exp9_unsplit(
    raw: dict[str, Any], n_params: dict[str, int], models: list[str] | None = None
) -> dict[str, Any]:
    """Build the complete decoder profile in the requested model order."""
    keys = list(raw) if models is None else models
    return _exp9_shard(raw, n_params, keys, list(raw[keys[0]]))


def test_merge_exp9_matches_unsplit() -> None:
    """Compare re-aggregation with an unsplit decoder profile."""
    raw, n_params = _exp9_raw()
    unsplit = _exp9_unsplit(raw, n_params)
    models = list(raw)
    seeds = list(raw[models[0]])

    by_seed = [_exp9_shard(raw, n_params, models, [s]) for s in seeds]
    assert _records_equal(merge_results.merge_exp9(by_seed), unsplit), "seed shards"
    assert _records_equal(merge_results.merge_exp9(by_seed[::-1]), unsplit)

    by_model = [_exp9_shard(raw, n_params, [m], seeds) for m in models]
    sorted_axis = _exp9_unsplit(raw, n_params, sorted(models))
    assert _records_equal(merge_results.merge_exp9(by_model), sorted_axis)


def test_merge_exp9_rejects_duplicate_seed() -> None:
    """Reject two probe records for the same decoder and seed."""
    raw, n_params = _exp9_raw()
    seeds = list(raw["tiny"])
    whole = _exp9_shard(raw, n_params, list(raw), seeds)
    again = _exp9_shard(raw, n_params, ["tiny"], seeds[:1])

    _raises_value_error(merge_results.merge_exp9, [whole, again])


def test_merge_exp9_rejects_parameter_count_mismatch() -> None:
    """Reject incompatible model sizes even with disjoint probe seeds."""
    raw, n_params = _exp9_raw()
    seeds = list(raw["tiny"])

    first = _exp9_shard(raw, n_params, ["tiny"], seeds[:1])
    second = _exp9_shard(raw, n_params, ["tiny"], seeds[1:])
    second["tiny"]["n_params"] += 1
    _raises_value_error(merge_results.merge_exp9, [first, second])


# Step-validity records store protocol fields at the top level.
_EXP11_META: dict[str, Any] = {
    "model": "mlp",
    "dataset": "synthetic",
    "pretrained": False,

    "batch_size": 256,
    "damping": 1.0,
    "lr": 1.0,
    "fisher_type": "mc",
    "kfac_refresh_period": 20,


    "probe_steps": [0, 20],
    "t_grid": [0.01, 0.1, 1.0],
    "kink_t_grid": [0.1, 1.0],
    "tolerance": 0.1, "n_lanczos_iter": 3,
}


def _exp11_meta(seeds: Sequence[str]) -> dict[str, Any]:
    """The run's protocol block narrowed to one job's seeds (exp11's only split axis)."""
    return {**_EXP11_META, "seeds": _seed_numbers(seeds)}


def _exp11_probe(step: int, seed: int) -> dict[str, Any]:
    """Return a synthetic radius and nested step decomposition for each probe."""

    return {
        "step": step,
        "t_star": 0.01 * step + 0.001 * seed,
        "decomposition": {"norm_d0": 1.0 + 0.1 * step + seed},
    }


def _validity_trajectory(seed: int) -> dict[str, Any]:
    """Provide two probe steps in a synthetic training trajectory."""
    return {
        "probes": [_exp11_probe(0, seed), _exp11_probe(20, seed)],
        "loss_trajectory": [1.0, 0.5], "val_acc": [0.5], "n_steps": 21,
    }


def _exp11_raw(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    """Group synthetic step measurements by seed."""
    return {f"seed_{seed}": _validity_trajectory(seed) for seed in seeds}


def _exp11_shard(raw: dict[str, Any], seeds: list[str]) -> dict[str, Any]:
    """Build a step-validity shard from the requested seeds."""
    from off_block_hessian.experiments.step_validity import _aggregate

    chosen = {s: raw[s] for s in seeds}
    return _json_roundtrip({
        "meta": _exp11_meta(seeds), "seeds": chosen, "aggregate": _aggregate(chosen),
    })


def _exp11_unsplit(raw: dict[str, Any]) -> dict[str, Any]:
    """What one unsplit run over ``raw`` writes."""
    return _exp11_shard(raw, list(raw))


def test_merge_exp11_matches_unsplit() -> None:
    """Compare merged validity records with the unsplit result."""
    raw = _exp11_raw()
    unsplit = _exp11_unsplit(raw)
    seeds = list(raw)

    by_seed = [_exp11_shard(raw, [s]) for s in seeds]
    assert _records_equal(merge_results.merge_exp11(by_seed), unsplit), "seed shards"
    assert _records_equal(merge_results.merge_exp11(by_seed[::-1]), unsplit)


def test_merge_exp11_rejects_duplicate_seed() -> None:
    """Reject duplicate seeds in the step-validity data."""
    raw = _exp11_raw()
    whole = _exp11_shard(raw, list(raw))
    again = _exp11_shard(raw, ["seed_43"])

    _raises_value_error(merge_results.merge_exp11, [whole, again])


def test_merge_exp11_rejects_a_protocol_field_mismatch() -> None:
    """A disagreement anywhere but ``seeds`` is refused, naming the field."""
    raw = _exp11_raw()
    seeds = list(raw)
    first = _exp11_shard(raw, seeds[:1])
    second = _exp11_shard(raw, seeds[1:])

    second["meta"]["damping"] = 10.0
    _raises_value_error(merge_results.merge_exp11, [first, second])


def test_merge_exp11_meta_seeds_is_the_sorted_union() -> None:
    """Record all validity seeds in sorted order."""
    raw = _exp11_raw()
    seeds = list(raw)
    shards = [_exp11_shard(raw, [s]) for s in reversed(seeds)]

    assert merge_results.merge_exp11(shards)["meta"]["seeds"] == _seed_numbers(seeds)


def test_merge_exp11_environment_key_disagreement_becomes_a_list() -> None:
    """Keep both source cleanliness states when they differ across shards."""
    raw = _exp11_raw()
    seeds = list(raw)
    first = _exp11_shard(raw, seeds[:1])
    second = _exp11_shard(raw, seeds[1:])

    first["meta"]["git_dirty"] = True
    second["meta"]["git_dirty"] = False
    assert merge_results.merge_exp11([first, second])["meta"]["git_dirty"] == [False, True]


def test_merge_exp11_environment_keys_may_be_absent_on_older_shards() -> None:
    """Exp11 shards may omit sorted-distinct environment fields present on others."""
    raw = _exp11_raw()
    seeds = list(raw)
    old = _exp11_shard(raw, seeds[:1])
    new = _exp11_shard(raw, seeds[1:])

    environment = {"torch": "2.11.0+cu130", "git_commit": "a" * 40, "git_tree": "checkout"}
    new["meta"].update(environment)
    merged = merge_results.merge_exp11([old, new])["meta"]

    assert {key: merged[key] for key in environment} == environment
    assert merged["seeds"] == _seed_numbers(seeds)


def test_merge_keeps_one_provenance_block_with_the_axes_unioned() -> None:
    """The merged bundle carries one block: shared protocol, re-united split axes."""
    bundle = synthetic_exp7_bundle()
    merged = merged_synthetic_exp7()
    assert merged[META_KEY] == bundle[META_KEY], "seed shards re-unite the run's block"

    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    config = merge_results.merge_exp8([_exp8_shard(raw, [a], seeds) for a in raw])[META_KEY]["config"]

    assert config["archs"] == sorted(raw), "sorted union of the axis"
    assert config["training"]["seeds"] == _seed_numbers(seeds)
    assert config["n_probes"] == _EXP8_CONFIG.n_probes, "a protocol constant is shared"
    assert config["hessian_batch_size"] == _EXP8_CONFIG.hessian_batch_size


def test_merge_rejects_a_protocol_constant_mismatch() -> None:
    """Probe counts, batch sizes, widths, the learning rate: all must agree."""
    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    first = _exp8_shard(raw, ["resnet18"], seeds[:1])
    rest = _exp8_shard(raw, ["resnet18"], seeds[1:])

    mismatches = (
        ("n_probes", 100), ("hessian_batch_size", 64),
        ("training.batch_size", 256), ("training.lr", 0.5), ("training.epochs", 10),
        ("image_size", 224), ("num_classes", 10),
    )

    for path, value in mismatches:
        changed = _with_config_override(rest, path, value)
        _raises_value_error(merge_results.merge_exp8, [first, changed])


def test_merge_exp7_rejects_a_damping_mismatch() -> None:
    """Require the same damping protocol for all shards of a training run."""
    bundle = synthetic_exp7_bundle()
    seeds = list(bundle["kfac"]["seeds"])
    first = exp7_shard(bundle, ["kfac"], seeds[:1])

    second = _with_config_override(exp7_shard(bundle, ["kfac"], seeds[1:]), "damping", 10.0)
    _raises_value_error(merge_results.merge_exp7, [first, second])


def test_merge_rejects_a_foreign_experiment() -> None:
    """Reject shards labelled as different experiments."""
    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    first = _exp8_shard(raw, ["resnet18"], seeds[:1])
    second = _exp8_shard(raw, ["resnet18"], seeds[1:])

    second[META_KEY]["experiment"] = "exp9"
    _raises_value_error(merge_results.merge_exp8, [first, second])


def test_merge_records_a_differing_environment_instead_of_refusing_it() -> None:
    """A shard rerun on another torch build (or commit) is merged, and says so."""
    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    first = _exp8_shard(raw, ["resnet18"], seeds[:1])
    second = _exp8_shard(raw, ["resnet18"], seeds[1:])

    second[META_KEY]["torch"] = "1.13.0"
    if "git_commit" in first[META_KEY]:
        second[META_KEY]["git_commit"] = "0" * 40

    merged = merge_results.merge_exp8([first, second])[META_KEY]
    assert merged["torch"] == sorted(["1.13.0", first[META_KEY]["torch"]])
    if "git_commit" in first[META_KEY]:
        assert merged["git_commit"] == sorted(["0" * 40, first[META_KEY]["git_commit"]])


def test_merge_rejects_a_shard_without_provenance() -> None:
    """Reject a mixture of shards that provide provenance and shards that omit it."""
    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    new = _exp8_shard(raw, ["resnet18"], seeds[:1])
    old = _without_meta(_exp8_shard(raw, ["resnet18"], seeds[1:]))

    _raises_value_error(merge_results.merge_exp8, [new, old])


def test_merge_of_shards_without_provenance_adds_no_block() -> None:
    """Omit provenance in the merged result when every input shard omits it."""
    raw = _exp8_raw()
    seeds = list(raw["resnet18"]["init"])
    shards = [_without_meta(_exp8_shard(raw, list(raw), [s])) for s in seeds]

    merged = merge_results.merge_exp8(shards)
    assert META_KEY not in merged
    assert _records_equal(merged, _without_meta(_exp8_unsplit(raw)))


def test_merge_cli_writes_merged_bundle(tmp_path: Path) -> None:
    """Read the merged JSON produced by the command."""
    raw, n_params = _exp9_raw()
    shard_paths = []

    for seed in raw["tiny"]:
        path = tmp_path / f"{seed}.json"
        path.write_text(json.dumps(_exp9_shard(raw, n_params, list(raw), [seed])))
        shard_paths.append(str(path))

    out = tmp_path / "merged" / "results.json"
    merge_results.main([str(out), *shard_paths, "--kind", "exp9"])
    assert _records_equal(json.loads(out.read_text()), _exp9_unsplit(raw, n_params))


def test_merge_block_profile_weights_each_seed_equally() -> None:
    """Compute block mass statistics across individual runs, giving each seed equal weight."""
    import statistics

    raw = _exp8_raw()
    arch = "resnet18"
    seeds = list(raw[arch]["init"])
    shards = [_exp8_shard(raw, [arch], group) for group in (seeds[:1], seeds[1:])]

    merged = merge_results.merge_exp8(shards)[arch]["init"]
    masses = [report["phi"] for report in raw[arch]["init"].values()]
    assert merged["phi_mean"] == pytest.approx(statistics.mean(masses))
    assert merged["phi_std"] == pytest.approx(statistics.pstdev(masses))
