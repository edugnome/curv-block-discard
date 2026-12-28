"""Validate the measurements used for the scalar observation exports."""

from __future__ import annotations

import math
from typing import Any

from off_block_hessian.analysis.profiles import ARCHITECTURES, STAGES
from off_block_hessian.analysis.profiles_training import CORRECTED, METHODS
from off_block_hessian.analysis.quadratic_steps import STEPS
from off_block_hessian.analysis.validity import _rel_err
from off_block_hessian.records.article import Record

from .config import DataPaths
from .loader import clear_cache, load

_SEEDS = ("seed_42", "seed_43", "seed_44")
_GROUPS = ("stem", "layer1", "layer2", "layer3", "layer4", "head")
_PAIRS = {f"{v}->{w}" for v in _GROUPS for w in _GROUPS if v != w}
_REFRESHES = list(range(0, 3000, 20))

_LONG: tuple[str, ...] = ("init", "25", "50", "75", "100", "125", "mid")
_LONG += ("175", "200", "225", "250", "275", "final")
_WIDTHS = ("resnet18_w0.5", "resnet18", "resnet18_w2.0", "resnet34")
_DECODERS = ("Qwen/Qwen2.5-0.5B", "meta-llama/Llama-3.2-1B")

_PROFILES = {
    "exp8": (ARCHITECTURES, STAGES, _SEEDS),
    "exp8_a1_v2": (ARCHITECTURES, STAGES, _SEEDS),
    "exp8_a1_width": (_WIDTHS, STAGES, _SEEDS),
    "exp8_a1_imagenet32": (ARCHITECTURES, STAGES, _SEEDS),

    "exp8_a1_long": (ARCHITECTURES, _LONG, _SEEDS),
    "exp8_a2": (("resnet50",), ("init",), (*_SEEDS, "seed_45", "seed_46")),
    "exp8_a2_gran_v3": (("resnet50",), ("init",), _SEEDS),
    "exp8_a1_long_gran_m3000": (ARCHITECTURES, ("final",), _SEEDS),

    "exp9": (("tiny", "small", "base"), (), _SEEDS),
    "exp9_a3_llm": (_DECODERS, (), _SEEDS),
}

_LEVELS = {"exp8_a2_gran_v3": ("block", "layer"), "exp8_a1_long_gran_m3000": ("layer",)}
_SOURCES = {"exp11": "kfac", "exp11_sgd": "sgd", "exp11_adam": "adam"}
_REPEAT = "exp11_kfac_seam"
_PROTOCOL = ("t_grid", "probe_steps", "tolerance", "damping", "lr", "batch_size")

INPUTS = sorted(
    (*_PROFILES, *_SOURCES, _REPEAT, "exp7", "exp10", "exp8_crossing_check", "causal_pilot")
)


def _require(condition: bool, context: str) -> None:
    """Reject an invalid observation, identifying the affected measurement."""
    if not condition:
        raise ValueError(context)


def _profile(phi: float, norms: Record, context: str) -> None:
    """Check a fraction and its diagonal block norms at one partition."""
    _require(math.isfinite(phi), f"{context}: invalid Phi")
    valid = all(math.isfinite(x) and x >= 0 for x in norms.values())
    _require(bool(norms) and valid, f"{context}: invalid diagonal profile")


def _profile_sample(record: Record, study: str, context: str) -> None:
    """Require measured group sizes and the study's additional probe estimates."""
    norms = record["diag_frob"]
    sizes = record["group_sizes"]
    _profile(record["phi"], norms, context)

    valid = isinstance(sizes, list) and len(sizes) == len(norms) > 1
    _require(valid and all(type(n) is int and n > 0 for n in sizes), f"{context}: group_sizes")
    if study == "exp8_a1_long":
        _require(math.isfinite(record["phi_by_probes"]["300"]), f"{context}: 300-probe estimate")

    for level in _LEVELS.get(study, ()):
        norms = record["diag_frob_by_granularity"][level]
        _profile(record["phi_by_granularity"][level], norms, f"{context}/{level}")


def _profiles(bundles: dict[str, Record]) -> None:
    """Check the complete architecture, checkpoint and seed grid."""
    for study, (models, checkpoints, seeds) in _PROFILES.items():
        for model in models:
            entry = bundles[study][model]

            for checkpoint in checkpoints or (None,):
                cell = entry if checkpoint is None else entry[checkpoint]
                context = f"{study}/{model}/{checkpoint}"
                _require(set(cell["seeds"]) == set(seeds), f"{context}: seed cohort")

                for seed, payload in cell["seeds"].items():
                    _profile_sample(payload, study, f"{context}/{seed}")

                for key in ("mean", "std"):
                    value = cell["phi"][key] if "phi" in cell else cell[f"phi_{key}"]
                    _require(math.isfinite(value), f"{context}: Phi {key}")


def _validate_granularity_restore(gran: Record) -> None:
    """Check the checkpoint identities in either public or measurement records."""
    config = gran["meta"]["config"]
    if gran["meta"].get("format") == "curv-scientific-granularity-v1":
        restored = [{"experiment": "exp8_a1_long", "seed": s, "epoch": 300} for s in (42, 43, 44)]

        valid = "restore_checkpoints_dir" not in config and config["restored_from"] == restored
    else:
        paths = {f"results/exp8_a1_long_s{s}" for s in (42, 43, 44)}
        valid = "restored_from" not in config and set(config["restore_checkpoints_dir"]) == paths

    _require(valid, "exp8_a1_long_gran_m3000: inconsistent checkpoint origins")


def _restored_profiles(gran: Record, long: Record) -> None:
    """Compare evaluation accuracies with those recorded before regrouping."""
    config = gran["meta"]["config"]
    _require(config["n_probes"] == 3000, "Expected 3000 probes for regrouping")
    _require(config["training"]["epochs"] == 300, "Expected the 300-epoch checkpoint")

    _require(config["dataset"] == "cifar100", "Expected CIFAR-100 for regrouping")
    _require(config["hessian_batch_size"] == 32, "Expected 32 evaluation images")
    _validate_granularity_restore(gran)

    for model in ARCHITECTURES:
        final = long[model]["final"]["seeds"]
        for seed, run in gran[model]["final"]["seeds"].items():
            same = run["test_acc"] == final[seed]["test_acc"]
            _require(same, f"{model}/{seed}: accuracy differs after checkpoint restore")


def _validate_pilot(pilot: Record) -> None:
    """Check the pilot cohort and the source receipts when present."""
    from off_block_hessian.records.causal_pilot import validated_rows

    validated_rows(pilot)
    if pilot.get("format") == "curv-scientific-pilot-v1":
        _require("provenance" not in pilot, "causal_pilot: public envelope")
        return

    provenance = pilot["provenance"]
    _require(len(provenance["inputs"]) == 9, "causal_pilot: incomplete inputs")
    _require(len(provenance["source_sha256"]) == 64, "causal_pilot: source digest")
    _require(len(provenance["summary"]["sha256"]) == 64, "causal_pilot: summary digest")

    files = {"results.json", "status.json", "provenance.json", "thresholds.json"}
    for record in provenance["inputs"]:
        _require(set(record["sha256"]) == files, "causal_pilot: incomplete input manifest")


def _cross_terms(record: Record, context: str) -> None:
    """Require both actions and symmetric coupling for every off-diagonal pair."""
    pairs = record["pairs"]
    _require(pairs.keys() == _PAIRS, f"{context}: cross-term pair grid")

    for pair, values in pairs.items():
        for key in ("coupling", "eps"):
            number = values[key]
            _require(math.isfinite(number) and number >= 0, f"{context}/{pair}/{key}")

        v, w = pair.split("->")
        reverse = pairs[f"{w}->{v}"]["coupling"]
        symmetric = math.isclose(values["coupling"], reverse, rel_tol=1e-12)
        _require(symmetric, f"{context}/{pair}: asymmetric coupling")


def _training(study: Record) -> None:
    """Validate proposal fields and the epoch and refresh schedules by method."""
    from .diagnostics import complete_proposal_decomposition

    complete_proposal_decomposition(study)
    for method in METHODS:
        seeds = study[method]["seeds"]
        _require(set(seeds) == set(_SEEDS), f"exp7/{method}: seed cohort")

        for seed, run in seeds.items():
            context = f"exp7/{method}/{seed}"
            for key in ("val_acc", "val_loss", "wall_sec_per_epoch", "hvp_per_epoch"):
                _require(len(run[key]) == 30, f"{context}: incomplete {key}")

            if method not in ("sgd", "adam"):
                steps = [r["step"] for r in run["model_decrease"]]
                _require(steps == _REFRESHES, f"{context}: incomplete refresh measurements")

            if method in CORRECTED:
                steps = [r["step"] for r in run["cross_term"]]
                _require(steps == _REFRESHES, f"{context}: incomplete cross-term measurements")
                for record in run["cross_term"]:
                    _cross_terms(record, f"{context}/step={record['step']}")


def _zero_rank_recorded(records: list[Record]) -> bool:
    """Allow undefined aggregate rank only for a recorded zero spectral norm."""
    from off_block_hessian.hessian.spectrum import conditioning_from_extremes

    undefined = False
    for record in records:
        keys = ("lambda_max", "lambda_min", "sigma", "frob_sq")
        if not all(math.isfinite(record[key]) for key in keys):
            return False

        if record["sigma"] < 0 or record["frob_sq"] < 0:
            return False
        expected = conditioning_from_extremes(
            record["lambda_max"], record["lambda_min"], record["sigma"], record["frob_sq"], ()
        )

        if math.isnan(expected["stable_rank"]):
            if not math.isnan(record["stable_rank"]):
                return False
            undefined = True

        elif not math.isfinite(record["stable_rank"]):
            return False
    return undefined


def _check_condition(record: Record, damping: str, context: str) -> None:
    """A non-positive shifted minimum permits an infinite condition number."""
    kappa = record["kappa"][damping]
    indefinite = record["lambda_min"]["mean"] + float(damping) <= 0
    infinite = kappa["mean"] == math.inf

    valid = math.isfinite(kappa["mean"]) or (indefinite and infinite)
    _require(valid, f"{context}: invalid kappa/{damping}/mean")
    valid = math.isfinite(kappa["std"]) or (infinite and math.isnan(kappa["std"]))
    _require(valid, f"{context}: invalid kappa/{damping}/std")


def _conditioning(study: Record) -> None:
    """Validate the reported matrix-free spectral and conditioning summaries."""
    for checkpoint in ("init", "final"):
        cell = study["resnet18"]["resnet18"][checkpoint]
        _require(set(cell["blocks"]) == set(_GROUPS), f"exp10/{checkpoint}: block grid")

        for block, record in (("full", cell["full"]), *cell["blocks"].items()):
            context = f"exp10/{checkpoint}/{block}"
            for key in ("lambda_max", "lambda_min"):
                for field in ("mean", "std"):
                    _require(math.isfinite(record[key][field]), f"{context}/{key}/{field}")

            rank = record["stable_rank"]
            if not all(math.isfinite(rank[k]) for k in ("mean", "std")):
                seeds = cell["seeds"].values()
                raw = [r["full"] if block == "full" else r["blocks"][block] for r in seeds]

                missing = math.isnan(rank["mean"]) and math.isnan(rank["std"])
                _require(missing and _zero_rank_recorded(raw), f"{context}: stable_rank")

            for damping in ("0.01", "0.1"):
                _check_condition(record, damping, context)


def _check_arm_protocol(arms: dict[str, Record]) -> None:
    """Align optimisers by step source, seed cohort and common probe protocol."""
    _require(_SOURCES.keys() <= arms.keys(), "Missing step-validity arm")
    reference = arms["exp11"]
    _require(isinstance(reference, dict), "Missing K-FAC measurements")

    for name, source in _SOURCES.items():
        arm = arms[name]
        _require(isinstance(arm, dict), f"Missing {name} measurements")
        meta = arm["meta"]

        # Only the main K-FAC measurements omit the source field.
        recorded = meta.get("step_source", "kfac")
        _require(recorded == source, f"{name}: expected {source} steps")
        _require(arm["seeds"].keys() == reference["seeds"].keys(), f"{name}: seed cohort")

        for key in _PROTOCOL:
            _require(meta[key] == reference["meta"][key], f"{name}: {key} protocol")
        steps = [p["step"] for p in arm["aggregate"]["probes"]]
        _require(steps == meta["probe_steps"], f"{name}: inconsistent probe steps")


def _measurement(value: Any, context: str, aggregate: bool, allow_nan: bool = False) -> None:
    """Check a single observation or both moments of a seed summary."""
    values = (value["mean"], value["std"]) if aggregate else (value,)
    valid = all(math.isfinite(v) or (allow_nan and math.isnan(v)) for v in values)
    _require(valid, f"{context}: invalid measurement")


def _curve_point(point: Record, context: str, samples: list[Record]) -> None:
    """Distinguish infinite prediction errors from missing measurements."""
    for key in ("dL", "m", "secant"):
        _measurement(point[key], f"{context}/{key}", bool(samples))
    error = point["rel_err"]

    # A finite prediction and loss can yield an infinite ratio, including by overflow.
    if not samples and error == math.inf:
        _require(_rel_err(point["dL"], point["m"]) == math.inf, f"{context}: infinite error")
    elif any(p["rel_err"] == math.inf for p in samples):
        expected = error["mean"] == math.inf and math.isnan(error["std"])
        _require(expected, f"{context}: error moments")

    else:
        _measurement(error, f"{context}/rel_err", bool(samples))


_FIELDS = {
    "decomposition": ("norm_d0", "g_dot_d0", "d0_H_d0", "lambda_norm_d0_sq"),
    "sharpness": ("curv_along_d0", "lambda_max", "lambda_min"),
    "payoff": ("m_kfac", "loss_theta", "loss_d0", "norm_d0"),
}


def _validity_probe(
    probe: Record, grid: list[float], context: str, samples: list[Record] | None = None
) -> None:
    """Validate one step, retaining an undefined extent for an empty prefix."""
    aggregate = samples is not None
    _measurement(probe["t_star"], f"{context}/t_star", aggregate, allow_nan=True)

    for section, fields in _FIELDS.items():
        for field in fields:
            _measurement(probe[section][field], f"{context}/{section}/{field}", aggregate)

    payoff = probe["payoff"]
    undefined = payoff["m_kfac"] == 0
    if samples is not None:
        undefined = any(math.isnan(row["payoff"]["rho"]) for row in samples)
    _measurement(payoff["rho"], f"{context}/payoff/rho", aggregate, undefined)

    curve = probe["curve_d0"]
    _require([p["t"] for p in curve] == grid, f"{context}: incomplete curve_d0")
    for i, point in enumerate(curve):
        raw = [sample["curve_d0"][i] for sample in samples or ()]
        _curve_point(point, f"{context}/curve_d0/t={point['t']}", raw)

    endpoints = [p for p in probe["kinks"]["rows"] if p["t"] == 1.0]
    _require(len(endpoints) == 1, f"{context}: expected one kink measurement at t=1")
    _measurement(endpoints[0]["relu_frac"], f"{context}/kinks/t=1/relu_frac", aggregate)


def _validate_arm(name: str, arm: Record, reference: Record) -> None:
    """Check raw probes before using them to interpret undefined aggregate fields."""
    seeds = (_SEEDS[0],) if name == _REPEAT else _SEEDS
    _require(set(arm["seeds"]) == set(seeds), f"{name}: seed cohort")

    meta = arm["meta"]
    for key in _PROTOCOL:
        _require(meta[key] == reference[key], f"{name}: {key} protocol")
    aggregate = arm["aggregate"]["probes"]
    _require(tuple(p["step"] for p in aggregate) == STEPS, f"{name}: aggregate steps")

    for seed, run in arm["seeds"].items():
        steps = tuple(p["step"] for p in run["probes"])
        _require(steps == STEPS, f"{name}/{seed}: missing or duplicate probe")
        for probe in run["probes"]:
            _validity_probe(probe, meta["t_grid"], f"{name}/{seed}/step={probe['step']}")

    for i, probe in enumerate(aggregate):
        samples = [run["probes"][i] for run in arm["seeds"].values()]
        _validity_probe(probe, meta["t_grid"], f"{name}/aggregate/step={probe['step']}", samples)


def _validity(bundles: dict[str, Record]) -> None:
    """Identify the independent K-FAC repeat by its protocol."""
    from .diagnostics import validity_resolution

    _check_arm_protocol(bundles)
    _require(bundles[_REPEAT]["meta"].get("step_source") == "kfac", f"{_REPEAT}: step source")
    for name in (*_SOURCES, _REPEAT):
        _validate_arm(name, bundles[name], bundles["exp11"]["meta"])
    validity_resolution(bundles["exp11"], bundles[_REPEAT])


def validate_studies(bundles: dict[str, Record]) -> None:
    """Require the study cohorts, protocols and measurements used by the exports."""
    from .crossing import crossing_summary

    for study in INPUTS:
        _require(isinstance(bundles.get(study), dict), f"{study}: missing bundle")

    try:
        crossing_summary(bundles["exp8_crossing_check"])
        _profiles(bundles)
        _restored_profiles(bundles["exp8_a1_long_gran_m3000"], bundles["exp8_a1_long"])

        _training(bundles["exp7"])
        _validity(bundles)
        _conditioning(bundles["exp10"])
        _validate_pilot(bundles["causal_pilot"])

    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Missing or invalid study measurement: {exc}") from exc


def load_studies(paths: DataPaths) -> dict[str, Record]:
    """Read and validate the scalar studies before writing any observations."""
    clear_cache()
    bundles = {}

    for study in INPUTS:
        path = paths.get(study)
        _require(path.is_file(), f"{study}: missing bundle {path}")

        try:
            bundles[study] = load(paths, study)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{study}: {path}: {exc}") from exc

    validate_studies(bundles)
    return bundles
