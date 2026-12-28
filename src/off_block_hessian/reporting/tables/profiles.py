"""Format the curvature profiles, training diagnostics and conditional comparisons."""

import math
from collections.abc import Iterator
from pathlib import Path

from off_block_hessian.analysis import profiles, profiles_training
from off_block_hessian.analysis.profiles_crossing import crossing
from off_block_hessian.records.article import Record, read_study
from off_block_hessian.reporting.rows import body, row

_METHODS = dict(
    sgd="SGD", adam="Adam", kfac="K-FAC", ekfac="EKFAC", newton_cg="Newton--CG"
)

_VERDICT = dict(
    resolved_crossing="yes",
    resolved_reverse_crossing="reverse",
    unresolved="unresolved",
)

_ARCHITECTURES = {"resnet18": "ResNet-18", "plain_resnet18": "Plain-18"}
_WIDTHS = (("resnet18_w0.5", "0.5"), ("resnet18", "1"), ("resnet18_w2.0", "2"))


def _decimal(value: float | None, digits: int = 3) -> str:
    """Suppress the leading zero of a decimal fraction in compact tables."""
    if value is None:
        return "--"
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("0.") else text.replace("-0.", "-.")


def _spread(centre: float, sd: float, digits: int = 3) -> str:
    """Format a mean and its standard deviation at the same precision."""
    return rf"${_decimal(centre, digits)}\pm{_decimal(sd, digits)}$"


def _training_row(method: str, stats: Record) -> str:
    """Report all-update and refresh-only acceptance alongside accuracy and time."""
    label = _METHODS[method.split("+")[0]]
    rate = count = "---"

    if "decisions" in stats:
        decisions = stats["decisions"]
        label += " with correction"

        rate = rf"{100 * decisions['acceptance']:.1f}\%"
        count = f"{decisions['at_refresh']}/{decisions['refreshes']}"

    accuracy = rf"${stats['accuracy']:.1f}\pm{stats['sd']:.1f}$"
    return row(label, accuracy, f"{stats['seconds']:.3f}", rate, count)


def _cost_row(method: str, stats: Record) -> str:
    """Distinguish absent reference solves from zero measured products per step."""
    label = _METHODS[method.split("+")[0]]
    if method in profiles_training.CORRECTED:
        label += " + correction"
    accuracy = _spread(stats["accuracy"], stats["sd"], 1)

    step = f"{stats['hvp_per_step']:.1f}" if stats["hvp_per_step"] else "0"
    solve = _decimal(stats["hvp_per_solve"], 1)
    stops = "--" if stats["stop_rate"] is None else f"{100 * stats['stop_rate']:.0f}"
    return row(label, accuracy, step, solve, stops, _decimal(stats["seconds"]))


def _rejections(label: str, decisions: Record) -> str:
    """List first failures and the two disjoint acceptance counts."""
    counts = [decisions["rejected"][name] for name in profiles_training.REJECTIONS]
    counts.extend([decisions["at_refresh"], decisions["between"]])
    return row(label, *(f"{count:,}" for count in counts))


def _change(value: float | None) -> str:
    """Show a model change to three significant figures, retaining trailing zeros."""
    if value is None:
        return "--"
    places = 2 - math.floor(math.log10(abs(value))) if value else 2
    return f"${_decimal(value, max(0, places))}$"


def _decomposition(stats: Record) -> list[str]:
    """Show undamped improvements and marginal medians among loss rejections."""
    count = f"{stats['lower_q']}/{stats['count']}"
    models = [_change(stats[k]) for k in ("delta_m", "delta_penalty", "delta_q")]
    return [count, *models, _decimal(stats["delta_loss"], 5)]


def _corrections(stats: Record) -> dict[str, str]:
    """Group the correction rows by base optimiser and then by training seed."""
    decisions, changes, ranks = [], [], []
    targets = ("ordered", "symmetric", "adjusted")

    for method in profiles_training.CORRECTED:
        label = _METHODS[method.split("+")[0]]
        arm = stats[method]
        decisions.append(_rejections(label, arm["decisions"]))

        for seed, correlations in arm["correlations"].items():
            name = seed.removeprefix("seed_")
            coeffs = [_decimal(correlations[k]) for k in targets]

            ranks.append(row(label, name, *coeffs))
            changes.append(row(label, name, *_decomposition(arm["rejections"][seed])))
            label = ""

        changes.append(row("", "All", *_decomposition(arm["rejections"]["all"])))

    return {"I.2": body(decisions), "I.3": body(changes), "I.4": body(ranks)}


def _training_tables(study: Record) -> dict[str, str]:
    """Use the same per-run summaries for the two training comparisons."""
    stats = profiles_training.training(study)
    tables = _corrections(stats)

    methods = profiles_training.COMPARISON
    tables["I.1"] = body(_training_row(m, stats[m]) for m in methods)
    tables["K.4"] = body(_cost_row(m, stats[m]) for m in profiles_training.METHODS)
    return tables


def _cifar_pair(study: Record, key: str, partition: str = "stage") -> Iterator[str]:
    """Pair the mean discarded fraction with its mean profile reference."""
    for arch in profiles.ARCHITECTURES:
        stats = profiles.profile(study[arch][key]["seeds"], partition)
        yield f"$({stats['phi']:.3f},{stats['sep']:.3f})$"


def _cifar(first: Record, final: Record) -> str:
    """Keep the 100-epoch trajectory separate from the final repartitioning study."""
    lines = []
    for key, name in zip(profiles.STAGES, ("Initial", "Middle", "Final"), strict=True):
        label = "100 epochs" if key == "init" else ""
        lines.append(row(label, f"{name}, stages", *_cifar_pair(first, key)))

    lines.append(r"\addlinespace")
    lines.append(row("300 epochs", "Final, stages", *_cifar_pair(final, "final")))
    layers = _cifar_pair(final, "final", "layer")
    lines.append(row("", "Final, layers and remaining parameters", *layers))
    return body(lines)


def _map_row(series: str, name: str, checkpoints: Record) -> str:
    """Show one size reference and the available within-seed checkpoint summaries."""
    cells = {k: profiles.profile(cell["seeds"]) for k, cell in checkpoints.items()}
    (null,) = {cell["null"] for cell in cells.values()}
    values = []

    for key in profiles.STAGES:
        if key not in cells:
            values.append("--")
            continue

        cell = cells[key]
        estimate = _spread(cell["phi"], cell["sd"])
        values.append(f"{estimate} ({_decimal(cell['sep'])})")

    return row(series, name, _decimal(null), *values)


def _decoders(root: Path) -> Iterator[str]:
    """Label fixed models by trainable parameter count or by their model identifier."""
    toys = read_study(root, "exp9")
    series = "Toy decoder"

    for key in ("tiny", "small", "base"):
        entry = toys[key]
        size = entry["n_params"]
        name = f"{size / 1e6:.1f}M" if size >= 1e6 else f"{size / 1e3:.0f}k"

        yield _map_row(series, name, {"init": entry})
        series = ""

    frozen = read_study(root, "exp9_a3_llm")
    series = "Frozen decoder"
    for model in ("Qwen/Qwen2.5-0.5B", "meta-llama/Llama-3.2-1B"):
        yield _map_row(series, model.split("/")[-1], {"init": frozen[model]})
        series = ""


def _architecture_map(root: Path, first: Record) -> Iterator[str]:
    """Compare image architectures, fresh heads and fixed decoders."""
    for arch, name in _ARCHITECTURES.items():
        yield _map_row("CIFAR-100" if arch == "resnet18" else "", name, first[arch])

    widths = read_study(root, "exp8_a1_width")
    series = "Width/depth"
    for key, width in _WIDTHS:
        yield _map_row(series, rf"ResNet-18, ${width}\times$", widths[key])
        series = ""

    yield _map_row("", "ResNet-34", widths["resnet34"])

    imagenet = read_study(root, "exp8_a1_imagenet32")
    for arch, name in _ARCHITECTURES.items():
        label = "ImageNet-32" if arch == "resnet18" else ""
        yield _map_row(label, name, imagenet[arch])

    cars = read_study(root, "exp8_a2")
    yield _map_row("Cars, fresh head", "ResNet-50", cars["resnet50"])
    yield from _decoders(root)


def _schedule(study: Record) -> Iterator[str]:
    """Report checkpoint accuracy and the two paired estimates by epoch."""
    for epoch, checkpoint in profiles.trajectory(study).items():
        accuracy = [_decimal(x) for x in checkpoint["accuracy"]]
        estimates = [_spread(*checkpoint[key]) for key in ("resnet", "plain", "delta")]
        yield row(epoch, *accuracy, *estimates)


def _interval(cell: Record, partition: str) -> str:
    """Display the pooled scale with its simultaneous interval."""
    estimate = cell["partitions"][partition]["S"]["estimate"]
    lower, upper = cell["screen_95"][f"S_{partition}"]
    return f"{_decimal(estimate, 4)} [{_decimal(lower, 4)},{_decimal(upper, 4)}]"


def _crossings(result: Record) -> Iterator[str]:
    """Show crossings classified from the unrounded simultaneous intervals."""
    for cell in result["cells"]:
        name = _ARCHITECTURES[cell["model"]].removesuffix("-18")
        batch = cell["batch"].removeprefix("B")

        bounds = [_interval(cell, part) for part in ("stage", "layer")]
        yield row(name, cell["seed"], batch, *bounds, _VERDICT[cell["crossing"]])


def tables(root: Path) -> dict[str, str]:
    """Build the training, curvature and partition tables from measurement records."""
    result = _training_tables(read_study(root, "exp7"))
    first = read_study(root, "exp8")
    result["main.2"] = _cifar(first, read_study(root, "exp8_a1_long_gran_m3000"))

    result["J.1"] = body(_architecture_map(root, first))
    result["J.2"] = body(_schedule(read_study(root, "exp8_a1_long")))
    result["J.3"] = body(_crossings(crossing(root)))
    return result


def summary(root: Path) -> Record:
    """Return unrounded training diagnostics and structural comparisons."""
    stats = profiles.structural_summary(root)
    stats["training"] = profiles_training.training(read_study(root, "exp7"))
    stats["crossing"] = crossing(root)
    return stats
