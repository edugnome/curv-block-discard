"""Recalculate the article tables, inspect a checkpoint or run a new experiment."""

from __future__ import annotations

import argparse
import json
import sys

# isort: split

from importlib import import_module
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from .records.article import State, mass_states, paired_states
from .records.integrity import verify_inputs
from .records.verification import verify

PROGRAM = "off-block-hessian"

TRAINING = {
    "compare": ("training_comparison", "compare optimisers on Stanford Cars"),
    "profiles": ("block_profiles", "measure Hessian blocks during training"),
    "validity": ("step_validity", "compare loss and model along a training step"),
}

PROBES = {
    "conditioning": ("conditioning", "estimate spectra and condition numbers"),
    "decoders": ("decoder_profiles", "measure block profiles of frozen decoders"),
}

MEASURE = {
    "directions": ("experiments.direction.cli", "capture and evaluate K-FAC states"),
    "sensitivity": ("experiments.direction.sensitivity", "rebuild the subspace"),
    "mass": ("experiments.direction.selection", "select block pairs by mass"),
}

DIAGNOSTICS = {
    "basis": ("basis_replay", "re-evaluate fixed correction lengths"),
    "pilot": ("experiments.pilot", "evaluate endpoint gradients and residuals"),
    "geometry": ("records.factors", "check the geometry of saved factors"),
}

CROSSING = {
    "measure": ("experiments.crossing.measure", "evaluate both partitions"),
    "analyse": ("experiments.crossing.analysis", "calculate simultaneous intervals"),
    "verify": ("experiments.crossing.verify", "check measurements and input identity"),
}

ANALYSIS = {
    "matrix": ("analysis.direction_matrix", "summarise the four configurations"),
    "pairs": ("analysis.direction_pair_report", "compare pair-selection rules"),
    "merge": ("experiments.merge_results", "combine runs from separate files"),
}


PILOT_EXPORTS = {
    "endpoints": ("reporting.causal_pilot", "collect the endpoint measurements"),
    "ablation": ("reporting.residual_ablation", "collect the residual comparisons"),
}


def _study(name: str, action: str) -> argparse.ArgumentParser:
    """Define a command that reads the article data from a supplied directory."""
    parser = argparse.ArgumentParser(prog=f"{PROGRAM} {name}", description=action)
    hint = "source directory containing data/"
    parser.add_argument("--root", type=Path, default=Path.cwd(), help=hint)

    return parser


def _example(root: Path, key: State, draw: str) -> dict[str, Any]:
    """Return the unrounded losses for one construction before acceptance."""
    if draw == "M":
        entry = mass_states(root).get(key)
    else:
        entry = paired_states(root, draw).get(key)

    if entry is None:
        raise ValueError(f"No {draw} measurement for {key}")
    state = entry if draw == "M" else entry["a"]
    result = dict(key=key, draw=draw, A=state["reads"][0], scales=state["scales"])

    if "b" in entry:
        batches = entry["b"]["reads"]
        result["B"] = {name: values[0] for name, values in batches.items()}
    return result


def _inspect(args: list[str]) -> None:
    """Print per-batch cross-entropies for one checkpoint."""
    parser = _study("inspect", "Read proposal losses before acceptance.")

    parser.add_argument("configuration", help="e.g. resnet18-cub")
    parser.add_argument("seed", type=int)
    parser.add_argument("step", type=int)
    parser.add_argument("--draw", choices=["P", "S", "M"], default="P")

    opts = parser.parse_args(args)
    verify_inputs(opts.root)
    key = opts.configuration, opts.seed, opts.step
    print(json.dumps(_example(opts.root, key, opts.draw), indent=2))


def _verify(args: list[str]) -> None:
    """Check the bundled data and print the observation counts."""
    parser = _study(
        "verify-data", "Verify checksums, input identity, and proposal decisions."
    )

    opts = parser.parse_args(args)
    print(json.dumps(verify(opts.root), indent=2))


def _reproduce(args: list[str]) -> None:
    """Recalculate the article, with optional PDF rendering."""
    parser = _study("reproduce", "Recalculate results from the bundled measurements.")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--tables-only", action="store_true", help="skip PDF rendering")
    opts = parser.parse_args(args)

    from .reporting.article import reproduce

    reproduce(opts.root, opts.output, tables_only=opts.tables_only)
    print(f"Tables and figure data: {opts.output}")


def _export(args: list[str]) -> None:
    """Write observation tables separately from the typeset article."""
    parser = _study("export", "Write observation tables for further analysis.")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--paired", action="store_true", help="export paired sensitivity tables")
    opts = parser.parse_args(args)

    if opts.paired:
        from .reporting.sensitivity import export as paired_export

        paired_export(opts.root, opts.output)
        print(f"Paired comparisons: {opts.output}")
        return

    from .reporting.article import export

    export(opts.root, opts.output)
    print(f"Observations: {opts.output}")


def _dispatch(module: str, argv: list[str]) -> int:
    """Load only the selected measurement or analysis driver."""
    driver = import_module("." + module, __package__)
    previous = sys.argv
    sys.argv = argv

    try:
        return driver.main() or 0
    finally:
        sys.argv = previous


def _run_spec(name: str, module: str, argv: list[str], help_text: str) -> int:
    """Parse the full command and validate GPU visibility before loading a driver."""
    from .experiments import arguments, cli

    parser = argparse.ArgumentParser(prog=name, description=help_text)
    getattr(arguments, module)(parser)
    opts = parser.parse_args(argv)

    if getattr(opts, "gpu", None) is not None:
        cli.select_visible_gpu(opts.gpu)
    driver = import_module(".experiments." + module, __package__)

    if module == "basis_replay":
        driver.run(opts)
    else:
        cli.arm_hang_watchdog(opts.hang_watchdog)
        cli.run_experiment(driver.SPEC, opts)

    return 0


def _data(argv: list[str]) -> None:
    """Dispatch to the portable reader for individual checkpoint archives."""
    _dispatch("experiments.checkpoint_data", [f"{PROGRAM} data", *argv])


READERS = {
    "data": (_data, "inspect, verify or evaluate a single checkpoint"),
    "inspect": (_inspect, "show measurements for one network and step"),
    "verify-data": (_verify, "verify the bundled observations"),
}

REPORTS = {
    "reproduce": (_reproduce, "recalculate tables and figures"),
    "export": (_export, "write observation tables"),
}

GROUPS = {
    "train": (TRAINING, "train networks and measure their trajectories"),
    "measure": (MEASURE | PROBES | DIAGNOSTICS, "evaluate blocks and corrections"),
}

REGENERATE = {
    "batches": ("experiments.regenerate_batches", "recreate A and all four B batches"),
    "trajectory": ("experiments.regenerate_trajectory", "rebuild one training run"),
    "compare": ("experiments.compare_tensors", "compare regenerated tensors"),

    "corrections": ("experiments.reduce_checkpoint", "rebuild the four vectors"),
    "tensors": ("experiments.auxiliary_tensors", "compare pilot or CIFAR tensors"),
}

REGENERATE.update(
    auxiliary=("experiments.regenerate_auxiliary", "repeat the pilot or CIFAR profiles"),
    pack=("records.pack_checkpoint", "pack one reconstructed checkpoint"),
    reduced=("experiments.reduce_checkpoint", "recover the signed reduced systems"),
)


STUDIES = {
    "regenerate": (REGENERATE, "regenerate the underlying tensors"),
    "crossing": (CROSSING, "compare two partitions at fixed weights"),
    "analyse": (ANALYSIS | PILOT_EXPORTS, "analyse separately recorded experiments"),
}


def _command(prog: str, choices: dict, args: list[str]) -> str:
    """Resolve the command from the registry before loading its implementation."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for key, (_, description) in choices.items():
        commands.add_parser(key, help=description)

    return parser.parse_args(args[:1]).command


def main(argv: list[str] | None = None) -> int:
    """Dispatch a command and distinguish invalid inputs from successful results."""
    args = list(sys.argv[1:] if argv is None else argv)
    readers = READERS | REPORTS
    groups = GROUPS | STUDIES
    name = _command(PROGRAM, dict(readers) | groups, args)

    try:
        if name in readers:
            readers[name][0](args[1:])
            return 0

        group = groups[name][0]
        key = _command(f"{PROGRAM} {name}", group, args[1:])
        module = group[key][0]
        prog = f"{PROGRAM} {name} {key}"

        if name == "regenerate" and key == "corrections":
            from .experiments.reduce_checkpoint import corrections

            corrections(args[2:])
            return 0

        if name == "train" or key in PROBES or key == "basis":
            return _run_spec(prog, module, args[2:], group[key][1])
        return _dispatch(module, [prog, *args[2:]])

    except (ValueError, KeyError, OSError, BadZipFile, ImportError, RuntimeError) as exc:
        print(f"{PROGRAM}: {exc}", file=sys.stderr)
        return 1
