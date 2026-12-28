"""Capture K-FAC states and compare corrections on the saved minibatches.

Use cached Cars data and weights for capture. Give each run a new output
path. Reuse the first probe's thresholds.json for subsequent probes.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any


def _ablation_commands(parser: argparse.ArgumentParser) -> None:
    """Define the checks, calibration and measurements for the residual comparison."""
    phases = parser.add_subparsers(dest="phase", required=True)
    register = phases.add_parser("register", help="record sources and capture hashes")
    register.add_argument("--capture-root", type=Path, required=True)

    inventory = phases.add_parser(
        "inventory", help="check file hashes on disk"
    )
    inventory.add_argument("--capture-root", type=Path, required=True)
    inventory.add_argument("--registration", type=Path, required=True)

    preflight = phases.add_parser("preflight", help="check each state on the CPU")
    preflight.add_argument("--registration", type=Path, required=True)
    freeze = phases.add_parser("freeze", help="register the calibration thresholds")
    freeze.add_argument("--smoke-registration", type=Path, required=True)
    freeze.add_argument("--thresholds", type=Path, required=True)

    for phase in ("smoke", "final"):
        measure = phases.add_parser(phase, help=f"run the {phase} measurement")
        measure.add_argument("--capture", type=Path, required=True)
        measure.add_argument("--registration", type=Path, required=True)
        measure.add_argument("--device", default="cuda:0")

    phases.choices["final"].add_argument("--thresholds", type=Path, required=True)

    protected = "exclude this data directory from output paths"
    for command in phases.choices.values():
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--protected-root", type=Path, help=protected)


def build_parser() -> argparse.ArgumentParser:
    """Parse pilot commands before loading training and tensor libraries."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capture = commands.add_parser(
        "capture", help="take plain K-FAC steps with cached inputs"
    )
    capture.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])

    steps = [20, 60, 200, 600]
    indices = "zero-based pre-update indices"
    capture.add_argument("--steps", type=int, nargs="+", default=steps, help=indices)

    capture.add_argument("--device", default="cuda:0")
    capture.add_argument("--num-workers", type=int, default=2)
    capture.add_argument("--cars-root", type=Path, required=True)
    weights = "directory containing hub/checkpoints/resnet50-11ad3fa6.pth"
    capture.add_argument("--torch-home", type=Path, required=True, help=weights)

    probe = commands.add_parser(
        "probe", help="measure corrections and branch effects on one state"
    )
    probe.add_argument("--device", default="cuda:0")

    budget = "stop at a measurement boundary after this many minutes"
    probe.add_argument("--max-minutes", type=float, default=30, help=budget)
    probe.add_argument(
        "--thresholds", type=Path, help="thresholds.json from the first probe"
    )

    reference = commands.add_parser(
        "reference", help="check the saved loss and gradient only"
    )
    reference.add_argument("--device", default="cpu")

    for command in (probe, reference):
        command.add_argument("--capture", type=Path, required=True)

    summary = commands.add_parser("summarize", help="include failed and missing states")
    summary.add_argument("--input-root", type=Path, required=True)

    for command in (capture, probe, reference, summary):
        command.add_argument(
            "--output", type=Path, required=True, help="new output path"
        )

    ablation = commands.add_parser(
        "residual-ablation", help="compare residual components on saved states"
    )
    _ablation_commands(ablation)
    return parser


def _write_report(output: Path, result: dict[str, Any]) -> None:
    """Create a strict JSON report and raise an error if the destination exists."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _ablation(args: argparse.Namespace) -> int:
    """Check input identity and output paths before running the selected phase."""
    import torch

    from . import causal_diagnostics as cd
    from . import residual_ablation as ablation

    output, protected = args.output, args.protected_root
    if args.phase == "register":
        ablation.guard_output(output, [args.capture_root], protected_root=protected)
        source = cd.source_hashes()["sha256"]

        listed = ablation.inventory(
            args.capture_root, ablation.registration_template(source)
        )

        if listed["valid_bytes"] != listed["expected"]:
            raise cd.InvalidProbe("capture inventory incomplete; registration refused")
        registered = ablation.registration_template(source, listed["entries"])
        _write_report(output, registered)

    elif args.phase == "freeze":
        ablation.freeze_final_registration(
            args.smoke_registration, args.thresholds, output, protected_root=protected
        )

    elif args.phase == "preflight":
        registration = json.loads(args.registration.read_text())
        paths = [Path(row["capture_path"]) for row in registration["capture_roster"]]

        ablation.guard_output(
            output, [*paths, args.registration], protected_root=protected
        )

        result = ablation.load_preflight(args.registration)
        _write_report(output, result)
        if result["status"] != "complete":
            return 1

    elif args.phase == "inventory":
        paths = [args.capture_root, args.registration]
        ablation.guard_output(output, paths, protected_root=protected)
        registration = json.loads(args.registration.read_text())

        if not ablation.validate_registration(
            registration, cd.source_hashes()["sha256"]
        ):
            raise cd.InvalidProbe("inventory registration/source mismatch")

        result = ablation.inventory(args.capture_root, registration)
        _write_report(output, result)

        if result["valid_bytes"] != result["expected"]:
            return 1

    else:
        options = dict(device=torch.device(args.device), phase=args.phase)
        options.update(
            thresholds=getattr(args, "thresholds", None), protected_root=protected
        )

        ablation.measure_capture(args.capture, output, args.registration, **options)

    return 0


def main(argv: list[str] | None = None) -> int:
    """Return 1 on failure and 3 when a probe exhausts its time budget."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    import torch

    from . import causal_diagnostics as cd

    try:
        if args.command == "capture":
            inputs = dict(cars_root=args.cars_root, torch_home=args.torch_home)
            inputs.update(seeds=args.seeds, steps=args.steps)
            inputs["num_workers"] = args.num_workers

            cd.capture_pilot(args.output, device=torch.device(args.device), **inputs)

        elif args.command == "probe":
            options = dict(max_minutes=args.max_minutes, thresholds=args.thresholds)
            cd.probe_capture(
                args.capture, args.output, device=torch.device(args.device), **options
            )

        elif args.command == "reference":
            cd.reference_capture(
                args.capture, args.output, device=torch.device(args.device)
            )

        elif args.command == "residual-ablation":
            if _ablation(args) != 0:
                return 1

        else:
            from .residual_ablation import reject_legacy_summary

            reject_legacy_summary(args.input_root)
            _write_report(args.output, cd.summarize(args.input_root))

    except cd.BudgetExceeded as error:
        logging.error("Budget exhausted; partial results retained: %s", error)
        return 3

    except Exception:
        logging.exception("Pilot failed; check the output directory for status.json")
        return 1

    logging.info("%s complete: %s", args.command, args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
