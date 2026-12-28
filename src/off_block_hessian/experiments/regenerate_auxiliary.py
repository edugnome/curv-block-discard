"""Recreate the pilot tensors or both CIFAR-100 checkpoint series from local inputs.

Preview the commands as JSON, or pass --execute to run them in order using the
installed measurement package. Use a new directory for each attempt. A failed
stage stops the series and leaves the completed stages available for inspection.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess

# isort: split

import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

from off_block_hessian.records.integrity import checksum
from off_block_hessian.records.residual_candidates import SEEDS, STEPS

from .config import ORIGINAL_DIRECTION

_CALIBRATION = (42, 60)
_PILOT = ("measure", "pilot")
_ABLATION = (*_PILOT, "residual-ablation")


@dataclass
class _Job:
    """One independent process and any capture files to retain by hard link afterwards."""

    argv: list[str]
    hardlinks: dict[str, str] = field(default_factory=dict)

    def run(self) -> None:
        """Stop on any non-zero exit, including an exhausted probe budget."""
        env = dict(os.environ, OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS="0")
        result = subprocess.run(self.argv, env=env)
        if result.returncode:
            raise SystemExit(result.returncode)

        for source, target in self.hardlinks.items():
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.hardlink_to(source)


def _job(*args: object) -> _Job:
    """Run the installed package in isolated mode with the current interpreter."""
    return _Job([sys.executable, "-I", "-m", "off_block_hessian", *map(str, args)])


def _cifar(args: argparse.Namespace) -> Iterator[_Job]:
    """Keep the two training schedules separate, including their initial weights."""
    for seed in SEEDS:
        yield from _schedules(args, seed)


def _schedules(args: argparse.Namespace, seed: int) -> Iterator[_Job]:
    """Use a fresh process for each schedule and the two workers of the CIFAR loader."""
    common: tuple[object, ...] = ("train", "profiles", "--profile", "a1", "--dataset", "cifar100")
    common += ("--archs", "resnet18", "plain_resnet18", "--seeds", seed)
    common += ("--data-root", args.data_root, "--device", args.device)

    common += ("--batch-size", 128, "--num-workers", 2, "--hessian-batch-size", 32)
    common += ("--with-rank1", "--save-checkpoints")

    yield _job(
        *common, "--epochs", 300, "--n-probes", 100, "--probe-sweep", 30, 100, 300,
        "--checkpoint-epochs", *range(0, 301, 25),
        "--output-dir", args.output / "epochs_300" / f"seed_{seed}",
    )

    yield _job(
        *common, "--epochs", 100, "--n-probes", 30, "--probe-sweep", 10, 30, 100,
        "--checkpoint-epochs", "init", "mid", "final", "--granularity", "block", "layer",
        "--output-dir", args.output / "epochs_100" / f"seed_{seed}",
    )


def _state(seed: int, step: int) -> Path:
    """Locate a pre-update state within the common capture roster."""
    return Path(f"seed_{seed}") / f"step_{step:06d}"


def _capture(args: argparse.Namespace, seed: int, roster: Path) -> _Job:
    """Train through step 600 but retain only the study states for registration."""
    run = args.output / "trajectories" / str(seed)

    job = _job(
        *_PILOT, "capture", "--seeds", seed, "--steps", *STEPS, 600, "--num-workers", 2,
        "--cars-root", args.data_root, "--torch-home", args.torch_home,
        "--device", args.device, "--output", run,
    )

    # Each seed needs its own fresh run directory. The inventory reads one tree.
    for step in STEPS:
        for name in ("state.pt", "manifest.json", "status.json"):
            relative = _state(seed, step) / name
            job.hardlinks[str(run / relative)] = str(roster / relative)
    return job


def _probes(args: argparse.Namespace, roster: Path) -> Iterator[_Job]:
    """Calibrate once, then save endpoint decisions, jets and branches for each state."""
    probe = (*_PILOT, "probe", "--device", args.device, "--max-minutes", args.max_minutes)

    thresholds = args.endpoint_thresholds
    if thresholds is None:
        smoke = args.output / "calibration" / "endpoints"
        yield _job(*probe, "--capture", roster / _state(*_CALIBRATION), "--output", smoke)
        thresholds = smoke / "thresholds.json"

    for seed, step in product(SEEDS, STEPS):
        output = args.output / "diagnostics" / f"seed_{seed}_step_{step:06d}"

        yield _job(
            *probe, "--capture", roster / _state(seed, step),
            "--thresholds", thresholds, "--output", output,
        )


def _ablation(args: argparse.Namespace, roster: Path) -> Iterator[_Job]:
    """Bind both residual draws to a separate calibration and remeasure every state."""
    root = args.output / "retained" / "residual_ablation_v2"

    registration = root / "smoke_registration.json"
    smoke = root / "smoke"
    thresholds = smoke / "thresholds.json"
    final = root / "final_registration.json"

    inputs = ("--capture-root", roster)
    registered = ("--registration", registration)
    yield _job(*_ABLATION, "register", *inputs, "--output", registration)
    yield _job(*_ABLATION, "inventory", *inputs, *registered, "--output", root / "inventory.json")
    yield _job(*_ABLATION, "preflight", *registered, "--output", root / "preflight.json")

    yield _job(
        *_ABLATION, "smoke", *registered, "--capture", roster / _state(*_CALIBRATION),
        "--device", args.device, "--output", smoke,
    )

    yield _job(
        *_ABLATION, "freeze", "--smoke-registration", registration,
        "--thresholds", thresholds, "--output", final,
    )

    for seed, step in product(SEEDS, STEPS):
        output = root / "final" / f"seed_{seed}_step_{step:06d}"

        yield _job(
            *_ABLATION, "final", "--registration", final, "--thresholds", thresholds,
            "--capture", roster / _state(seed, step), "--device", args.device, "--output", output,
        )


def _pilot(args: argparse.Namespace) -> Iterator[_Job]:
    """Share the same captured bytes between endpoint and residual measurements."""
    roster = args.output / "retained" / "pilot"
    for seed in SEEDS:
        yield _capture(args, seed, roster)

    yield from _probes(args, roster)
    yield from _ablation(args, roster)


def _parser() -> argparse.ArgumentParser:
    """Explain the local mirrors required for the selected series."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="series", required=True)

    cifar = commands.add_parser(
        "cifar", help="train both CIFAR-100 series and save weights",
        description="Save the two schedules under epochs_300/ and epochs_100/. The a1 "
        "profile uses the original CIFAR loader with two workers.",
    )

    pilot = commands.add_parser(
        "pilot", help="capture and probe ResNet-50 on Stanford Cars",
        description="Keep all four steps in trajectories/. Hard-link the three study "
        "states per seed under retained/pilot/ for both sets of measurements.",
    )

    cifar.add_argument(
        "--data-root", type=Path, required=True, help="directory containing cifar-100-python/",
    )

    pilot.add_argument(
        "--data-root", "--cars-root", type=Path, required=True,
        help="Stanford Cars mirror containing car_devkit/devkit/ and cars_train/cars_train/",
    )

    pilot.add_argument(
        "--torch-home", type=Path, required=True,
        help="directory containing hub/checkpoints/resnet50-11ad3fa6.pth",
    )

    pilot.add_argument(
        "--max-minutes", type=float, default=30, help="budget per endpoint probe (default: 30)",
    )

    pilot.add_argument(
        "--endpoint-thresholds", type=Path,
        help="use a previously calibrated endpoint threshold file",
    )

    for command in (pilot, cifar):
        command.add_argument("--output", type=Path, required=True, help="new absolute directory")
        command.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0)")
        command.add_argument("--execute", action="store_true", help="execute the listed jobs (default: preview the commands)")
    return parser


def _check_thresholds(path: Path) -> None:
    """Reject incompatible frozen settings before the first training job."""
    from .capture import DEFAULT_TOLERANCES

    if not path.is_file():
        raise ValueError(f"Expected a calibration file: {path}")
    fixed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fixed, dict) or fixed.get("tolerances") != asdict(DEFAULT_TOLERANCES):
        raise ValueError("Incompatible endpoint calibration")

    floor = fixed.get("gain_floor")
    if isinstance(floor, bool) or not isinstance(floor, (int, float)):
        raise ValueError("Expected a numeric gain floor")
    if not math.isfinite(floor) or floor < DEFAULT_TOLERANCES.gain_floor:
        raise ValueError("Invalid calibrated gain floor")


def _validate(args: argparse.Namespace) -> None:
    """Protect mirrors and previous runs, even through symbolic links."""
    from .direction.cli import guard_run

    if not args.output.is_absolute():
        raise ValueError("--output must be an absolute path")
    if args.output.is_symlink() or args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")

    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    inputs = [args.data_root]

    if args.series == "pilot":
        if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
            raise ValueError("--max-minutes must be finite and positive")
        args.torch_home = args.torch_home.resolve()
        inputs.append(args.torch_home)

        if args.endpoint_thresholds is not None:
            args.endpoint_thresholds = args.endpoint_thresholds.resolve(strict=args.execute)
            guard_run(args.endpoint_thresholds, args.output)
            if args.execute:
                _check_thresholds(args.endpoint_thresholds)

    guard_run(None, args.output, *inputs)
    if not args.execute:
        return

    for root in inputs:
        if not root.is_dir():
            raise NotADirectoryError(f"Missing local input directory: {root}")

    if args.series == "pilot":
        weights = args.torch_home / "hub" / "checkpoints" / ORIGINAL_DIRECTION.checkpoint
        if checksum(weights) != ORIGINAL_DIRECTION.weight_sha256:
            raise ValueError(f"Unexpected ResNet-50 weights: {weights}")


def main(argv: list[str] | None = None) -> None:
    """Preview the ordered jobs or reserve a fresh directory before executing them."""
    args = _parser().parse_args(argv)
    _validate(args)
    jobs = _pilot(args) if args.series == "pilot" else _cifar(args)

    if not args.execute:
        print(json.dumps([asdict(job) for job in jobs], indent=2))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        job.run()
