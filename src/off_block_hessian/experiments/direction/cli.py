"""Measure direction corrections or report on an existing scalar run."""

from __future__ import annotations

import argparse
import fcntl
import os
from collections.abc import Sequence
from pathlib import Path

from off_block_hessian.analysis.directions import SEEDS, STEPS
from off_block_hessian.experiments.config import DIRECTION_PROFILES, ORIGINAL_DIRECTION

from . import require
from .records import REGISTRATION_SCHEMA, Run, atomic_json, read
from .snapshot import PACKAGE


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse one action, keeping measurement inputs separate from report inputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile", choices=tuple(DIRECTION_PROFILES), default=ORIGINAL_DIRECTION.name
    )

    p.add_argument(
        "--run", type=Path, required=True, help="Measurement or existing run directory"
    )
    p.add_argument("--device", default="cuda:0", choices=("cuda:0",))

    commands = p.add_subparsers(dest="cmd", required=True)

    inv = commands.add_parser(
        "inventory", help="Register local training images and cached weights"
    )
    inv.add_argument("--data-root", type=Path, required=True)
    inv.add_argument("--torch-home", type=Path, required=True)

    output = commands.add_parser(
        "report", help="Read verified scalar results on the CPU"
    )
    output.add_argument("--out", type=Path, required=True)

    output.add_argument(
        "--figures", action="store_true", help="Also render the two diagnostic plots"
    )

    replay = commands.add_parser(
        "replay-if-available", help="Repeat the saved pilot comparisons on A"
    )

    replay.add_argument("--retained-root", type=Path, required=True)
    replay.add_argument("--anchors", type=Path, required=True)
    replay.add_argument("--tensor-checksums", type=Path, required=True)

    commands.add_parser(
        "freeze", help="Record the verified smoke inputs and installed sources"
    )

    commands.add_parser(
        "verify", help="Check the measurement receipts and saved factors"
    )
    for name in ("capture", "smoke", "measure"):
        sub = commands.add_parser(name)

        seeds = (9001,) if name == "smoke" else SEEDS
        sub.add_argument("--seed", type=int, required=True, choices=seeds)

        if name == "measure":
            sub.add_argument("--phase", required=True, choices=("A", "B"))
        else:
            sub.add_argument("--steps", type=int, nargs="+", required=True)

    args = p.parse_args(argv)
    if hasattr(args, "steps"):
        expected = STEPS[:2] if args.seed == 9001 else STEPS

        require(
            tuple(args.steps) == expected,
            f"Expected steps {expected} for seed {args.seed}",
        )

    return args


def execute(job: Run, args: argparse.Namespace) -> None:
    """Run one live action after the caller has checked its output location."""
    if args.cmd == "inventory":
        job.inventory(args.data_root, args.torch_home)
    elif args.cmd == "replay-if-available":
        from .replay import replay

        require(not job.extension, "Pilot replay needs the ResNet-50 Cars profile")
        job.check_registration()
        replay(job, args.retained_root, args.anchors, args.tensor_checksums)
    else:
        from .series import stage

        stage(job, args)


def guard_run(source: Path | None, root: Path, *extra: Path) -> None:
    """Reject output overlap with inputs or installed Python sources."""
    inputs = [PACKAGE, *extra]
    if source is not None:
        inputs.append(source)

    checkout = PACKAGE.parents[1]
    if (checkout / "pyproject.toml").is_file() and PACKAGE.parent.name == "src":
        inputs.extend(
            checkout / k for k in ("src", "tests", "data", "tools", ".venv", ".git")
        )

    target = root.resolve()
    for path in inputs:
        base = path.resolve()
        if target.is_relative_to(base) or base.is_relative_to(target):
            raise ValueError(f"Output {target} overlaps protected input {base}")


def _inputs(args: argparse.Namespace, root: Path) -> list[Path]:
    """Collect explicit input paths and any paths in an existing local registration."""

    data_paths = ("data_root", "torch_home")
    replay_paths = ("retained_root", "anchors", "tensor_checksums")
    inputs = [
        getattr(args, key) for key in data_paths + replay_paths if hasattr(args, key)
    ]

    local = root / "local.json"
    if local.is_file():
        paths = read(local)
        inputs.extend(root / paths[k] for k in ("data_root", "torch") if k in paths)

    return inputs


def main() -> None:
    """Dispatch the direction command using arguments from `sys.argv`."""
    args = parse()
    root = args.run.resolve()
    profile = DIRECTION_PROFILES[args.profile]

    if args.cmd == "report":
        from .report import report

        report(root, args.out.resolve(), profile.name, figures=args.figures)
        return

    inventory = root / "inventory.json"

    historical = (
        inventory.is_file()
        and read(inventory).get("registration_schema") != REGISTRATION_SCHEMA
    )

    if historical:
        if args.cmd == "verify":
            from off_block_hessian.analysis.direction_matrix import checked_cell

            checked_cell(root, profile.name)
            return

        raise ValueError("Historical runs are read-only; register a new run directory")

    guard_run(None, root, *_inputs(args, root))
    if args.cmd in ("capture", "smoke", "measure", "verify"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")

        require(
            bool(visible) and visible != "-1" and "," not in visible,
            "Set CUDA_VISIBLE_DEVICES to one allocated device before launch",
        )

    import torch

    job = Run(None, root, torch.device(args.device), profile)
    root.mkdir(parents=True, exist_ok=True)

    with (root / "series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _execute_recorded(job, args)


def _execute_recorded(job: Run, args: argparse.Namespace) -> None:
    """Log a failed attempt separately from the committed phase receipts."""
    import time

    try:
        execute(job, args)
    except Exception as exc:
        seed = getattr(args, "seed", None)
        phase = getattr(args, "phase", None)

        status = dict(status="INCOMPLETE", cmd=args.cmd, seed=seed, phase=phase)
        status.update(error=type(exc).__name__, reason=str(exc)[:1000])
        atomic_json(job.run / "attempts" / f"{time.time_ns()}.json", status)
        raise


if __name__ == "__main__":
    main()
