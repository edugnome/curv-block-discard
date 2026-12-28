"""Shared options and dispatch for training and curvature experiments."""

from __future__ import annotations

import logging
import os
import sys

# isort: split

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, TextIO

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable
    from pathlib import Path

    import torch
    from _typeshed import DataclassInstance

logger = logging.getLogger(__name__)


def add_device_args(parser: argparse.ArgumentParser) -> None:
    """Register the common device, data and output options."""
    from pathlib import Path

    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device (default: CUDA if available, else CPU)",
    )

    parser.add_argument(
        "--gpu", type=int, default=None, metavar="ID",
        help="physical CUDA GPU index within CUDA_VISIBLE_DEVICES; overrides --device",
    )

    parser.add_argument("--output-dir", help="directory for results and plots")

    parser.add_argument(
        "--data-root", type=Path, default=None,
        help="local directory containing the extracted CIFAR dataset",
    )

    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="allow downloads for this run; OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS=1 also enables them",
    )

    parser.add_argument(
        "--hang-watchdog", type=float, default=None, metavar="SECONDS",
        help="dump every thread's stack to stderr at this interval",
    )


def resolve_device(args: argparse.Namespace) -> torch.device:
    """Resolve the Torch device, narrowing any existing GPU selection.

    ``--gpu`` selects a physical index within the existing visibility mask.
    """
    if args.gpu is not None:
        select_visible_gpu(args.gpu)

    import torch

    requested = "cuda" if args.gpu is not None else args.device
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)

    if device.type == "cuda" and torch.cuda.is_available():
        _log_cuda_device(device)
    return device


def select_visible_gpu(gpu: int) -> None:
    """Select the requested GPU and reject it if the caller’s mask excludes it."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")

    if visible is not None and str(gpu) not in {entry.strip() for entry in visible.split(",")}:
        request = f"--gpu {gpu} is not among CUDA_VISIBLE_DEVICES={visible!r}"
        hint = "pass a visible id, or drop --gpu (the caller already picked the GPU)"
        raise SystemExit(f"{request}: {hint}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def _log_cuda_device(device: torch.device) -> None:
    """Report the selected CUDA device and free memory in GiB."""
    import torch

    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")

    logger.info(
        "CUDA_VISIBLE_DEVICES=%s -> %s (uuid %s), %.1f of %.1f GiB free",
        visible, props.name, props.uuid, free / 2**30, total / 2**30,
    )


def arm_hang_watchdog(seconds: float | None, *, file: TextIO = sys.stderr) -> None:
    """Schedule periodic stack dumps, even when the main thread is blocked."""
    if seconds is None:
        return
    if seconds <= 0:
        raise SystemExit("--hang-watchdog needs a positive number of seconds")

    import faulthandler

    faulthandler.dump_traceback_later(seconds, repeat=True, file=file)


def override[T: "DataclassInstance"](base: T, **fields: Any) -> T:
    """Apply explicit CLI overrides and keep the original values of unset fields."""
    return replace(base, **{k: v for k, v in fields.items() if v is not None})


def _stringify_json_keys(obj: Any) -> Any:
    """Convert mapping keys to strings throughout the result tree."""
    if isinstance(obj, dict):
        return {str(k): _stringify_json_keys(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_stringify_json_keys(x) for x in obj]
    return obj


def save_results(results: Any, out_dir: Path) -> None:
    """Write the result bundle as JSON in the output directory."""
    import json

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.json").open("x") as stream:
        json.dump(_stringify_json_keys(results), stream, indent=2)

    logger.info("Results saved to %s/results.json", out_dir)


class _Runner(Protocol):
    """An experiment prepared for execution on the selected device."""

    def run(self) -> Any:
        """Return the experiment's JSON-compatible results."""
        ...


@dataclass(frozen=True)
class Experiment:
    """Tie a training configuration to its runner and default output location."""

    name: str
    build_config: Callable[[argparse.Namespace], Any]
    run: Callable[[Any, torch.device], _Runner]

    default_output_dir: Callable[[argparse.Namespace], str]
    plots: Callable[[Any, argparse.Namespace, Path], None] | None = None


def _restore_variable(name: str, value: str | None) -> None:
    """Distinguish a previously absent variable from an explicitly empty one."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


@contextmanager
def data_access(args: argparse.Namespace) -> Iterator[None]:
    """Scope download permission and local dataset overrides to this invocation."""
    overrides = {}

    if getattr(args, "allow_downloads", False):
        overrides["OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS"] = "1"
    if getattr(args, "data_root", None) is not None:
        overrides["OFF_BLOCK_HESSIAN_DATA_ROOT"] = str(args.data_root.resolve())

    original = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield

    finally:
        for key, value in original.items():
            _restore_variable(key, value)


def run_experiment(spec: Experiment, args: argparse.Namespace) -> None:
    """Reserve a new run directory before creating checkpoints or collecting data."""
    from pathlib import Path

    out_dir = Path(args.output_dir or spec.default_output_dir(args))
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"Choose a new run directory: {out_dir}")

    with data_access(args):
        device = resolve_device(args)
        config = spec.build_config(args)
        out_dir.mkdir(parents=True, exist_ok=False)
        logger.info("Device: %s", device)

        results = spec.run(config, device).run()
        save_results(results, out_dir)
        if spec.plots is not None:
            spec.plots(results, args, out_dir)

    logger.info("%s done. Results in %s", spec.name.capitalize(), out_dir)
