"""Repeat coupling and basis draws at fixed training states from the primary run."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path

from off_block_hessian.records.sensitivity import PRIMARY_SHA256, primary_identity

from . import require
from .cli import guard_run

_LIVE = ("measure", "resume")


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Keep the fingerprint and help paths independent of PyTorch and CUDA."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("fingerprint", "preflight", "freeze", *_LIVE, "verify")
    parser.add_argument("stage", choices=stages)

    source = "Directory containing the four primary profile directories"
    parser.add_argument("--runs", type=Path, required=True, help=source)
    parser.add_argument("--out", type=Path, help="Paired records and factors")
    locks = "Existing shared GPU lock directory for measure and resume"
    parser.add_argument("--locks", type=Path, help=locks)

    parser.add_argument(
        "--primary-sha256", default=PRIMARY_SHA256,
        help="Trusted fingerprint of a new primary series (default: original series)",
    )
    args = parser.parse_args(argv)

    if args.stage != "fingerprint" and args.out is None:
        parser.error("--out is required for paired records")
    if args.stage in _LIVE and args.locks is None:
        parser.error("--locks is required for GPU measurements")
    return args


def _query(group: str, fields: str) -> list[list[str]]:
    """Read physical device identities before importing the CUDA runtime."""
    import subprocess

    cmd = ["nvidia-smi", f"--query-{group}={fields}", "--format=csv,noheader,nounits"]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    require(result.returncode == 0, f"GPU inventory failed: {result.stderr.strip()}")

    rows = result.stdout.splitlines()
    return [[v.strip() for v in row.split(",")] for row in rows if row.strip()]


def _device(visible: str) -> dict:
    """Require the assigned device to be idle and have enough room for the HVP graph."""
    fields = "index,uuid,memory.used,memory.free,utilization.gpu"
    listing = [row for row in _query("gpu", fields) if visible in row[:2]]
    require(len(listing) == 1, f"Expected one allocated GPU, found {len(listing)}")
    index, uid, used, free, load = listing[0]

    busy = any(row[0] == uid for row in _query("compute-apps", "gpu_uuid,pid"))
    require(not busy and int(load) < 10, f"GPU {index} is busy")
    require(int(used) < 512 and int(free) > 23000, f"Insufficient free GPU memory: {free} MiB")
    return dict(index=int(index), uuid=uid, used=int(used), free=int(free))


@contextmanager
def lease(locks: Path) -> Iterator[dict]:
    """Take a non-blocking physical device lock before PyTorch sees the GPU."""
    import fcntl
    import sys

    require("torch" not in sys.modules, "GPU isolation must precede PyTorch import")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    allocated = visible not in ("", "-1") and "," not in visible
    require(allocated, "Set CUDA_VISIBLE_DEVICES to one allocated GPU")
    uid = _device(visible)["uuid"]

    path = locks / f"{uid}.lock"
    require(path.parent == locks and path.resolve() == path, "Unsafe device lock path")
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = _device(uid)

        os.environ["CUDA_VISIBLE_DEVICES"] = uid
        try:
            yield info
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


def main(argv: Sequence[str] | None = None) -> None:
    """Authenticate the entire primary index before opening measurement inputs."""
    import fcntl

    args = parse(argv)
    runs = args.runs.resolve(strict=True)
    identity = primary_identity(runs)

    if args.stage == "fingerprint":
        print(identity)
        return

    require(identity == args.primary_sha256, f"Primary fingerprint mismatch: {identity}")
    out = args.out.resolve()
    guard_run(runs, out)
    allocation: AbstractContextManager[dict | None] = nullcontext(None)

    if args.stage in _LIVE:
        locks = args.locks.resolve(strict=True)
        guard_run(runs, locks)
        allocation = lease(locks)

    out.mkdir(parents=True, exist_ok=True)
    require(not any(p.is_symlink() for p in out.rglob("*")), "Symlink in paired output")
    with (out / "exclusive.lock").open("a") as lock, allocation as info:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from .sensitivity_series import execute

        execute(args.stage, runs, out, identity, info)
