"""Record run status and restore the random streams and arithmetic used by a forward pass."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random

# isort: split

import time
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime

# isort: split

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from off_block_hessian.records.integrity import checksum as file_sha256
from off_block_hessian.records.integrity import digest

Record = dict[str, Any]
SCHEMA = 1


class BudgetExceeded(RuntimeError):
    """The time budget expired at a measurement boundary."""


class InvalidProbe(RuntimeError):
    """A failed integrity or numerical check invalidated the measurement."""


def utc_now() -> str:
    """Return an ISO timestamp for the run log."""
    return datetime.now(UTC).isoformat()


def write_json(path: Path, payload: Any) -> None:
    """Replace a JSON record atomically, rejecting NaN and infinity."""
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def cpu_copy(value: Any) -> Any:
    """Detach and copy every tensor to isolate a record from later steps."""
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}

    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    return value


def save_tensors(path: Path, payload: Any) -> None:
    """Write a detached CPU snapshot before replacing the destination."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(cpu_copy(payload), temporary)
    temporary.replace(path)


def tensor_sha256(tensor: Tensor) -> str:
    """Hash the tensor's shape, dtype and contiguous bytes, independent of device."""
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(tensor.shape), str(tensor.dtype))).encode())
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tree_hash(root: Path, files: list[Path] | None = None) -> Record:
    """Identify a directory by relative file names, byte counts and digests."""
    if files is None:
        files = [p for p in root.rglob("*") if p.is_file()]

    entries = {}
    for path in sorted(files):
        name = path.relative_to(root).as_posix()
        entries[name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}

    return {"sha256": digest(entries), "n_files": len(entries), "files": entries}


def source_hashes() -> Record:
    """Fingerprint all installed Python sources relative to the package directory."""
    from .direction.snapshot import current_sources

    try:
        return current_sources()
    except ValueError as exc:
        raise InvalidProbe(str(exc)) from exc


class ArtifactDirectory:
    """Reserve a new output directory and retain status even on failure."""

    def __init__(self, path: Path, *, kind: str, max_minutes: float | None = None):
        """Start the budget clock before the first measurement."""
        self.path = Path(path)

        if max_minutes is not None and (
            not math.isfinite(max_minutes) or max_minutes <= 0
        ):
            raise ValueError("max_minutes must be finite and positive")

        self.deadline_seconds = None if max_minutes is None else 60 * max_minutes
        self.start = time.monotonic()
        self.status: Record = dict(schema=SCHEMA, kind=kind, status="running")
        self.status.update(started_at=utc_now(), stage="initializing", stages={})

    def __enter__(self) -> ArtifactDirectory:
        """Refuse to overwrite any earlier run, including incomplete ones."""
        self.path.mkdir(parents=True, exist_ok=False)
        self.flush()
        return self

    def flush(self) -> None:
        """Persist the current stage and elapsed wall time."""
        self.status["elapsed_seconds"] = time.monotonic() - self.start
        write_json(self.path / "status.json", self.status)

    def _check_budget(self) -> None:
        """Enforce the time budget at measurement boundaries."""
        elapsed = time.monotonic() - self.start
        if self.deadline_seconds is not None and elapsed >= self.deadline_seconds:
            raise BudgetExceeded("wall-time budget exhausted at a measurement boundary")

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time one stage, also recording its duration if it fails."""
        self.status["stage"] = name
        self.flush()
        self._check_budget()

        start = time.monotonic()

        try:
            yield
        finally:
            self.status["stages"][name] = {"seconds": time.monotonic() - start}
            self.flush()

        self._check_budget()

    def __exit__(self, exc_type, exc, tb) -> Literal[False]:
        """Record completion or log and propagate the original exception."""
        status = "complete"
        if exc is not None:
            exhausted = isinstance(exc, BudgetExceeded)
            status = "budget_exhausted" if exhausted else "technical_failure"

            self.status["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(exc_type, exc, tb)),
            }

        self.status.update(status=status, ended_at=utc_now())
        self.flush()
        return False


def execution_state(device: torch.device | None = None) -> Record:
    """Save RNG and arithmetic settings as tensors and primitive values.

    Save only the working CUDA device's generator. Its state can be restored
    on a different logical device when a process sees only one GPU.
    """
    cuda_device = None
    if device is None and torch.cuda.is_initialized():
        cuda_device = torch.cuda.current_device()

    if device is not None and device.type == "cuda":
        cuda_device = device.index
        if cuda_device is None:
            cuda_device = torch.cuda.current_device()

    numpy_state: Any = np.random.get_state(legacy=True)
    name, keys, position, has_gauss, cached = numpy_state
    numpy_rng = (name, keys.tolist(), int(position), int(has_gauss), float(cached))

    backend: Record = {
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }

    backend["cudnn_benchmark"] = torch.backends.cudnn.benchmark
    backend["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
    backend["matmul_tf32"] = torch.backends.cuda.matmul.allow_tf32
    backend["matmul_precision"] = torch.get_float32_matmul_precision()
    backend["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    state: Record = dict(python=random.getstate(), numpy=numpy_rng, backend=backend)
    state["torch_cpu"] = torch.get_rng_state().clone()
    state.update(cuda_device=cuda_device, torch_cuda=None)

    if cuda_device is not None:
        state["torch_cuda"] = torch.cuda.get_rng_state(cuda_device).cpu().clone()
    return state


def restore_execution(
    state: Mapping[str, Any], device: torch.device | None = None
) -> None:
    """Restore the recorded generators and backend flags on the selected device."""

    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch_cpu"].cpu())

    cuda_state = state["torch_cuda"]
    if cuda_state is not None and (device is None or device.type == "cuda"):
        target = state["cuda_device"] if device is None else device
        torch.cuda.set_rng_state(cuda_state.cpu(), device=target)

    b = state["backend"]
    torch.use_deterministic_algorithms(b["deterministic"], warn_only=b["warn_only"])
    torch.backends.cudnn.deterministic = b["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = b["cudnn_benchmark"]
    torch.backends.cudnn.allow_tf32 = b["cudnn_tf32"]

    # Restore the precision setting itself, then check the resulting TF32 flag.
    torch.set_float32_matmul_precision(b["matmul_precision"])
    if torch.backends.cuda.matmul.allow_tf32 is not b["matmul_tf32"]:
        raise InvalidProbe("Matmul precision does not reproduce the saved TF32 flag")

    workspace = b["cublas_workspace_config"]
    if workspace is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace


@contextmanager
def isolated_execution(
    state: Mapping[str, Any], *, device: torch.device | None = None
) -> Iterator[None]:
    """Use the saved runtime for a measurement, then restore the caller's state."""
    previous = execution_state(device)

    try:
        restore_execution(state, device)
        yield
    finally:
        restore_execution(previous, device)
