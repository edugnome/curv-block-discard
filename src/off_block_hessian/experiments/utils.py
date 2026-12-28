"""Shared runtime settings for downloads and deterministic computation."""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def downloads_allowed() -> bool:
    """Check whether experiment data and model downloads were explicitly enabled."""
    return os.environ.get("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS") == "1"


def _force_deterministic() -> None:
    """Enable deterministic backend algorithms and disable cuDNN autotuning."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_seed(seed: int = 42, *, deterministic: bool = True) -> None:
    """Seed the Python, NumPy and Torch generators and optionally pin kernels.

    The cuBLAS workspace setting is required when deterministic kernels are enabled.
    Training can leave them off and enable them only for the curvature measurements.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        _force_deterministic()


@contextmanager
def deterministic_mode() -> Iterator[None]:
    """Use deterministic kernels and restore the previous flags on exit."""
    prev_algorithms = torch.are_deterministic_algorithms_enabled()
    prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_cudnn_deterministic = torch.backends.cudnn.deterministic

    prev_cudnn_benchmark = torch.backends.cudnn.benchmark
    _force_deterministic()

    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_algorithms, warn_only=prev_warn_only)

        torch.backends.cudnn.deterministic = prev_cudnn_deterministic
        torch.backends.cudnn.benchmark = prev_cudnn_benchmark
