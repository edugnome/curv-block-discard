"""Evaluate fixed displacements and Hessian products at a saved training state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from math import isfinite

# isort: split

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from off_block_hessian.hessian.param_space import ParamBlockEstimator

from . import param_ops, runtime
from .capture import BufferedModel
from .direction import measure

if TYPE_CHECKING:
    from off_block_hessian.corrections.safeguard import LossAt
    from off_block_hessian.hessian.param_space import ParamCurvature
    from off_block_hessian.records.checkpoints import Checkpoint

    from .models import SegmentedMLP, SegmentedResNet18


@dataclass(frozen=True)
class Evaluation:
    """One read-only model and minibatch; d0 is always the measured step on A."""

    model: SegmentedResNet18 | SegmentedMLP
    x: Tensor
    y: Tensor
    d0: Tensor
    _runtime: dict

    @cached_property
    def _trial(self) -> LossAt:
        """Evaluate trial steps on this batch using a separate copy of the training buffers."""
        params = param_ops.group_major_params(self.model)
        loss = param_ops.trial_loss(self.model, nn.CrossEntropyLoss(), params, 1.0)
        return loss(self.x, self.y)

    def _vector(self, vector: Tensor) -> Tensor:
        """Forbid broadcasting or truncating a displacement in group-major order."""
        if vector.shape != self.d0.shape or vector.dtype != self.d0.dtype:
            raise ValueError(f"Expected a {self.d0.dtype} vector of length {self.d0.numel()}")
        return vector.to(self.d0.device)

    def loss(self, displacement: Tensor) -> float:
        """Evaluate θ + displacement, resetting the random streams for each trial."""
        step = self._vector(displacement)
        if not torch.isfinite(step).all():
            raise ValueError("Non-finite displacement")

        with runtime.isolated_execution(self._runtime, device=self.d0.device):
            loss = self._trial(step)
        if not isfinite(loss) or loss < 0:
            raise ValueError("Invalid trial cross-entropy")
        return loss

    def curvature(self) -> ParamCurvature:
        """Build a fresh gradient and HVP graph at θ using cloned BatchNorm buffers."""
        estimator = ParamBlockEstimator(BufferedModel(self.model), nn.CrossEntropyLoss())
        with runtime.isolated_execution(self._runtime, device=self.d0.device):
            return estimator.curvature(self.x, self.y)

    def _step(self, arm: str, deltas: dict[str, Tensor], scales: dict) -> Tensor:
        """Apply the coefficients stored on A directly to the replayed correction."""
        if arm == "theta":
            return torch.zeros_like(self.d0)
        if arm == "base":
            return self.d0

        if arm == "base_scaled":
            return self.d0 * scales[arm]
        if arm in ("full_B", "rest_F"):
            delta = self._vector(deltas[arm.split("_")[0]])
            return self.d0 + delta * scales[arm]

        return self.d0 + self._vector(deltas[arm])

    def losses(self, deltas: dict[str, Tensor], scales: dict) -> dict[str, float]:
        """Evaluate the nine raw proposals and references in measurement order."""
        return {k: self.loss(self._step(k, deltas, scales)) for k in measure.ARMS}


def _portable_state(payload: dict, device: torch.device) -> dict:
    """Restore the captured CPU random streams and use local arithmetic on CPU replay."""
    if device.type == "cuda":
        return payload

    local = runtime.execution_state(device)
    for key in ("python", "numpy", "torch_cpu"):
        local[key] = payload["runtime"][key]
    return dict(payload, runtime=local)


@contextmanager
def restored_batch(checkpoint: Checkpoint, batch: str, device: str) -> Iterator[Evaluation]:
    """Restore the capture and read only the requested transfer batch, if any."""
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or CUDA device")

    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose cpu for replay")

    payload = _portable_state(checkpoint.state(), target)
    d0 = payload["d0"]
    if d0.shape != (payload["layout"][-1]["stop"],):
        raise ValueError("The measured step does not match the saved parameter layout")

    data = payload if batch == "A" else checkpoint.batch(batch)
    x, y = data["x"].to(target), data["y"].to(target)
    with measure.restored(payload, target) as model:
        yield Evaluation(model, x, y, d0.to(target), payload["runtime"])
