"""Save the K-FAC state before the gradient pass and use isolated buffers for replay."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

# isort: split

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from off_block_hessian.hessian.param_space import (
    BlockDraws,
    ParamBlockEstimator,
    ParamCurvature,
)

from . import runtime
from .config import Exp7Config, TrainingConfig
from .param_ops import apply_flat, group_major_params
from .provenance import config_to_dict
from .runtime import InvalidProbe, Record, cpu_copy

# isort: split

from .runtime import execution_state, isolated_execution, tensor_sha256
from .training import StepCtx

PHASE = "after_provider_refresh_before_gradient_forward"
TRAJECTORY = "new_plain_kfac_d0_only"
_IDENTITY = ("schema", "seed", "step", "phase", "trajectory", "config")
ModelFactory = Callable[[Exp7Config], Any]


@dataclass(frozen=True)
class Tolerances:
    """Tolerances for numerical replay and lower limits for reporting."""

    grad_rtol: float = 1e-4
    hvp_rtol: float = 1e-3
    atol: float = 1e-6

    gain_floor: float = 1e-4
    correction_relative_floor: float = 1e-3


DEFAULT_TOLERANCES = Tolerances()


def require_finite(*values: Any) -> None:
    """Reject non-finite measurements before comparing or saving them."""

    for value in values:
        if isinstance(value, Tensor):
            valid = bool(torch.isfinite(value).all())
        else:
            valid = math.isfinite(float(value))

        if not valid:
            raise InvalidProbe("non-finite primary quantity")


def agreement(
    actual: Tensor | float, expected: Tensor | float, *, rtol: float, atol: float
) -> Record:
    """Compare Euclidean norms in double precision, including for scalar losses."""

    a = (
        actual.detach().cpu().double()
        if isinstance(actual, Tensor)
        else torch.tensor(actual, dtype=torch.float64)
    )

    b = (
        expected.detach().cpu().double()
        if isinstance(expected, Tensor)
        else torch.tensor(expected, dtype=torch.float64)
    )

    require_finite(a, b)
    error = float((a - b).norm())
    reference = float(b.norm())
    passed = error <= atol + rtol * reference

    result = dict(passed=passed, error_norm=error, reference_norm=reference)
    return dict(result, rtol=rtol, atol=atol)


def parameter_layout(model: Any) -> list[Record]:
    """Describe the order of the flat gradient and step by named parameter group."""
    names = {id(p): name for name, p in model.named_parameters()}
    layout = []
    offset = 0

    for group, params in model.get_param_groups().items():
        size = sum(p.numel() for p in params)
        row: Record = dict(group=group, start=offset, stop=offset + size)
        row["parameters"] = []

        for p in params:
            entry = dict(name=names[id(p)], shape=list(p.shape), dtype=str(p.dtype))
            row["parameters"].append(entry)
        layout.append(row)
        offset += size

    return layout


def restore_model(model: Any, payload: Mapping[str, Any]) -> None:
    """Restore parameters, buffers and individual training modes in the saved layout."""
    model.load_state_dict(payload["state_dict"], strict=True)
    modules = dict(model.named_modules())
    if set(modules) != set(payload["modes"]):
        raise InvalidProbe("module paths differ from capture")

    for name, training in payload["modes"].items():
        modules[name].training = training
    if parameter_layout(model) != payload["layout"]:
        raise InvalidProbe("group-major parameter layout differs from capture")


def config_from_payload(payload: Record) -> Exp7Config:
    """Rebuild the training and correction settings from the saved configuration."""
    values = dict(payload["config"])
    values["training"] = TrainingConfig(**values["training"])
    return Exp7Config(**values)


def diagnostic_model(
    payload: Record, device: torch.device, factory: ModelFactory | None
) -> tuple[Any, Exp7Config]:
    """Restore the saved weights and buffers in a separate model for diagnostics."""

    protocol = config_from_payload(payload)
    if factory is None:
        from .training_comparison import build_model

        factory = build_model

    with isolated_execution(payload["runtime"], device=device):
        model = factory(replace(protocol, pretrained=False))
        model = model.to(device=device, dtype=payload["d0"].dtype)
    restore_model(model, payload)
    return model, protocol


def _snapshot(model: Any, ctx: StepCtx, protocol: Exp7Config, seed: int) -> Record:
    """Copy the batch and model before the gradient pass updates BatchNorm buffers."""
    state: Record = dict(schema=runtime.SCHEMA, seed=seed, step=ctx.step, phase=PHASE)
    state.update(trajectory=TRAJECTORY, config=config_to_dict(protocol))
    state["state_dict"] = cpu_copy(model.state_dict())

    state["modes"] = {name: m.training for name, m in model.named_modules()}
    state["layout"] = parameter_layout(model)
    state.update(x=cpu_copy(ctx.x), y=cpu_copy(ctx.y))
    state["runtime"] = execution_state(ctx.device)
    return state


def build_capture_hook(
    model: Any,
    protocol: Exp7Config,

    *,
    seed: int,
    steps: list[int],
    sink: Callable[[Record], None],

    provider: Any = None,
) -> Callable[[StepCtx], None]:
    """Save selected training states during plain K-FAC steps.

    The provider refresh precedes the snapshot. Record the same gradient and
    direction that the training loop uses for the update, reusing its forward pass.
    """
    if provider is None:
        from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider

        options: Record = dict(
            damping=protocol.damping, fisher_type=protocol.fisher_type
        )
        options["refresh_period"] = protocol.kfac_refresh_period
        provider = CurvlinopsKFACProvider(model, nn.CrossEntropyLoss(), **options)

    estimator = ParamBlockEstimator(model, nn.CrossEntropyLoss())
    params = group_major_params(model)
    selected = set(steps)

    def hook(ctx: StepCtx) -> None:
        """Release the curvature graph before writing the state or applying the step."""
        provider.update(ctx.x, ctx.y)
        payload = None
        if ctx.step in selected:
            payload = _snapshot(model, ctx, protocol, seed)

        cur = estimator.curvature(ctx.x, ctx.y)
        d0 = provider.base_direction(cur.flat_grad)
        require_finite(cur.loss, cur.flat_grad, d0)
        if payload is not None:
            payload.update(loss0=cur.loss, g0=cpu_copy(cur.flat_grad), d0=cpu_copy(d0))

        del cur
        if payload is not None:
            state = execution_state(ctx.device)
            with isolated_execution(state, device=ctx.device):
                sink(payload)

        apply_flat(params, d0, 1.0)

    return hook


def _manifest_fields(payload: Record) -> Record:
    """Identify the saved step, its parameters and buffers, and its exact batch."""
    fields = {key: payload[key] for key in _IDENTITY}
    state = payload["state_dict"]
    fields["state_hashes"] = {name: tensor_sha256(t) for name, t in state.items()}
    fields["batch_hashes"] = {key: tensor_sha256(payload[key]) for key in ("x", "y")}

    return fields


def write_capture(path: Path, payload: Record, *, provenance: Record) -> None:
    """Write the frozen tensors and their manifest to a new directory."""
    with runtime.ArtifactDirectory(path, kind="frozen_state") as run:
        with run.stage("serialize"):
            state = run.path / "state.pt"
            runtime.save_tensors(state, payload)

            manifest = _manifest_fields(payload)
            manifest.update(sha256=runtime.file_sha256(state), provenance=provenance)
            runtime.write_json(run.path / "manifest.json", manifest)


def load_capture(path: Path) -> tuple[Record, Record]:
    """Verify a completed capture before using any tensors in a replay."""
    path = Path(path)
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "complete" or status["kind"] != "frozen_state":
        raise InvalidProbe(f"{path} is not a completed frozen state")

    manifest = json.loads((path / "manifest.json").read_text())
    with (path / "state.pt").open("rb") as stream:
        if manifest["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError(f"capture hash mismatch: {path}")

        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    if payload["schema"] != runtime.SCHEMA or payload["phase"] != PHASE:
        raise InvalidProbe("unsupported capture schema or snapshot phase")

    for key, value in _manifest_fields(payload).items():
        if manifest.get(key) != value:
            raise InvalidProbe(f"capture manifest mismatch for {key}: {path}")
    return payload, manifest


class BufferedModel:
    """Use live differentiable parameters with separate buffers for each forward pass."""

    def __init__(self, model: Any):
        """Keep the restored model and its parameter identities intact."""
        self.model = model

    def get_param_groups(self):
        """Preserve the parameter order used by the training step."""
        return self.model.get_param_groups()

    def __call__(self, x: Tensor) -> Tensor:
        """Discard running-statistic updates after this batch."""
        buffers = {name: value.clone() for name, value in self.model.named_buffers()}
        return torch.func.functional_call(self.model, buffers, (x,))


def replay_curvature(
    model: Any,
    payload: Record,

    *,
    n_probes: int,
    generator: torch.Generator,
    probe_layout: dict[tuple[str, str], BlockDraws] | None = None,

    tolerances: Tolerances = DEFAULT_TOLERANCES,
) -> tuple[ParamCurvature, Record]:
    """Check the replayed loss and gradient before returning the Hessian operator."""

    device = next(model.parameters()).device
    x, y = payload["x"].to(device), payload["y"].to(device)

    buffered = BufferedModel(model)
    estimator = ParamBlockEstimator(
        buffered, nn.CrossEntropyLoss(), n_probes=n_probes,
        generator=generator, probe_layout=probe_layout,
    )

    with isolated_execution(payload["runtime"], device=device):
        cur = estimator.curvature(x, y)
    limits = dict(rtol=tolerances.grad_rtol, atol=tolerances.atol)

    checks = {
        "loss": agreement(cur.loss, payload["loss0"], **limits),
        "gradient": agreement(cur.flat_grad, payload["g0"], **limits),
    }

    if not all(check["passed"] for check in checks.values()):
        raise InvalidProbe(f"capture replay mismatch: {checks}")
    return cur, checks
