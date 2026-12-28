"""Compare loss changes with a damped quadratic along a training trajectory.

Each probe uses the pre-update parameters and the step's own minibatch. The
observed loss is unpenalised, so its discrepancy with the damped model
includes the damping term as well as departures from the undamped Taylor
model. Compare the step and a leading Hessian direction at equal norms.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

# isort: split

from typing import Any, Protocol, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

# isort: split

from torch.utils.hooks import RemovableHandle

from off_block_hessian.analysis.validity import _rel_err as _rel_err
from off_block_hessian.analysis.validity import validity_radius as validity_radius
from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider
from off_block_hessian.corrections.safeguard import LossAt, model_value

# isort: split

from off_block_hessian.hessian import ParamBlockEstimator, ParamGroupedModel
from off_block_hessian.hessian.memory import run_peak_allocated
from off_block_hessian.hessian.param_space import ParamCurvature
from off_block_hessian.hessian.spectrum import ExtremeRitz, HVPClosure, extreme_ritz

from . import param_ops
from .cli import Experiment, override
from .config import Exp7Config, Exp11Config, TrainingConfig
from .protocol import mean_std
from .provenance import environment_block

# isort: split

from .training import StepCtx, Trainer
from .training_comparison import _ADAM_LR, build_loaders, build_model
from .utils import deterministic_mode, set_seed

logger = logging.getLogger(__name__)
TrialForward = Callable[[Tensor, Tensor], Tensor]
LoaderFactory = Callable[[], tuple[DataLoader, DataLoader]]
_COORDINATES = frozenset({"step", "t", "n_relu", "n_pool"})


def model_curve(
    loss_at: LossAt,
    direction: Tensor,
    loss_0: float,

    *,
    g_dot: float,
    dhd: float,
    norm_sq: float,

    damping: float,
    t_grid: list[float],
    tolerance: float,
) -> tuple[list[dict[str, float]], float]:
    """Evaluate the damped model and loss on an increasing grid of step fractions.

    The secant 2 (ΔL - t gᵀd) / t² gives the undamped curvature implied by the loss
    at scale t. The radius stops at the first missed tolerance.
    """

    points = []
    for t in sorted(t_grid):
        dl = loss_at(t * direction) - loss_0
        m = t * g_dot + 0.5 * t * t * (dhd + damping * norm_sq)
        secant = 2.0 * (dl - t * g_dot) / (t * t)

        point = {"t": t, "dL": dl, "m": m, "secant": secant, "rel_err": _rel_err(dl, m)}
        points.append(point)

    return points, validity_radius(points, tolerance)


def _decomposition(
    grad: Tensor, d0: Tensor, hd0: Tensor, damping: float
) -> dict[str, float]:
    """Separate slope, curvature, penalty and the two effective learning rates."""
    slope = grad.dot(d0).item()
    curvature = d0.dot(hd0).item()

    norm_d0, norm_g = d0.norm().item(), grad.norm().item()
    terms = {"g_dot_d0": slope, "d0_H_d0": curvature}
    terms["lambda_norm_d0_sq"] = damping * norm_d0**2
    terms["m_d0"] = model_value(grad, d0, hd0, damping=damping)

    terms["norm_d0"] = norm_d0
    terms["norm_g"] = norm_g
    terms["eta_eff"] = norm_d0 / norm_g
    terms["eta_g"] = -slope / norm_g**2
    return terms


def _sharpness(
    ritz: ExtremeRitz, grad: Tensor, d0: Tensor, terms: dict[str, float]
) -> tuple[Tensor, dict[str, Any]]:
    """Orient the leading direction downhill and compare directional curvatures.

    Use the original H d₀ for the step quotient and reuse the candidate HVP
    for the gradient quotient. Residuals refer to the unadjusted Ritz pairs.
    """
    v = ritz.eigenvector
    assert v is not None and ritz.eigenvector_quotient is not None

    if grad.dot(v) > 0:
        v = -v
    norm = terms["norm_d0"]
    _, curv_along_g = ritz.quotients

    extremes = ("sigma", "lambda_max", "lambda_min", "ritz_max", "ritz_min")
    diagnostics = ("residual_max", "residual_min", "converged", "n_iter_used")
    sharp = {k: getattr(ritz, k) for k in extremes + diagnostics}

    sharp["curv_vmax"] = ritz.eigenvector_quotient
    sharp["g_dot_vmax"] = grad.dot(v).item()
    sharp["cos_d0_vmax"] = d0.dot(v).item() / norm
    sharp["curv_along_g"] = curv_along_g
    sharp["curv_along_d0"] = terms["d0_H_d0"] / norm**2

    sharp["lambda_max_x_eta_eff"] = ritz.lambda_max * terms["eta_eff"]
    sharp["lambda_max_x_eta_g"] = ritz.lambda_max * terms["eta_g"]
    return v, sharp


def probe_model_validity(
    grad: Tensor,
    hvp: HVPClosure,
    d0: Tensor,
    loss_at: LossAt,

    *,
    damping: float,
    t_grid: list[float],
    tolerance: float,
    n_lanczos_iter: int,

    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Compare the step and an equal-length leading Hessian direction before updating.

    Both unit vectors d₀/||d₀|| and g/||g|| are Lanczos candidates, so their
    measured curvatures bound the reported maximum from below. The product
    of the maximum and an effective learning rate is a diagnostic only.
    """

    terms = _decomposition(grad, d0, hvp(d0), damping)
    norm = terms["norm_d0"]
    loss_theta = loss_at(torch.zeros_like(d0))

    grid: dict[str, Any] = {"t_grid": t_grid, "tolerance": tolerance}
    grid.update(damping=damping, norm_sq=norm**2)

    def curve(
        direction: Tensor, slope: float, curvature: float
    ) -> tuple[list[dict[str, float]], float]:
        """Evaluate both directions with identical reference loss, norm and grid."""

        return model_curve(
            loss_at, direction, loss_theta, g_dot=slope, dhd=curvature, **grid
        )

    step_curve, radius = curve(d0, terms["g_dot_d0"], terms["d0_H_d0"])
    loss_d0 = loss_at(d0)
    prediction = terms["m_d0"]
    rho = (loss_theta - loss_d0) / -prediction if prediction != 0.0 else math.nan

    candidates = [d0 / norm, grad / terms["norm_g"]]

    options: dict[str, Any] = {"candidates": candidates, "with_eigenvector": True}
    ritz = extreme_ritz(
        hvp, grad.numel(), n_lanczos_iter, grad.device, generator=generator, **options
    )

    v, sharp = _sharpness(ritz, grad, d0, terms)
    leading_curve, leading_radius = curve(
        norm * v, norm * sharp["g_dot_vmax"], norm**2 * sharp["curv_vmax"]
    )

    payoff = {"m_kfac": prediction, "loss_theta": loss_theta, "loss_d0": loss_d0}
    payoff.update(rho=rho, norm_d0=norm)

    record: dict[str, Any] = {
        "decomposition": terms,
        "curve_d0": step_curve,
        "t_star": radius,
    }

    record.update(curve_vmax=leading_curve, t_star_vmax=leading_radius)
    return {**record, "sharpness": sharp, "payoff": payoff}


class _KinkPatterns:
    """Count changes in ReLU signs and the winning positions in max-pool windows.

    Store the reference pattern once. Compare trial patterns as each layer runs
    and retain only the change counts from the trial activations.
    """

    def __init__(self, module: nn.Module) -> None:
        """Attach hooks to all ReLU and max-pooling modules."""
        self._reference: list[Tensor] = []
        self._recording = True
        self._cursor = 0

        self._changes = {"relu": 0, "pool": 0}
        self._units = {"relu": 0, "pool": 0}
        self._handles: list[RemovableHandle] = []

        for m in module.modules():
            if isinstance(m, nn.ReLU):
                self._handles.append(m.register_forward_hook(self._on_relu))
            elif isinstance(m, nn.MaxPool2d):
                self._handles.append(m.register_forward_hook(self._on_pool))

    def __enter__(self) -> _KinkPatterns:
        """Record activation patterns during each forward pass in this context."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the hooks and reference tensors even if a trial fails."""
        for handle in self._handles:
            handle.remove()
        self._reference.clear()

    @property
    def n_relu(self) -> int:
        """Number of ReLU evaluations across the batch."""
        return self._units["relu"]

    @property
    def n_pool(self) -> int:
        """Number of max-pool windows across the batch."""
        return self._units["pool"]

    def record(self, run: Callable[[], Any]) -> None:
        """Save the activation pattern at the original parameters."""
        self._recording = True
        self._reference.clear()
        self._units = {"relu": 0, "pool": 0}

        with torch.no_grad():
            run()

    def compare(self, run: Callable[[], Any]) -> tuple[int, int]:
        """Return the counts of changed ReLU signs and max-pool indices."""
        self._recording = False
        self._cursor = 0
        self._changes = {"relu": 0, "pool": 0}

        with torch.no_grad():
            run()
        if self._cursor != len(self._reference):
            raise RuntimeError("the compared forward visited a different set of kinks")
        return self._changes["relu"], self._changes["pool"]

    def _observe(self, kind: str, pattern: Tensor) -> None:
        """Match repeated calls to the same module in forward order."""
        if self._recording:
            self._reference.append(pattern)
            self._units[kind] += pattern.numel()
            return

        reference = self._reference[self._cursor]
        self._cursor += 1
        self._changes[kind] += int((pattern != reference).sum().item())

    def _on_relu(
        self, module: nn.Module, inputs: tuple[Tensor, ...], out: Tensor
    ) -> None:
        """Read positivity from the output, including for in-place ReLUs."""
        self._observe("relu", out > 0)

    def _on_pool(
        self, module: nn.Module, inputs: tuple[Tensor, ...], out: Tensor
    ) -> None:
        """Recover the winning indices using the layer's own pooling geometry."""
        pool = cast(nn.MaxPool2d, module)

        window = pool.kernel_size, pool.stride, pool.padding, pool.dilation
        _, indices = F.max_pool2d(
            inputs[0], *window, pool.ceil_mode, return_indices=True
        )
        self._observe("pool", indices)


def count_kink_crossings(
    model: ParamGroupedModel,
    forward: TrialForward,

    d0: Tensor,
    x: Tensor,
    t_grid: list[float],
) -> dict[str, Any]:
    """Count pattern changes between the initial and displaced parameters.

    Fractions are undefined for a missing module type. Matching endpoint
    patterns can conceal intermediate boundary crossings.
    """

    def displaced(t: float) -> Callable[[], Tensor]:
        """Hold the minibatch fixed for the trial at fraction t."""
        return lambda: forward(t * d0, x)

    with _KinkPatterns(cast(nn.Module, model)) as patterns:
        patterns.record(displaced(0.0))
        n_relu, n_pool = patterns.n_relu, patterns.n_pool
        rows = []

        for t in sorted(t_grid):
            relu, pool = patterns.compare(displaced(t))
            relu_frac = relu / n_relu if n_relu else math.nan
            pool_frac = pool / n_pool if n_pool else math.nan

            row = {"t": t, "relu_flips": relu, "relu_frac": relu_frac}
            row.update(pool_changes=pool, pool_frac=pool_frac)
            rows.append(row)

    return {"n_relu": n_relu, "n_pool": n_pool, "rows": rows}


class StepSource(Protocol):
    """Supply the flat update at each step, optionally carrying optimiser state."""

    def direction(self, curvature: ParamCurvature, x: Tensor, y: Tensor) -> Tensor:
        """Return the group-major displacement for this minibatch before updating."""
        ...


class KFACStep:
    """Precondition the current gradient with periodically refreshed K-FAC factors."""

    def __init__(self, provider: CurvlinopsKFACProvider) -> None:
        """Keep the inverse factors between refreshes."""
        self._provider = provider

    def direction(self, curvature: ParamCurvature, x: Tensor, y: Tensor) -> Tensor:
        """Refresh factors when due and return the uncorrected K-FAC step."""
        self._provider.update(x, y)
        return self._provider.base_direction(curvature.flat_grad)


def _build_kfac_step(model: ParamGroupedModel, protocol: Exp7Config) -> StepSource:
    """Use the training profile's Fisher estimate, refresh period and fixed damping."""

    damping = protocol.damping
    fisher = protocol.fisher_type

    period = protocol.kfac_refresh_period
    loss_fn = nn.CrossEntropyLoss()
    provider = CurvlinopsKFACProvider(
        model, loss_fn, damping=damping, fisher_type=fisher, refresh_period=period
    )

    return KFACStep(provider)


class SGDStep:
    """Use the negative minibatch gradient as the entire unit-rate SGD step."""

    def direction(self, curvature: ParamCurvature, x: Tensor, y: Tensor) -> Tensor:
        """Negate the minibatch gradient."""
        return -curvature.flat_grad


def _build_sgd_step(model: ParamGroupedModel, protocol: Exp7Config) -> StepSource:
    """Start a trajectory of unit gradient steps."""
    return SGDStep()


_ADAM_BETAS = (0.9, 0.999)
_ADAM_EPS = 1e-8


class AdamStep:
    """Accumulate bias-corrected Adam moments along one trajectory with zero weight decay."""

    def __init__(
        self,

        lr: float = _ADAM_LR,
        betas: tuple[float, float] = _ADAM_BETAS,
        eps: float = _ADAM_EPS,
    ) -> None:
        """Start both moments at zero on the first gradient's device."""

        self._lr = lr
        self._beta1, self._beta2 = betas
        self._eps = eps

        self._m: Tensor | None = None
        self._v: Tensor | None = None
        self._t = 0

    def direction(self, curvature: ParamCurvature, x: Tensor, y: Tensor) -> Tensor:
        """Update the moments and return −lr m̂ / (√v̂ + ε)."""
        g = curvature.flat_grad

        if self._m is None or self._v is None:
            m, v = torch.zeros_like(g), torch.zeros_like(g)
        else:
            m, v = self._m, self._v

        self._t += 1
        m.mul_(self._beta1).add_(g, alpha=1.0 - self._beta1)
        v.mul_(self._beta2).addcmul_(g, g, value=1.0 - self._beta2)
        self._m, self._v = m, v

        m_hat = m / (1.0 - self._beta1**self._t)
        v_hat = v / (1.0 - self._beta2**self._t)
        return -self._lr * m_hat / (v_hat.sqrt() + self._eps)


def _build_adam_step(model: ParamGroupedModel, protocol: Exp7Config) -> StepSource:
    """Start an independent Adam trajectory."""
    return AdamStep()


STEP_SOURCES: dict[str, Callable[[ParamGroupedModel, Exp7Config], StepSource]] = {
    "kfac": _build_kfac_step,
    "sgd": _build_sgd_step,
    "adam": _build_adam_step,
}


@dataclass
class ValidityTrace:
    """Pre-update loss at every step and detailed records at selected steps."""

    probes: list[dict[str, Any]] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)


def _log_probe(step: int, record: dict[str, Any]) -> None:
    """Report model agreement, Lanczos residuals and the last activation sample."""
    sharp = record["sharpness"]
    row = record["kinks"]["rows"][-1]
    payoff = record["payoff"]

    logger.info(
        "Step %(step)d: ||d0|| %(norm_d0).3f, m(d0) %(m_kfac)+.3f, rho %(rho)+.3f, t* %(t_star)s",
        {"step": step, **payoff, "t_star": record["t_star"]},
    )

    logger.info(
        "Lanczos: max %(lambda_max).4g, min %(lambda_min).4g, iterations %(n_iter_used)d, "
        "residuals %(residual_max).2g / %(residual_min).2g, converged %(converged)s",
        sharp,
    )

    logger.info(
        "lambda_max * eta_eff %(lambda_max_x_eta_eff).1f, ReLU flip fraction at t=%(t)g: %(relu_frac).2e",
        {**sharp, **row},
    )


def build_validity_hook(
    model: ParamGroupedModel,
    cfg: Exp11Config,

    *,
    seed: int,
    device: torch.device,
    trace: ValidityTrace,
) -> Callable[[StepCtx], None]:
    """Measure selected steps on the training batch before applying the update."""

    loss_fn = nn.CrossEntropyLoss()
    source = STEP_SOURCES[cfg.step_source](model, cfg.protocol)
    estimator = ParamBlockEstimator(model, loss_fn)
    params = param_ops.group_major_params(model)
    lr = param_ops.SECOND_ORDER_LR

    loss_at = param_ops.trial_loss(model, loss_fn, params, lr)
    forward = param_ops.trial_forward(model, params, lr)
    generator = torch.Generator(device=device).manual_seed(seed)
    probe_steps = set(cfg.probe_steps)

    def hook(ctx: StepCtx) -> None:
        """Release the derivative graph before the activation comparisons."""
        cur = estimator.curvature(ctx.x, ctx.y)
        trace.losses.append(cur.loss)
        d0 = source.direction(cur, ctx.x, ctx.y)

        if ctx.step in probe_steps:
            options: dict[str, Any] = {"t_grid": cfg.t_grid, "tolerance": cfg.tolerance}

            options.update(
                damping=cfg.protocol.damping, n_lanczos_iter=cfg.n_lanczos_iter
            )
            options["generator"] = generator

            with deterministic_mode():
                record = probe_model_validity(
                    cur.flat_grad, cur.hvp, d0, loss_at(ctx.x, ctx.y), **options
                )

                del cur
                record["kinks"] = count_kink_crossings(
                    model, forward, d0, ctx.x, cfg.kink_t_grid
                )

            trace.probes.append({"step": ctx.step, **record})
            _log_probe(ctx.step, record)
        else:
            del cur

        param_ops.apply_flat(params, d0, lr)

    return hook


def _aggregate_tree(records: list[Any]) -> Any:
    """Average aligned measurements but retain shared step and grid coordinates."""
    ref = records[0]

    if isinstance(ref, dict):
        if any(r.keys() != ref.keys() for r in records):
            raise ValueError("Mismatched fields in the trajectory probes")
        result = {}

        for key, value in ref.items():
            if key in _COORDINATES:
                if any(r[key] != value for r in records):
                    raise ValueError(f"Misaligned trajectory coordinate: {key}")
                result[key] = value

            else:
                result[key] = _aggregate_tree([r[key] for r in records])

        return result
    if isinstance(ref, list):
        return [_aggregate_tree(list(items)) for items in zip(*records, strict=True)]
    return mean_std([float(r) for r in records])


def _aggregate(seeds: dict[str, Any]) -> dict[str, Any]:
    """Summarise the probes across seeds, propagating missing radii as NaN."""
    probes = (p["probes"] for p in seeds.values())
    aligned = [_aggregate_tree(list(rows)) for rows in zip(*probes, strict=True)]
    return {"n_seeds": len(seeds), "probes": aligned}


class Exp11Runner:
    """Probe a training trajectory up to and including the last selected step."""

    def __init__(
        self,
        config: Exp11Config,
        device: torch.device,

        *,
        loaders: LoaderFactory | None = None,
    ) -> None:
        """Use the supplied loader factory or build loaders from the training profile."""

        self._cfg = config
        self._device = device
        self._loaders: LoaderFactory = loaders or self._protocol_loaders

    def _protocol_loaders(self) -> tuple[DataLoader, DataLoader]:
        """Load the same split as the optimiser comparison."""
        return build_loaders(self._cfg.protocol)

    def run(self) -> dict[str, Any]:
        """Collect per-seed losses and probes, then average the aligned probes."""
        cfg = self._cfg
        train_loader, val_loader = self._loaders()
        n_steps = max(cfg.probe_steps) + 1
        epochs = max(1, math.ceil(n_steps / max(1, len(train_loader))))

        training = replace(cfg.protocol.training, epochs=epochs, max_steps=n_steps)
        seeds: dict[str, Any] = {}
        for seed in training.seeds:
            logger.info("Seed %d: %d %s steps", seed, n_steps, cfg.step_source)
            seeds[f"seed_{seed}"] = self._run_seed(seed, training, val_loader)

        return {"meta": self._meta(), "seeds": seeds, "aggregate": _aggregate(seeds)}

    def _run_seed(
        self, seed: int, training: TrainingConfig, val_loader: DataLoader
    ) -> dict[str, Any]:
        """Start fresh training workers to isolate augmentation state across seeds."""
        cfg = self._cfg
        set_seed(seed, deterministic=training.deterministic)

        train_loader, _ = self._loaders()

        model = build_model(cfg.protocol).to(self._device)
        trace = ValidityTrace()
        hook = build_validity_hook(
            model, cfg, seed=seed, device=self._device, trace=trace
        )

        trainer = Trainer(model, training, self._device, step_hook=hook)
        val_acc: list[float] = []

        def record(epoch: int) -> None:
            """Measure validation accuracy at the end of each epoch."""
            val_acc.append(trainer.evaluate(val_loader)["test_acc"])
            logger.info("Epoch %d: validation accuracy %.4f", epoch, val_acc[-1])

        trainer.train(train_loader, checkpoint_epochs=[], on_epoch_end=record)
        if self._device.type == "cuda":
            peak = run_peak_allocated(self._device) / 2**30
            logger.info("Peak GPU memory: %.2f GiB allocated", peak)

        steps = {"probes": trace.probes, "loss_trajectory": trace.losses}
        return {**steps, "val_acc": val_acc, "n_steps": trainer.step_count}

    def _meta(self) -> dict[str, Any]:
        """Record the training profile, probe grids and execution environment."""
        cfg = self._cfg
        protocol = cfg.protocol
        meta = {k: getattr(protocol, k) for k in ("model", "dataset", "pretrained")}

        meta["batch_size"] = protocol.training.batch_size
        meta["damping"] = protocol.damping
        meta["lr"] = param_ops.SECOND_ORDER_LR
        meta["fisher_type"] = protocol.fisher_type
        meta["kfac_refresh_period"] = protocol.kfac_refresh_period

        meta["probe_steps"] = list(cfg.probe_steps)
        meta["t_grid"] = sorted(cfg.t_grid)
        meta["kink_t_grid"] = sorted(cfg.kink_t_grid)
        meta["tolerance"] = cfg.tolerance
        meta["n_lanczos_iter"] = cfg.n_lanczos_iter

        meta["step_source"] = cfg.step_source
        meta["seeds"] = list(protocol.training.seeds)
        return {**meta, **environment_block()}


def build_config(args: argparse.Namespace) -> Exp11Config:
    """Override the training schedule and probe settings independently."""

    base = Exp11Config.b1_cars() if args.profile == "b1" else Exp11Config.b1_mlp()
    training = override(
        base.protocol.training, seeds=args.seeds, batch_size=args.batch_size
    )
    protocol = override(base.protocol, training=training, damping=args.damping)

    probes = ("probe_steps", "tolerance", "n_lanczos_iter", "step_source")
    return override(base, protocol=protocol, **{k: getattr(args, k) for k in probes})


SPEC = Experiment(
    name="exp11",

    build_config=build_config,
    run=Exp11Runner,
    default_output_dir=lambda args: f"results/exp11_{args.profile}",
)
