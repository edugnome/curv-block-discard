"""Compare first- and second-order updates on a shared classification task.

K-FAC and EKFAC use their own factor refresh schedules. With a finite coupling
threshold, the selected block pairs and their joint subspace are refreshed
on measurement steps. Between measurements the correction uses the cached
systems but a fresh gradient and Hessian product. An infinite threshold gives
the uncorrected step.

At each measurement, compare the damped quadratic, the observed change on
the same minibatch and a truncated Newton-CG solve. Optional damping updates
use the base step's reduction ratio alone. The validation batch for Phi stays
fixed across methods and seeds.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Callable

# isort: split

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from off_block_hessian.corrections import Damping, kfac_adapter
from off_block_hessian.corrections.optimizer import CoupleFacOptimizer, StepReport
from off_block_hessian.corrections.overlay import CoupleFacOverlay
from off_block_hessian.corrections.safeguard import LossAt, model_value
from off_block_hessian.corrections.types import HessianOracle, Pair

# isort: split

from off_block_hessian.hessian import ParamBlockEstimator, ParamGroupedModel
from off_block_hessian.hessian.memory import run_peak_allocated
from off_block_hessian.hessian.types import LayerID

from . import data, param_ops
from .cli import Experiment, override
from .config import Exp7Config, TrainingConfig
from .models import SegmentedMLP, SegmentedResNet18, SegmentedResNet50
from .phi import measure_phi

# isort: split

from .protocol import sample_hessian_batch
from .provenance import META_KEY, provenance
from .training import StepCtx, Trainer
from .utils import deterministic_mode, set_seed

logger = logging.getLogger(__name__)
_ADAM_LR = 1e-3
_NEWTON_CG_ITERS = 20
_SPLIT_SEED = 0

_MLP_IN_DIM = 64
_EPS_DENOM_TOL = 1e-12


def _damping_of(cfg: Exp7Config) -> Damping:
    """Share one fixed or adaptive damping value across all solves in a run."""

    return Damping(
        cfg.damping, cfg.damping_factor, cfg.damping_bounds, adapt=cfg.damping_adapt
    )


@dataclass(frozen=True)
class NewtonCGSolve:
    """Truncated direction, number of products and exit on non-positive curvature."""

    direction: Tensor
    n_iter: int
    negative_curvature: bool


def _newton_cg(
    grad: Tensor,
    hvp: HessianOracle,

    *,
    damping: float,
    max_iter: int,
    tol: float = 1e-6,
) -> NewtonCGSolve:
    """Solve (H + λI)d = −g, stopping when pᵀ(H + λI)p is non-positive.

    Use the negative gradient when truncation occurs before the first iterate.
    With an indefinite Hessian, the truncated step serves as a trial direction
    and may differ from a minimiser of the model.
    """

    b = -grad
    d = torch.zeros_like(grad)
    r = b.clone()
    p = r.clone()
    rs = float(r.dot(r))

    if rs <= tol * tol:
        return NewtonCGSolve(d, 0, False)

    n_iter = 0
    negative = False
    for _ in range(max_iter):
        n_iter += 1
        ap = hvp(p) + damping * p

        pap = float(p.dot(ap))

        if pap <= 0.0:
            negative = True
            if float(d.norm()) == 0.0:
                d = b
            break

        alpha = rs / pap
        d = d + alpha * p
        r = r - alpha * ap
        rs_new = float(r.dot(r))

        if rs_new <= tol * tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new

    return NewtonCGSolve(d, n_iter, negative)


@dataclass
class MethodTrace:
    """Cumulative counts and periodic measurements for one training trajectory.

    The HVP count includes the optimiser, safeguard and reference solves but
    excludes block-local Hutchinson probes. Only actual proposals contribute
    to the acceptance rate. Damping entries give the value after each update.
    """

    n_hvp: int = 0
    n_proposed: int = 0
    n_accepted: int = 0
    n_reject: int = 0
    n_refresh_failed: int = 0

    n_newton_solves: int = 0
    n_newton_negative_curvature: int = 0
    n_reject_by: dict[str, int] = field(
        default_factory=lambda: {"ratio": 0, "model": 0, "loss": 0}
    )

    model_decrease: list[dict[str, Any]] = field(default_factory=list)
    cross_term: list[dict[str, Any]] = field(default_factory=list)
    damping_trajectory: list[tuple[int, float]] = field(default_factory=list)

    def counting(self, hvp: HessianOracle) -> HessianOracle:
        """Count products supplied by the exact Hessian oracle."""

        def counted(z: Tensor) -> Tensor:
            """Charge this product to the current trajectory."""
            self.n_hvp += 1
            return hvp(z)

        return counted

    def newton_solve(self, solve: NewtonCGSolve) -> NewtonCGSolve:
        """Count a solve and whether it stopped on non-positive curvature."""
        self.n_newton_solves += 1
        self.n_newton_negative_curvature += int(solve.negative_curvature)
        return solve

    def damping_update(
        self, step: int, damping: Damping, m0: float, actual: float
    ) -> float:
        """Log the next damping value and return the actual-to-predicted reduction."""
        rho = damping.update(m0, actual)
        self.damping_trajectory.append((step, damping.value))

        return rho

    def record_decision(self, report: StepReport) -> None:
        """Count verdicts only on steps with at least one selected pair."""
        if report.n_selected_pairs <= 0:
            return

        self.n_proposed += 1

        if report.decision.accepted:
            self.n_accepted += 1
        else:
            self.n_reject += 1
            self.n_reject_by[report.decision.rejected_by or "model"] += 1

    def summary(self, accept_rates: list[float]) -> dict[str, Any]:
        """Combine the epoch acceptance rates with cumulative counts and step records."""
        safeguard = {
            "accept_rate_per_epoch": accept_rates,
            "n_proposed": self.n_proposed,
        }

        safeguard["n_reject"] = self.n_reject
        safeguard["n_reject_by"] = dict(self.n_reject_by)
        safeguard["n_refresh_failed"] = self.n_refresh_failed

        newton = {
            "n_solves": self.n_newton_solves,
            "n_negative_curvature": self.n_newton_negative_curvature,
        }

        summary: dict[str, Any] = {"safeguard": safeguard, "newton_cg": newton}
        summary["model_decrease"] = self.model_decrease
        summary["cross_term"] = self.cross_term
        summary["damping_trajectory"] = self.damping_trajectory
        return summary


def _cross_term_ratios(
    hvp: HessianOracle, d0: Tensor, block_ranges: dict[LayerID, slice]
) -> tuple[dict[Pair, float], dict[LayerID, float]]:
    """Measure ||H_vw d₀_w|| / ||H_vv d₀_v|| with one product per source block.

    Return the diagonal norms as well. A negligible denominator gives NaN.
    """
    images: dict[LayerID, Tensor] = {}

    for w, sw in block_ranges.items():
        masked = torch.zeros_like(d0)
        masked[sw] = d0[sw]
        images[w] = hvp(masked)

    ratios: dict[Pair, float] = {}
    denoms: dict[LayerID, float] = {}
    for v, sv in block_ranges.items():
        denom = images[v][sv].norm().item()
        denoms[v] = denom

        for w in block_ranges:
            if w == v:
                continue
            num = images[w][sv].norm().item()
            ratios[(v, w)] = num / denom if denom >= _EPS_DENOM_TOL else math.nan

    return ratios, denoms


def _coupling_at(coupling: dict[Pair, float], v: LayerID, w: LayerID) -> float:
    """Look up symmetric coupling for a directed ratio, or NaN if unmeasured."""
    return coupling.get((v, w), coupling.get((w, v), math.nan))


def _measure_newton(
    trace: MethodTrace, grad: Tensor, hvp: HessianOracle, lam: float
) -> tuple[Tensor, float, dict[str, Any]]:
    """Evaluate the reference model, excluding its final product from the solve cost."""
    before = trace.n_hvp
    result = _newton_cg(grad, hvp, damping=lam, max_iter=_NEWTON_CG_ITERS)

    d = trace.newton_solve(result).direction
    count = trace.n_hvp - before
    value = model_value(grad, d, hvp(d), damping=lam)

    diagnostics: dict[str, Any] = {
        "n_hvp_newton": count,
        "newton_negative_curvature": result.negative_curvature,
    }
    return d, value, diagnostics


def _record_payoff(
    trace: MethodTrace,
    step: int,
    grad: Tensor,

    hvp: HessianOracle,
    report: StepReport,
    block_ranges: dict[LayerID, slice],
    coupling: dict[Pair, float],

    *,
    damping: Damping,
    loss_at: LossAt,
) -> None:
    """Compare the base, proposed and accepted steps with Newton-CG on one batch.

    Reuse the safeguard's trial loss when available. The comparison uses the
    current damping; the base step's reduction sets damping for the next step.
    """

    decision = report.decision
    lam = float(damping)
    with deterministic_mode():
        _, value, newton = _measure_newton(trace, grad, hvp, lam)
        ratios, denoms = _cross_term_ratios(hvp, report.d0, block_ranges)

        loss_theta = loss_at(torch.zeros_like(report.d0))
        loss_d0 = decision.loss_d0
        if math.isnan(loss_d0):
            loss_d0 = loss_at(report.d0)

    rho = trace.damping_update(step, damping, decision.m0, loss_theta - loss_d0)
    entry: dict[str, Any] = {"step": step, "damping": lam, "rho": rho}
    entry["m_kfac"] = decision.m0
    entry["m_overlay"] = decision.m1 if decision.accepted else decision.m0
    entry["m_proposal"] = decision.m1

    entry["m_newton"] = value
    entry.update(norm_d0=decision.norm_d0, norm_d1=decision.norm_d1)
    entry.update(loss_theta=loss_theta, loss_d0=loss_d0, loss_d1=decision.loss_d1)
    entry.update(accepted=decision.accepted, rejected_by=decision.rejected_by)
    entry["n_pairs"] = report.n_selected_pairs

    entry.update(newton)
    trace.model_decrease.append(entry)

    pairs = {
        f"{v}->{w}": {"eps": eps, "coupling": _coupling_at(coupling, v, w)}
        for (v, w), eps in ratios.items()
    }
    trace.cross_term.append({"step": step, "pairs": pairs, "denom": denoms})


def _preconditioner(
    model: ParamGroupedModel,
    loss_fn: nn.Module,

    cfg: Exp7Config,
    kind: str,
    damping: Damping,
) -> kfac_adapter.CurvlinopsKFACProvider | kfac_adapter.CurvlinopsEKFACProvider:
    """Choose the factorisation and its refresh period independently of the overlay."""

    fisher = cfg.fisher_type
    ekfac = kind == "ekfac"

    provider = (
        kfac_adapter.CurvlinopsEKFACProvider
        if ekfac
        else kfac_adapter.CurvlinopsKFACProvider
    )

    period = cfg.ekfac_refresh_period if ekfac else cfg.kfac_refresh_period

    return provider(
        model, loss_fn, damping=damping, fisher_type=fisher, refresh_period=period
    )


def build_couplefac_hook(
    model: ParamGroupedModel,
    cfg: Exp7Config,
    *,
    tau: float,

    kind: str = "kfac",
    seed: int,
    device: torch.device,
    trace: MethodTrace,
) -> Callable[[StepCtx], None]:
    """Apply a K-FAC or EKFAC step, optionally with a safeguarded correction.

    The subspace uses a dedicated per-seed generator. Coupling probes use the
    training generator and run only at a refresh with an active correction.
    """

    loss_fn = nn.CrossEntropyLoss()
    damping = _damping_of(cfg)
    provider = _preconditioner(model, loss_fn, cfg, kind, damping)
    params = param_ops.group_major_params(model)
    lr = param_ops.SECOND_ORDER_LR

    overlay = CoupleFacOverlay(
        cfg.overlay_rank, cfg.overlay_n_power_iter, damping, cfg.overlay_max_pairs
    )

    optimizer = CoupleFacOptimizer(
        provider, overlay, tau=tau, tr_ratio=cfg.tr_ratio, params=params, lr=lr
    )

    estimator = ParamBlockEstimator(
        model, loss_fn, n_probes=cfg.coupling_n_probes_online
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    loss_at = param_ops.trial_loss(model, loss_fn, optimizer.params or [], optimizer.lr)

    overlay_active = math.isfinite(tau)
    period = max(1, cfg.measure_period)
    last_coupling: dict[Pair, float] = {}

    def hook(ctx: StepCtx) -> None:
        """Evaluate every product before changing the parameters."""
        nonlocal last_coupling
        provider.update(ctx.x, ctx.y)
        if isinstance(provider, kfac_adapter.CurvlinopsEKFACProvider):
            trace.n_refresh_failed = provider.n_refresh_failed

        cur = estimator.curvature(ctx.x, ctx.y)
        hvp = trace.counting(cur.hvp)
        measuring = ctx.step % period == 0
        if overlay_active and measuring:
            last_coupling = cur.coupling()

        coupling = last_coupling if overlay_active else {}
        loss_here = loss_at(ctx.x, ctx.y)

        grad = cur.flat_grad
        problem = grad, hvp, coupling
        report = optimizer.compute_direction(
            *problem, refresh=measuring, generator=generator, loss_at=loss_here
        )

        trace.record_decision(report)

        if measuring:
            measured = grad, hvp, report, provider.block_ranges(), coupling
            _record_payoff(
                trace, ctx.step, *measured, damping=damping, loss_at=loss_here
            )

        optimizer.apply(report.direction)
        del cur

    return hook


def build_newton_cg_hook(
    model: ParamGroupedModel,
    cfg: Exp7Config,

    *,
    device: torch.device,
    trace: MethodTrace,
) -> Callable[[StepCtx], None]:
    """Train with truncated Newton-CG and measure the same solve at each refresh."""

    loss_fn = nn.CrossEntropyLoss()
    damping = _damping_of(cfg)
    estimator = ParamBlockEstimator(model, loss_fn, n_probes=cfg.coupling_n_probes)
    params = param_ops.group_major_params(model)

    period = max(1, cfg.measure_period)
    lr = param_ops.SECOND_ORDER_LR
    loss_at = param_ops.trial_loss(model, loss_fn, params, lr)

    def measure(ctx: StepCtx, grad: Tensor, hvp: HessianOracle) -> Tensor:
        """Adapt damping from the Newton step's own loss reduction."""
        lam = float(damping)

        with deterministic_mode():
            d, value, newton = _measure_newton(trace, grad, hvp, lam)
            loss_here = loss_at(ctx.x, ctx.y)
            loss_theta = loss_here(torch.zeros_like(d))
            loss_newton = loss_here(d)

        change = loss_theta - loss_newton
        rho = trace.damping_update(ctx.step, damping, value, change)

        entry: dict[str, Any] = {"step": ctx.step, "damping": lam, "rho": rho}

        entry.update(
            m_newton=value,
            loss_theta=loss_theta,
            loss_newton=loss_newton,
        )

        trace.model_decrease.append({**entry, **newton})

        return d

    def hook(ctx: StepCtx) -> None:
        """Count every solve but evaluate trial losses only at measurement steps."""
        cur = estimator.curvature(ctx.x, ctx.y)
        hvp = trace.counting(cur.hvp)

        if ctx.step % period == 0:
            direction = measure(ctx, cur.flat_grad, hvp)

        else:
            solve = _newton_cg(
                cur.flat_grad, hvp, damping=float(damping), max_iter=_NEWTON_CG_ITERS
            )
            direction = trace.newton_solve(solve).direction

        param_ops.apply_flat(params, direction, lr)
        del cur

    return hook


def build_loaders(cfg: Exp7Config) -> tuple[DataLoader, DataLoader]:
    """Keep the split fixed across optimisers and training seeds."""
    size = cfg.training.batch_size

    if cfg.dataset == "stanford_cars":
        return data.get_stanford_cars_loaders(
            size, image_size=cfg.image_size, augment=cfg.augment, seed=_SPLIT_SEED
        )

    if cfg.dataset == "cifar10":
        return data.get_cifar10_image_loaders(size)
    if cfg.dataset == "cifar100":
        return data.get_cifar100_loaders(size)

    if cfg.dataset == "synthetic":
        return data.get_synthetic_classification_loaders(
            size, in_dim=_MLP_IN_DIM, num_classes=cfg.num_classes
        )

    if cfg.dataset == "imagenet32":
        return data.get_imagenet32_loaders(size, augment=cfg.augment)
    raise ValueError(f"unknown dataset {cfg.dataset!r}")


def build_model(
    cfg: Exp7Config, *, imagenet_weights: str | None = None
) -> SegmentedResNet18 | SegmentedMLP:
    """Build the classifier with the requested initialisation.

    ResNet-50 uses the profile’s pretrained flag. ResNet-18 starts from scratch
    by default; pretraining requires an explicit compatible ImageNet weight set.
    """
    if imagenet_weights is not None:
        expected = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}

        if not cfg.pretrained or expected.get(cfg.model) != imagenet_weights:
            raise ValueError("weights incompatible with backbone or training profile")
    if cfg.model == "resnet50":
        return SegmentedResNet50(num_classes=cfg.num_classes, pretrained=cfg.pretrained)

    if cfg.model == "resnet18":
        return SegmentedResNet18(
            num_classes=cfg.num_classes, pretrained=imagenet_weights is not None
        )

    if cfg.model == "mlp":
        return SegmentedMLP(in_dim=_MLP_IN_DIM, num_classes=cfg.num_classes)
    raise ValueError(
        f"unknown model {cfg.model!r}; expected 'resnet50', 'resnet18', or 'mlp'"
    )


def _has_overlay(method: str) -> bool:
    """Identify the methods that test cross-block corrections."""
    return method.endswith("+overlay")


def _epochs_planned(training: TrainingConfig, steps_per_epoch: int) -> int:
    """Count complete and partial epochs under the step budget."""
    if training.max_steps is None:
        return training.epochs
    return min(training.epochs, math.ceil(training.max_steps / max(1, steps_per_epoch)))


def _epochs_to_target(curve: list[float], target: float) -> int | None:
    """Find the first epoch reaching the target, counting from one."""
    for epoch, acc in enumerate(curve, start=1):
        if acc >= target:
            return epoch
    return None


def aggregate_method(per_seed: dict[str, Any], target: float) -> dict[str, Any]:
    """Average final accuracy over all seeds and time to target over successes only."""
    finals = [payload["final_acc"] for payload in per_seed.values()]
    epochs = (payload["epochs_to_target"] for payload in per_seed.values())
    reached = [epoch for epoch in epochs if epoch is not None]

    summary = {"seeds": per_seed, "target_acc": target}
    summary["final_acc_mean"] = float(np.mean(finals))
    summary["final_acc_std"] = float(np.std(finals))

    summary["epochs_to_target_mean"] = float(np.mean(reached)) if reached else None
    summary["n_reached_target"] = len(reached)
    summary["n_seeds"] = len(per_seed)
    return summary


@dataclass
class _EpochSeries:
    """Validation curves and per-epoch increments of the cumulative step counters."""

    accuracy: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    wall: list[float] = field(default_factory=list)
    hvps: list[int] = field(default_factory=list)
    accept_rates: list[float] = field(default_factory=list)

    prev_hvp: int = 0
    prev_accepted: int = 0
    prev_proposed: int = 0

    def record_cost(self, trace: MethodTrace, elapsed: float) -> None:
        """Track training time alone and leave acceptance undefined for zero proposals."""
        self.wall.append(elapsed)
        proposed = trace.n_proposed - self.prev_proposed
        accepted = trace.n_accepted - self.prev_accepted
        self.hvps.append(trace.n_hvp - self.prev_hvp)

        self.accept_rates.append(accepted / proposed if proposed > 0 else math.nan)
        self.prev_hvp = trace.n_hvp
        self.prev_accepted = trace.n_accepted
        self.prev_proposed = trace.n_proposed

    def summary(self, cfg: Exp7Config, n_steps: int) -> dict[str, Any]:
        """Report validation performance alongside the work per epoch."""
        final = self.accuracy[-1] if self.accuracy else math.nan
        target = _epochs_to_target(self.accuracy, cfg.target_acc)
        result: dict[str, Any] = {"val_acc": self.accuracy, "val_loss": self.losses}
        result.update(final_acc=final, epochs_to_target=target, n_steps=n_steps)

        result["hessian_batch_size"] = cfg.hessian_batch_size
        result["wall_sec_per_epoch"] = self.wall
        result["hvp_per_epoch"] = self.hvps
        return result


class Exp7Runner:
    """Compare optimisers on one validation split and one fixed Phi batch."""

    def __init__(self, config: Exp7Config, device: torch.device) -> None:
        """Choose the classification task and training device."""
        self._cfg = config
        self._device = device

    def run(self) -> dict[str, Any]:
        """Initialise a fresh model and training workers for each method and seed."""
        cfg = self._cfg

        _, val_loader = build_loaders(cfg)
        phi_batch = sample_hessian_batch(
            val_loader, cfg.hessian_batch_size, self._device
        )
        results: dict[str, Any] = {META_KEY: provenance(cfg, experiment="exp7")}

        for method in cfg.methods:
            per_seed = {}
            for seed in cfg.training.seeds:
                logger.info("Method %s, seed %d", method, seed)
                set_seed(seed, deterministic=cfg.training.deterministic)

                train_loader, _ = build_loaders(cfg)
                model = build_model(cfg).to(self._device)
                trace = MethodTrace()
                trainer = self._make_trainer(method, model, seed, trace)

                per_seed[f"seed_{seed}"] = self._train_with_curve(
                    trainer, model, trace, train_loader, val_loader, phi_batch
                )

            results[method] = aggregate_method(per_seed, cfg.target_acc)

        return results

    def _make_trainer(
        self,
        method: str,

        model: SegmentedResNet18 | SegmentedMLP,
        seed: int,
        trace: MethodTrace,
    ) -> Trainer:
        """Choose a built-in optimiser or a second-order update hook."""

        cfg = self._cfg

        if method == "sgd":
            return Trainer(model, replace(cfg.training, optimizer="sgd"), self._device)
        if method == "adam":
            tcfg = replace(cfg.training, optimizer="adam", lr=_ADAM_LR)
            return Trainer(model, tcfg, self._device)

        if method in ("kfac", "kfac+overlay", "ekfac", "ekfac+overlay"):
            tau = cfg.tau if _has_overlay(method) else math.inf
            kind = "ekfac" if method.startswith("ekfac") else "kfac"

            device = self._device
            hook = build_couplefac_hook(
                model, cfg, tau=tau, kind=kind, seed=seed, device=device, trace=trace
            )

        elif method == "newton_cg":
            hook = build_newton_cg_hook(model, cfg, device=self._device, trace=trace)
        else:
            raise ValueError(f"unknown method {method!r}")

        return Trainer(model, cfg.training, self._device, step_hook=hook)

    def _train_with_curve(
        self,
        trainer: Trainer,
        model: SegmentedResNet18 | SegmentedMLP,

        trace: MethodTrace,
        train_loader: DataLoader,
        val_loader: DataLoader,
        phi_batch: tuple[Tensor, Tensor],
    ) -> dict[str, Any]:
        """Measure Phi initially, halfway through the planned epochs and at the end."""

        cfg = self._cfg
        x_phi, y_phi = phi_batch

        def phi_now() -> dict[str, Any]:
            """Measure Phi in evaluation mode using BatchNorm running statistics."""
            model.eval()
            return measure_phi(
                model, x_phi, y_phi, trainer.loss_fn, cfg.coupling_n_probes
            )

        mid_epoch = _epochs_planned(cfg.training, len(train_loader)) // 2
        phi: dict[str, Any] = {"init": phi_now()}
        if mid_epoch == 0:
            phi["mid"] = phi["init"]

        series = _EpochSeries()
        epoch_start = time.perf_counter()

        def record(epoch: int) -> None:
            """Stop the training clock while evaluating the checkpoint."""
            nonlocal epoch_start
            series.record_cost(trace, time.perf_counter() - epoch_start)
            evaluation = trainer.evaluate(val_loader)

            series.accuracy.append(evaluation["test_acc"])
            series.losses.append(evaluation["test_loss"])
            if epoch == mid_epoch:
                phi["mid"] = phi_now()
            epoch_start = time.perf_counter()

        trainer.train(train_loader, checkpoint_epochs=[], on_epoch_end=record)
        if self._device.type == "cuda":
            allocated = run_peak_allocated(self._device) / 2**30
            reserved = torch.cuda.max_memory_reserved(self._device) / 2**30

            logger.info(
                "Peak GPU memory: %.2f GiB allocated, %.2f GiB reserved",
                allocated,
                reserved,
            )

        phi["final"] = phi_now()
        curves = series.summary(cfg, trainer.step_count)
        return {**curves, **trace.summary(series.accept_rates), "phi": phi}


def build_config(args: argparse.Namespace) -> Exp7Config:
    """Keep profile defaults except for explicit training and method options."""
    base = Exp7Config.b1_cars() if args.profile == "b1" else Exp7Config.b1_mlp()
    schedule = ("epochs", "seeds", "batch_size", "lr", "max_steps")
    training = override(base.training, **{k: getattr(args, k) for k in schedule})

    task = ("dataset", "model", "methods", "target_acc")
    correction = ("tau", "overlay_rank", "damping", "measure_period", "tr_ratio")
    options = {k: getattr(args, k) for k in task + correction}

    if args.dataset is not None:
        options["num_classes"] = data.DATASET_NUM_CLASSES[args.dataset]
    if args.damping_adapt:
        options["damping_adapt"] = True
    return override(base, training=training, **options)


SPEC = Experiment(
    name="exp7",

    build_config=build_config,
    run=Exp7Runner,
    default_output_dir=lambda args: f"results/exp7_{args.profile}",
)
