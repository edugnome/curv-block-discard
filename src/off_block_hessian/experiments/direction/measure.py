"""Build residual corrections on batch A and evaluate fixed displacements.

P and S differ in the coupling and basis draws. M uses P's draws but selects
pairs by off-diagonal mass. All three use the same native residual map.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from off_block_hessian.corrections import overlay
from off_block_hessian.corrections.safeguard import model_value
from off_block_hessian.corrections.subspace import Degenerate, build_control, norm

from .. import causal_diagnostics as cd
from .. import config, param_ops
from .. import residual_ablation as ra
from ..training_comparison import build_model
from . import require

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from off_block_hessian.hessian.param_space import ParamCurvature

SEEDS = (101, 102, 103, 104, 105)
STEPS = (20, 60, 200)

ARMS = ("theta", "base", "full", "rest", "ctrl_U") + (
    "rest_F", "base_scaled", "full_B", "off"
)
GATED = ("full", "rest", "rest_F", "full_B")


@dataclass(frozen=True)
class PairedDraw:
    """Primary corrections and their own scale factors for evaluation on S's graph."""

    deltas: dict[str, Tensor]
    scales: dict
    reverse: bool = False


def roster(seed: int) -> tuple[int, ...]:
    """The technical run stops after two captures; each study seed has three."""
    require(seed in (*SEEDS, 9001), f"Unregistered training seed: {seed}")
    return STEPS[:2] if seed == 9001 else STEPS


def safe_load(path: Path, digest: str) -> dict:
    """Check the file digest before deserialising tensors on the CPU."""
    require(cd.file_sha256(path) == digest, f"Tensor hash mismatch: {path.name}")
    return torch.load(path, weights_only=True, map_location="cpu")


def same_runtime(a: dict, b: dict) -> bool:
    """Compare random generator states as well as arithmetic flags."""
    return a.keys() == b.keys() and all(
        torch.equal(v, b[k]) if torch.is_tensor(v) else v == b[k] for k, v in a.items()
    )


def to_space(data: dict, device: torch.device) -> overlay.OverlaySubspace:
    """Restore basis columns as slices and values, keeping the basis sparse."""
    pairs = tuple(map(tuple, data["pairs"]))
    columns = tuple(
        (slice(a["start"], a["stop"]), a["values"]) for a in data["columns"]
    )

    spectrum = data["eigenvalues"], data["eigenvectors"]
    space = overlay.OverlaySubspace(pairs, columns, data["transform"], data["dim"], *spectrum)
    return cd._subspace_to(space, device)


def check_payload(
    p: dict, seed: int, step: int, profile: config.DirectionProfile = config.ORIGINAL_DIRECTION
) -> config.Exp7Config:
    """Check the pre-update batch, K-FAC settings and group-major vector layout."""
    identity = p["seed"], p["step"], p["phase"], p["trajectory"]
    expected = seed, step, cd.PHASE, "new_plain_kfac_d0_only"

    require(identity == expected, f"Expected capture {expected}, found {identity}")
    cfg = cd._config_from_payload(p)
    model = cfg.model, cfg.num_classes, cfg.dataset
    target = profile.model, profile.num_classes, profile.dataset
    require(model == target and cfg.pretrained, f"Expected {target}, found {model}")

    batch = cfg.training.batch_size == 64 and cfg.augment and cfg.image_size == 224
    fisher = cfg.fisher_type == "mc" and cfg.kfac_refresh_period == 20
    damping = cfg.damping == 1.0 and not cfg.damping_adapt
    require(batch and fisher and damping, f"Invalid K-FAC settings: {seed}/{step}")

    x, y = p["x"], p["y"]
    require(x.shape == (64, 3, 224, 224) and x.dtype == torch.float32, "Image layout")
    require(y.shape == (64,) and y.dtype == torch.long, "Label layout")
    require(bool(((y >= 0) & (y < profile.num_classes)).all()), "Invalid class index")

    groups = tuple(r["group"] for r in p["layout"])
    require(groups == ra.GROUPS and all(p["modes"].values()), "Layout or training mode")

    for key in ("g0", "d0"):
        vector = p[key]
        valid = vector.shape == (profile.parameters,) and vector.dtype == torch.float32
        require(valid, f"Invalid {key} layout")

    cd._finite(x, p["loss0"], p["g0"], p["d0"])
    return cfg


@contextmanager
def restored(p: dict, device: torch.device) -> Iterator[Any]:
    """Restore the training state and prevent trials changing buffers or RNGs."""
    original = cd.execution_state(device)

    with cd.isolated_execution(p["runtime"], device=device):
        cfg = replace(cd._config_from_payload(p), pretrained=False)
        model = build_model(cfg).to(device)
        cd.restore_model(model, p)

        def unchanged() -> bool:
            """BatchNorm buffers and per-module training modes matter as much as weights."""
            modes = all(m.training == p["modes"][n] for n, m in model.named_modules())
            tensors = model.state_dict().items()
            return modes and all(torch.equal(t.cpu(), p["state_dict"][k]) for k, t in tensors)

        require(unchanged(), "Incomplete state restoration")
        with cd.isolated_execution(p["runtime"], device=device):
            backend = cd.execution_state(device)["backend"]
            require(backend == p["runtime"]["backend"], "Arithmetic settings changed")
            yield model

        require(unchanged(), "Changed weights, modes or buffers")

    require(same_runtime(original, cd.execution_state(device)), "Changed RNG or arithmetic flags")


def checked_solve(
    space: overlay.OverlaySubspace, split: dict, d: Tensor, hd: Tensor, g: Tensor
) -> dict[str, Tensor]:
    """Apply one native inverse to the full residual and its two summands."""

    solver = overlay.CoupleFacOverlay(rank=4, n_power_iter=8, damping=1.0, max_pairs=3)
    solved = ra.corrections(split, space, solver, d, hd, g)
    return {k: solved[k]["delta"] for k in ra.ARMS}


def check_sum(ds: dict[str, Tensor]) -> dict[str, float]:
    """Bound the additive error relative to both summands, even near cancellation."""
    err = norm(ds["full"] - ds["rest"] - ds["off"])
    scale = norm(ds["rest"]) + norm(ds["off"])
    require(math.isfinite(err) and err <= 1e-6 + 1e-4 * scale, "Correction additivity")
    return {"error": err, "summands": scale}


def check_hvp(geo: dict, hd: Tensor) -> None:
    """Compare the sum of masked products with Hd as vectors."""
    ref = norm(hd)
    observed = geo["split_checks"]["masked_sum"]["absolute_error"]
    require(math.isfinite(ref) and observed <= 1e-6 + 1e-3 * ref, "Masked HVP mismatch")
    geo["hd_norm"] = ref


def scales(d: Tensor, ds: dict[str, Tensor]) -> dict:
    """Match correction radii in native precision; scale the base by total length."""
    f, b = (float(ds[k].norm()) for k in ("full", "rest"))
    nd = float(d.norm())
    require(min(f, b, nd) > 0, "Zero scaling denominator")

    lengths = dict(full_B=b / f, rest_F=f / b)
    lengths["base_scaled"] = float((d + ds["full"]).norm()) / nd
    return dict(lengths, shorter="full" if f <= b else "rest")


def rays(
    d: Tensor, ds: dict[str, Tensor], order: tuple[str, ...] = ARMS
) -> Iterator[tuple[str, Tensor]]:
    """Yield the actual displacements, including the zero and base references."""
    scale = scales(d, ds)

    for arm in order:
        if arm == "theta":
            yield arm, torch.zeros_like(d)
        elif arm == "base":
            yield arm, d

        elif arm == "base_scaled":
            yield arm, d * scale[arm]
        elif arm in ("full_B", "rest_F"):
            yield arm, d + ds[arm.split("_")[0]] * scale[arm]

        else:
            yield arm, d + ds[arm]


def gate(n: float, n0: float, m: float, m0: float, loss: float, base: float) -> dict:
    """Test total length, damped model and batch A loss in that order."""
    finite = all(map(math.isfinite, (n, n0, m, m0, loss, base)))
    require(finite and n0 > 0, "Invalid gate input")
    return cd._gates(n, n0, m - m0, loss, base, 2.0)


def applied(losses: dict[str, float], gates: dict) -> dict[str, float]:
    """Apply the decision fixed on A, using this batch’s base loss for rejected proposals."""
    return {k: losses[k] if g["accepted"] else losses["base"] for k, g in gates.items()}


def evaluate(
    model: Any, runtime: dict, x: Tensor, y: Tensor,
    d: Tensor, ds: dict[str, Tensor], count: int = 1, arms: tuple[str, ...] = ARMS,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Evaluate every candidate with the same RNG state, reversing alternate reads."""
    before = cd.execution_state(d.device)

    trial = param_ops.trial_loss(
        model, torch.nn.CrossEntropyLoss(), param_ops.group_major_params(model), 1.0
    )(x.to(d.device), y.to(d.device))

    reads = []
    for i in range(count):
        values = {}

        for k, w in rays(d, ds, arms[::-1] if i % 2 else arms):
            with cd.isolated_execution(runtime, device=d.device):
                values[k] = trial(w)
            require(math.isfinite(values[k]) and values[k] >= 0, f"Invalid loss: {k}")

        reads.append(values)

    for k in arms:
        v = [r[k] for r in reads]
        require(max(v) - min(v) <= 1e-5, f"Repetition spread: {k}")

    require(same_runtime(before, cd.execution_state(d.device)), "Trial altered RNG")
    return reads[0], reads


def direct(cur: ParamCurvature, w: Tensor, hd: Tensor | None = None) -> dict:
    """Share one direct Hessian product between the damped and undamped scores."""
    h = cur.hvp(w) if hd is None else hd
    m = model_value(cur.flat_grad, w, h, damping=1.0)
    q = model_value(cur.flat_grad, w, h, damping=0.0)
    length = float(w.norm())

    cd._finite(m, q, length)
    return dict(model=m, undamped=q, norm=length)


def models(
    cur: ParamCurvature, hd: Tensor, d: Tensor, ds: dict[str, Tensor],
    arms: tuple[str, ...] = GATED,
) -> dict:
    """Reuse Hd for the base; each proposal requires a fresh product."""

    result = {}
    for arm, w in rays(d, ds, ("base", *arms)):
        reading = direct(cur, w, hd if arm == "base" else None)
        result[arm] = dict(reading, correction=float((w - d).norm()))
    return result


def decide(values: dict, losses: dict[str, float]) -> dict:
    """Record all three tests for the gated proposals only."""
    base = values["base"]
    flags = {}

    for k, v in values.items():
        if k == "base":
            continue

        lengths = v["norm"], base["norm"]
        scores = v["model"], base["model"]
        flags[k] = gate(*lengths, *scores, losses[k], losses["base"])
    return flags


def extra_forms(
    cur: ParamCurvature, d: Tensor, ds: dict[str, Tensor], paired: PairedDraw
) -> dict:
    """Score S's control and three P endpoints on the same live A graph."""
    times = {}
    prior = {}

    def timestamp() -> float:
        """Include device work in each elapsed time."""
        if d.is_cuda:
            torch.cuda.synchronize(d.device)
        return time.monotonic()

    start = timestamp()
    control = direct(cur, d + ds["ctrl_U"])
    times["S_ctrl_U"] = timestamp() - start

    # Keep only one archived vector on the accelerator at a time.
    for arm in ("ctrl_U", "full", "rest_F"):
        start = time.monotonic()
        v = paired.deltas["rest" if arm == "rest_F" else arm].to(d.device)
        if arm == "rest_F":
            v = v * paired.scales[arm]

        prior[arm] = direct(cur, d + v)
        del v
        times["P_" + arm] = timestamp() - start

    return dict(control_model=control, P_direct=prior, extra_seconds=times)


def _products(space: overlay.OverlaySubspace, paired: bool) -> dict:
    """Count Hessian–vector products per direction, even when evaluated in batches."""
    counts = dict(masked_and_base=7, power_and_basis=68 * len(space.pairs))
    counts.update(reduced=len(space.eigenvalues), models=len(GATED), block_probes=210)

    if paired:
        counts["extra"] = 4
    return counts


def _corrections(bundle: dict, geo: dict) -> tuple[overlay.OverlaySubspace, Tensor, dict, dict]:
    """Retain projected residuals but release the large split before further HVPs."""
    space = bundle.pop("subspace")
    if space is None:
        raise Degenerate("No selected subspace")

    hd = bundle.pop("hd0")
    check_hvp(geo, hd)
    ds = {k: bundle["solved"][k]["delta"] for k in ra.ARMS}
    projections = {k: space.project(bundle["split"][k]) for k in ra.ARMS}
    return space, hd, ds, projections


def _measure_a(
    model: Any, p: dict, d: Tensor, ds: dict, repeats: int, reverse: bool
) -> tuple[dict, list, dict | None]:
    """Read losses on A and report the reverse-order read separately as a QC check."""
    args = model, p["runtime"], p["x"], p["y"], d, ds
    losses, reads = evaluate(*args, repeats)

    require(abs(losses["theta"] - p["loss0"]) <= 1e-4, "Undisplaced loss mismatch")
    if not reverse:
        return losses, reads, None

    start = time.monotonic()
    rev, _ = evaluate(*args, 1, ARMS[::-1])
    spread = max(abs(rev[k] - losses[k]) for k in ARMS)
    require(spread <= 1e-5, "Reverse loss spread")
    elapsed = time.monotonic() - start

    return losses, reads, dict(losses=rev, spread=spread, seconds=elapsed, role="QC only")


def construct(
    p: dict, device: torch.device, repeats: int, *,
    pair_rule: overlay.PairRule = "coupling", paired: PairedDraw | None = None,
    reference: dict | None = None,
) -> tuple[dict, dict]:
    """Construct once on A. Paired inputs select the independent sensitivity streams."""

    require(pair_rule in ("coupling", "mass"), f"Unknown pair rule: {pair_rule}")
    if paired is not None:
        require(pair_rule == "coupling" and repeats == 1, "Invalid paired protocol")

    if (pair_rule == "mass") != (reference is not None):
        raise ValueError("Only mass ranking requires a primary probe reference")
    if reference is not None and not reference.get("probe_layout"):
        raise ValueError("Cannot repeat a primary draw without its probe layout")

    draw = "primary" if paired is None else "sensitivity"
    with restored(p, device) as model:
        d = p["d0"].to(device)
        cfg = cd._config_from_payload(p)

        cur, bundle, geo = ra._geometry(
            model, p, cfg, draw, pair_rule=pair_rule, reference=reference
        )

        geo["probe_layout"] = ra._draws(cur)
        space, hd, ds, projections = _corrections(bundle, geo)
        del bundle

        geo["additivity"] = check_sum(ds)
        values = models(cur, hd, d, ds)
        del hd

        if paired is None:
            del cur
        ds["ctrl_U"], qc = build_control(space, d, ds["full"], ds["rest"])

        extra = {}
        if paired is not None:
            extra = extra_forms(cur, d, ds, paired)
            del cur

        reverse = paired is not None and paired.reverse
        losses, reads, repeat = _measure_a(model, p, d, ds, repeats, reverse)
        gates = decide(values, losses)
        if paired is not None:
            extra["repeat"] = repeat

        data = dict(subspace=cd._subspace_payload(space), deltas=ds, projections=projections)
        geo["hvp"] = _products(space, paired is not None)
        record = dict(reads=reads, geometry=geo, control=qc, models=values, gates=gates)
        record.update(scales=scales(d, ds), spectrum=space.eigenvalues.tolist(), **extra)
    return record, data
