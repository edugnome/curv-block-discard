"""Save the K-FAC state and base step for later evaluation of the candidate updates."""

from __future__ import annotations

import time
from dataclasses import replace
from math import ceil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import training_comparison
from off_block_hessian.hessian.param_space import ParamGroupedModel

from ..config import ORIGINAL_DIRECTION, DirectionProfile, Exp7Config
from . import require
from .batches import TrackedLoader, TrainingPool
from .measure import check_payload, roster
from .records import Run, atomic_json, cost, read, sha, source_digest


def capture_config(
    seed: int, profile: DirectionProfile = ORIGINAL_DIRECTION
) -> Exp7Config:
    """Use the pilot profile with an explicit hook-owned step and finite budget."""
    cfg = Exp7Config.b1_cars()
    count = roster(seed)[-1] + 1

    training = replace(
        cfg.training,
        seeds=[seed],
        epochs=ceil(count / profile.steps_per_epoch),
        max_steps=count,

        lr=1.0,
        scheduler="none",
        weight_decay=0.0,
        momentum=0.0,
    )

    return replace(
        cfg,
        model=profile.model,
        dataset=profile.dataset,
        num_classes=profile.num_classes,

        training=training,
        methods=["kfac"],
    )


def check_prefix(old: Any, new: Any) -> None:
    """Require replayed pre-update snapshots to match previously committed values."""
    if torch.is_tensor(old):
        require(
            old.dtype == new.dtype and torch.equal(old, new), "restarted tensor differs"
        )

    elif isinstance(old, dict):
        require(old.keys() == new.keys(), "restarted schema differs")
        for k in old:
            check_prefix(old[k], new[k])

    elif isinstance(old, (tuple, list)):
        for left, right in zip(old, new, strict=True):
            check_prefix(left, right)
    else:
        require(old == new, "restarted metadata differs")


def capture_dir(job: Run, seed: int, step: int) -> Path:
    """Locate the files for one pre-update training state."""
    return job.run / "captures" / f"seed_{seed}" / f"step_{step:06d}"


def load_state(
    job: Run,
    seed: int,
    step: int,
    info: dict,

    pool: TrainingPool,
    hashes: dict[int, str],
) -> dict:
    """Load a capture and check its saved images against the registered split."""

    p = load_snapshot(job, seed, step, info)
    pool.check_batch(p, info["ids"], hashes)
    return p


def load_snapshot(job: Run, seed: int, step: int, info: dict) -> dict:
    """Verify a frozen training state from its saved tensors and metadata.

    Callers check membership and labels against the training pool or its
    recorded index.
    """
    from off_block_hessian.experiments.provenance import config_to_dict

    root = capture_dir(job, seed, step)
    for key in ("manifest.json", "state.pt", "status.json"):
        path = root / key
        within_run = path.resolve().is_relative_to(job.run.resolve())

        require(
            within_run and not path.is_symlink(),
            f"Invalid snapshot path: {seed}/{step}/{key}",
        )

    manifest_path = root / "manifest.json"
    require(
        sha(manifest_path) == info["manifest_sha256"],
        f"Manifest checksum differs: {seed}/{step}",
    )

    require(
        read(manifest_path)["sha256"] == info["capture_sha256"],
        f"Capture checksum differs: {seed}/{step}",
    )
    p, manifest = cd.load_capture(root)

    check_payload(p, seed, step, job.profile)
    require(
        p["config"] == config_to_dict(capture_config(seed, job.profile)),
        "unexpected active training profile",
    )

    require(
        manifest["state_hashes"]
        == {k: cd.tensor_sha256(v) for k, v in p["state_dict"].items()},
        "state tensors changed",
    )

    require(
        info["gradient_sha256"] == cd.tensor_sha256(p["g0"])
        and info["step_sha256"] == cd.tensor_sha256(p["d0"]),
        "g or d changed",
    )

    return p


def _save_capture(root: Path, payload: dict, provenance: dict) -> dict:
    """Publish the snapshot only when all capture files are available."""
    if root.exists():
        previous, manifest = cd.load_capture(root)

        require(
            manifest["provenance"] == provenance,
            "Existing capture has different provenance",
        )

        check_prefix(previous, payload)
    else:
        temporary = root.with_name(f".{root.name}-{time.time_ns()}")
        cd.write_capture(temporary, payload, provenance=provenance)
        temporary.rename(root)

    path = root / "manifest.json"
    identity = dict(capture_sha256=read(path)["sha256"], manifest_sha256=sha(path))
    identity["gradient_sha256"] = cd.tensor_sha256(payload["g0"])
    identity["step_sha256"] = cd.tensor_sha256(payload["d0"])

    return dict(identity, ids=payload["ids"], backend=payload["runtime"]["backend"])


def _provider(model: ParamGroupedModel, cfg: Exp7Config) -> CurvlinopsKFACProvider:
    """Use the configured Fisher estimator and reject factor inversion failures."""

    return CurvlinopsKFACProvider(
        model,
        nn.CrossEntropyLoss(),

        damping=cfg.damping,
        fisher_type=cfg.fisher_type,
        refresh_period=cfg.kfac_refresh_period,
        fail_on_fallback=True,
    )


def capture(job: Run, seed: int, out: Path) -> None:
    """Run plain K-FAC and save the pre-update states in this trajectory’s roster."""
    from off_block_hessian.experiments.provenance import config_to_dict
    from off_block_hessian.experiments.training import Trainer
    from off_block_hessian.experiments.utils import set_seed

    start = time.monotonic()
    steps = roster(seed)
    cfg = capture_config(seed, job.profile)
    pool, hashes = job.data()

    cache = Path(job.paths["torch"]) / "hub"
    weight = cache / "checkpoints" / job.profile.checkpoint
    require(sha(weight) == job.profile.weight_sha256, "Cached weights changed")
    torch.hub.set_dir(str(cache))

    set_seed(seed, deterministic=cfg.training.deterministic)
    loader = TrackedLoader(pool)
    weights = job.profile.weights
    model = training_comparison.build_model(cfg, imagenet_weights=weights)
    model = model.to(job.device)

    parameters = sum(v.numel() for v in model.parameters())
    require(parameters == job.profile.parameters, "Unexpected parameter count")

    provider = _provider(model, cfg)
    inventory_hash = sha(job.run / "inventory.json")
    identity = dict(input_sha256=inventory_hash, code_sha256=source_digest())

    provenance = dict(
        identity, indexing="zero_based_pre_update", step_size=1.0, workers=2
    )
    states: dict[str, dict] = {}

    def sink(p: dict[str, Any]) -> None:
        """Bind the IDs to the tensors yielded by the training loader."""
        step = p["step"]
        ids = loader.ids.copy()
        p.update(ids=ids, file_sha256=[hashes[i] for i in ids])
        check_payload(p, seed, step, job.profile)

        pool.check_batch(p, ids, hashes)
        root = capture_dir(job, seed, step)
        info = _save_capture(root, p, provenance)
        check_prefix(p, load_state(job, seed, step, info, pool, hashes))

        states[str(step)] = info
        print("Capture verified", seed, step, flush=True)

    hook = cd.build_capture_hook(
        model, cfg, seed=seed, steps=list(steps), sink=sink, provider=provider
    )
    trainer = Trainer(model, cfg.training, job.device, step_hook=hook)

    trainer.train(loader, checkpoint_epochs=[])
    require(
        trainer.step_count == steps[-1] + 1 and tuple(map(int, states)) == steps,
        "Missing captured steps or incorrect training budget",
    )

    require(
        provider.n_refreshes == steps[-1] // cfg.kfac_refresh_period + 1,
        "Unexpected K-FAC refresh count",
    )

    require(source_digest() == identity["code_sha256"], "Source changed during capture")
    metadata = dict(states=states, profile=config_to_dict(cfg), provenance=provenance)
    progress = dict(
        steps=trainer.step_count, refreshes=provider.n_refreshes, strict_inversion=True
    )

    receipt = dict(
        qc="PASS", seed=seed, **progress, **metadata, cost=cost(start, job.device)
    )
    atomic_json(out, receipt)
