"""Run the direction kernels for a single training trajectory outside the full campaign."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.records.sensitivity import Trajectory, check_tensor
from off_block_hessian.records.sensitivity_inputs import PrimaryState, TrainingIndex

from ..config import DirectionProfile
from ..utils import downloads_allowed
from . import batches, capture, measure, records, require

# isort: split

from . import selection, sensitivity_series, series, verify
from .cli import guard_run


def _device() -> torch.device:
    """Require one allocated GPU and check only the devices visible to this process."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    allocated = visible not in ("", "-1") and "," not in visible
    require(allocated, "Set CUDA_VISIBLE_DEVICES to one allocated GPU")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    require(torch.cuda.device_count() == 1, "Expected one visible CUDA device")
    return torch.device("cuda:0")


def _inputs(job: records.Run, seed: int, data_root: Path, torch_home: Path) -> None:
    """Record the local split, reference design and run-specific input provenance."""
    profile = job.profile
    weight = records.sha(torch_home / "hub/checkpoints" / profile.checkpoint)
    require(weight == profile.weight_sha256, "Cached weights checksum differs")
    code = records.source_digest()

    pool = batches.TrainingPool(data_root, profile)
    images = [Path(path) for path, _ in pool.samples.values()]
    local = all(p.resolve().is_relative_to(data_root) for p in images)
    require(local, "Image outside dataset")

    training: dict = dict(train=pool.train, ids=list(pool.samples))
    training.update(labels=list(pool.labels.values()), sha256=[records.sha(p) for p in images])
    records.atomic_json(job.run / "train-local.json", training)

    paths = dict(data_root=data_root, torch=torch_home)
    local_paths = {k: os.path.relpath(v, job.run) for k, v in paths.items()}
    records.atomic_json(job.run / "local.json", local_paths)
    design = job.run / "design.json"
    records.atomic_json(design, job.design())

    info = dict(scope="independent trajectory", seed=seed, profile=profile.name)
    info.update(registration_schema=records.REGISTRATION_SCHEMA, design_sha256=records.sha(design))
    info.update(source_sha256=code, versions=records.versions(), weight_sha256=weight)

    annotations = records._annotations(data_root, profile.data_key)
    info.update(train_sha256=records.digest(training), annotations_sha256=annotations)
    records.atomic_json(job.run / "inventory.json", info)


def _primary(job: records.Run, seed: int) -> list[PrimaryState]:
    """Train once, commit every primary construction, then prepare and measure B."""
    folder = records.seed_dir(job, seed)
    device = job.gpu()
    records.atomic_json(folder / "device.json", device)
    index = TrainingIndex.load(job, job.check_registration())

    capture.capture(job, seed, folder / "capture.json")
    series.measure_phase(job, seed, "A")
    series.measure_phase(job, seed, "B")
    verify.verify_seed(job, seed)

    cap = records.read(folder / "capture.json")
    states = []
    for step in measure.STEPS:
        meta = cap["states"][str(step)]
        require(meta["backend"] == device["backend"], "Arithmetic settings changed")

        a = records.read(folder / f"{step}-A.json")
        b = records.read(folder / f"{step}-B.json")
        states.append(PrimaryState(job, index, meta, a, b))
    return states


def _sensitivity(run: Trajectory, states: list[PrimaryState]) -> None:
    """Freeze all three new A draws before reading the exact B tensors saved by P."""
    for state in states:
        sensitivity_series.construct(run, state)
        a = run.load(state.a["step"], "A")
        require(a["qc"] == "PASS", f"Degenerate sensitivity draw: {a['key']}")

    run.barrier(create=True)
    for state in states:
        sensitivity_series.transfer(run, state)
    sensitivity_series._verify_trajectory(run, states, final=True)


def _mass(out: Path, state: PrimaryState) -> tuple[Path, dict]:
    """Repeat the primary block probes and rank pairs by mass on A only."""
    sensitivity_series._cleanup(state.job.device)
    start = time.monotonic()
    seed, step = state.a["seed"], state.a["step"]
    name = pairs.label(state.job.profile.name, seed, step)

    folder = records.seed_dir(state.job, seed)
    ref = pairs._reference_state(folder, records.read(folder / "capture.json"), step)
    require(ref["A"] == state.a, "Primary construction changed")
    token = state.b["frozen_a_sha256"]

    root = out / name
    p = state.payload()
    a = selection._construct(state.job, root, p, ref, token, start)
    selection.validate_record(name, ref, a, token)

    obj = records.read_tensor(root, a["factors"])
    verify._check_factors(state.job, obj, p, a, pair_rule="mass")
    return root, a


def _link(root: Path, entry: dict, target: Path) -> None:
    """Verify the tensor file and hard-link the original bytes from the new run."""
    check_tensor(root, entry)
    target.hardlink_to(root / entry["name"])


def _export(
    output: Path, run: Trajectory, state: PrimaryState, mass: tuple[Path, dict] | None
) -> None:
    """Place the state, batches and corrections beside their readings."""
    step = state.a["step"]
    target = output / run.key(step)

    observations = {"P": dict(a=state.a, b=state.b)}
    observations["S"] = dict(a=run.load(step, "A"), b=run.load(step, "B"))
    roots = {"P": state.root, "S": run.heavy(step)}

    if mass is not None:
        roots["M"], a = mass
        observations["M"] = dict(a=a)

    target.mkdir()
    for name in ("manifest.json", "state.pt"):
        (target / name).hardlink_to(state.root / name)

    (target / "batches").mkdir()
    for name in verify.B_NAMES:
        _link(state.root, state.b["batches"][name], target / "batches" / f"{name}.pt")

    (target / "corrections").mkdir()
    for draw, root in roots.items():
        entry = observations[draw]["a"]["factors"]
        _link(root, entry, target / "corrections" / f"{draw}.pt")
    records.atomic_json(target / "observations.json", observations)


def regenerate(
    profile: DirectionProfile, seed: int, data_root: Path, torch_home: Path, output: Path
) -> None:
    """Reserve a fresh output tree for one trajectory from local inputs."""
    require(seed in measure.SEEDS, "Expected a study seed")
    require(not downloads_allowed(), "Disable OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS")

    absolute = output.is_absolute() and output == output.resolve()
    require(absolute, "Use an absolute, unlinked output path")
    data_root, torch_home = data_root.resolve(strict=True), torch_home.resolve(strict=True)
    require(data_root.is_dir() and torch_home.is_dir(), "Expected dataset and cache directories")

    guard_run(data_root, output, torch_home)
    if output.exists():
        raise FileExistsError(output)

    work = output / "_run"
    job = records.Run(None, work / "primary", _device(), profile)
    output.mkdir(parents=True, exist_ok=False)
    _inputs(job, seed, data_root, torch_home)
    states = _primary(job, seed)

    # P's completed transfer receipt binds the capture and the frozen A phase.
    folder = records.seed_dir(job, seed)
    token = verify.phase_digest(folder, seed, "B", measure.STEPS)
    run = Trajectory(work / "sensitivity", profile.name, seed, token)
    _sensitivity(run, states)

    mass = {}
    if job.extension:
        for state in states:
            mass[state.a["step"]] = _mass(work / "mass", state)

    job.check_registration()
    for state in states:
        _export(output, run, state, mass.get(state.a["step"]))
    print(f"Regenerated {profile.name}, seed {seed}: {output}", flush=True)
