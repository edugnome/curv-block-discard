"""Measure mass-ranked pairs on the saved construction batches (A only)."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.analysis.direction_pair_report import MASS_REGISTRATION_SCHEMA
from off_block_hessian.analysis.directions import BAND
from off_block_hessian.experiments.config import DIRECTION_PROFILES
from off_block_hessian.records.sensitivity import check_file, check_tensor, commit, utc

from . import records, require
from .cli import guard_run
from .records import Run
from .snapshot import check_sources, current_sources, save_sources


def sources() -> dict:
    """Identify the installed numerical sources used for pair selection."""
    return current_sources()


def _input_metadata(job: Run, seed: int, step: int, ref: dict) -> dict:
    """Match the primary A record, capture and inventory to the chosen partner."""
    folder = records.seed_dir(job, seed)
    check_file(folder, f"{step}-A.json", ref["A_sha256"])
    check_file(job.run, "inventory.json", ref["inventory_sha256"])

    cap = records.read(folder / "capture.json")
    meta = cap["states"][str(step)]
    hashes = ("manifest_sha256", "gradient_sha256", "step_sha256", "capture_sha256")
    require(all(meta[k] == ref[k] for k in hashes), "Primary snapshot changed")

    origin = cap["provenance"]
    same = origin["input_sha256"] == ref["inventory_sha256"]
    require(same and cap["seed"] == seed and cap["qc"] == "PASS", "Invalid capture")
    return meta


def load_input(job: Run, seed: int, step: int, ref: dict) -> dict:
    """Check the saved A tensor and its membership of the registered training split."""
    from off_block_hessian.records.sensitivity_inputs import TrainingIndex

    from .capture import load_snapshot

    meta = _input_metadata(job, seed, step, ref)
    job.check_identity()
    inv = records.read(job.run / "inventory.json")
    require(inv["versions"] == records.versions(), "Primary software versions differ")

    index = TrainingIndex.load(job, inv)
    p = load_snapshot(job, seed, step, meta)
    index.check_batch(p, meta["ids"])
    device = records.read(records.seed_dir(job, seed) / "device.json")

    require(
        p["runtime"]["backend"] == meta["backend"] == device["backend"],
        "Arithmetic settings changed",
    )
    return p


def _input_hashes(p: dict, ref: dict) -> dict:
    """Bind the actual images and targets, in order, to their capture."""
    from ..causal_diagnostics import tensor_sha256

    x, y = (tensor_sha256(p[key]) for key in ("x", "y"))
    return dict(capture_sha256=ref["capture_sha256"], x=x, y=y)


def registration(design: Path) -> dict:
    """Bind the reference records and measurement protocol to the current source."""
    spec: dict = dict(schema=MASS_REGISTRATION_SCHEMA)
    spec["reference_sha256"] = records.sha(design / "reference.json")
    spec.update(sources=sources(), versions=records.versions())
    spec["roster"] = [pairs.label(*key) for key in pairs.keys()]

    spec.update(rule="mass", drawset="primary", phase="A", band=BAND)
    spec["primary"] = (
        "Quadratic favours full but A favours rest at the shorter correction length, before acceptance"
    )
    return spec


def _inspect(job: Run, seed: int, step: int, ref: dict) -> dict:
    """Check on the CPU that the model restores from the frozen primary weights."""
    from dataclasses import replace

    import torch

    from .. import causal_diagnostics as cd
    from ..training_comparison import build_model
    from .capture import capture_dir
    from .mass_factors import check_scores

    p = load_input(job, seed, step, ref)
    factors = records.read_tensor(capture_dir(job, seed, step), ref["A"]["factors"])
    check_scores(factors, p, ref["A"], "coupling")
    del factors

    with torch.random.fork_rng(devices=[]):
        net = build_model(replace(cd._config_from_payload(p), pretrained=False))
        cd.restore_model(net, p)
    return _input_hashes(p, ref)


def _check_output(out: Path) -> None:
    """Keep the source snapshot, private tensors and receipts inside the run."""
    directories = ("source", "private", "data", "ready", "attempts")
    files = ("series.lock", "freeze.json", "inputs.json", "verified.json")
    for key in (*directories, *files):
        require(not (out / key).is_symlink(), f"Linked selection output: {key}")


def preflight(runs: Path, design: Path, out: Path) -> None:
    """Check every saved A input and commit the mass-selection registration."""
    import torch

    _check_output(out)
    require(not (out / "freeze.json").exists(), "Measurement is already registered")
    for folder in ("data", "private", "ready"):
        require(not (out / folder).exists(), f"Existing measurements in {folder}")

    spec = registration(design)
    refs = records.read(design / "reference.json")
    require(refs == pairs.reference(runs), "Primary records changed")
    require(list(refs) == spec["roster"], "Incomplete primary roster")
    checks = {}

    for cell, seed, step in pairs.keys():
        name = pairs.label(cell, seed, step)
        job = Run(None, runs / cell, torch.device("cpu"), DIRECTION_PROFILES[cell])
        checks[name] = _inspect(job, seed, step, refs[name])
        print("Checked", name, flush=True)

    require(spec == registration(design), "Measurement source or design changed")
    save_sources(out / "source", spec["sources"])
    records.same_or_new(out / "inputs.json", checks)
    spec.update(utc=utc(), inputs_sha256=records.sha(out / "inputs.json"))
    records.atomic_json(out / "freeze.json", spec)


def _registration(out: Path) -> dict:
    """Allow only the current measurement schema in a live output directory."""
    _check_output(out)
    freeze = records.read(out / "freeze.json")

    require(
        freeze.get("schema") == MASS_REGISTRATION_SCHEMA,
        "Historical runs are read-only; register a new output directory",
    )
    return freeze


def frozen(design: Path, out: Path) -> dict:
    """Read a registration only while its source and reference are unchanged."""
    freeze = _registration(out)
    spec = registration(design)
    check_file(out, "inputs.json", freeze["inputs_sha256"])

    require(
        all(freeze[k] == v for k, v in spec.items()), "Selection registration changed"
    )
    check_sources(out / "source", freeze["sources"])
    return freeze


def _registered_input(
    job: Run, out: Path, seed: int, step: int, ref: dict, frozen_sha: str
) -> dict:
    """Compare each reloaded tensor with its preflight digest before using it."""
    check_file(out, "freeze.json", frozen_sha)
    freeze = _registration(out)

    check_file(out, "inputs.json", freeze["inputs_sha256"])
    name = pairs.label(job.profile.name, seed, step)
    expected = records.read(out / "inputs.json")[name]
    p = load_input(job, seed, step, ref)
    require(_input_hashes(p, ref) == expected, f"Changed A input: {name}")

    return p


def validate_record(name: str, ref: dict, a: dict, frozen_sha: str) -> None:
    """Check the partner identity, pairing and trial order for one mass receipt."""
    from .verify import validate_readings

    key = a["cell"], a["seed"], a["step"]
    paired = name == pairs.label(*key) and a["freeze_sha256"] == frozen_sha
    require(paired, f"Wrong partner or registration: {name}")
    pairs.validate_pair(*key, ref, a)
    validate_readings(a["reads"], 1)

    # The factors reconstruct differences from d₀; check the baseline separately.
    for score in ("model", "undamped"):
        base = ref["A"]["models"]["base"][score]
        drift = abs(a["models"]["base"][score] - base)
        require(drift <= 1e-6 + 1e-4 * abs(base), f"Changed base {score}")

    first = key == pairs.keys()[0]
    require(("reverse_qc" in a) == first, f"Wrong repeat roster: {name}")
    if first:
        validate_readings([a["reads"][0], a["reverse_qc"]], 2)


def _construct(
    job: Run, root: Path, p: dict, ref: dict, frozen_sha: str, start: float
) -> dict:
    """Save the mass factors before committing the scalar observation on A."""
    from .measure import construct

    require(not root.exists(), "Uncommitted factors; inspect before retry")
    seed, step = p["seed"], p["step"]
    stamp = utc()
    print("Start", root.name, stamp, flush=True)
    first = (job.profile.name, seed, step) == pairs.keys()[0]

    a, archive = construct(
        p, job.device, 2 if first else 1,
        pair_rule="mass", reference=ref["A"]["geometry"],
    )

    if first:
        a["reverse_qc"] = a["reads"].pop()

    archive.update(seed=seed, step=step, drawset="primary", pair_rule="mass")
    archive["capture_sha256"] = ref["capture_sha256"]
    factors = records.tensor_file(root, "factored_mass", archive)
    del archive

    a.update(seed=seed, step=step, cell=job.profile.name, phase="A", qc="PASS")
    a.update(capture_sha256=ref["capture_sha256"], P_sha256=ref["A_sha256"])
    a.update(freeze_sha256=frozen_sha, factors=factors, state_and_rng_unchanged=True)
    a.update(started=stamp, finished=utc(), cost=records.cost(start, job.device))
    return a


def _proposal(root: Path, path: Path, *, publish: bool) -> tuple[dict, str]:
    """Publish or authenticate the exact bytes committed with the private factors."""
    import json

    from off_block_hessian.records.integrity import sha
    from off_block_hessian.records.sensitivity import verified

    seal = root / "proposal.json"
    safe = seal.is_file() and seal.resolve() == seal.absolute()
    require(safe, f"Missing or linked proposal: {root.name}")
    record = verified(seal)

    raw = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    digest = sha(raw)
    if publish and not path.exists():
        records.exclusive(path, raw)

    check_file(path.parent, path.name, digest)
    return record, digest


def measure_one(
    job: Run, out: Path, seed: int, step: int, ref: dict, frozen_sha: str
) -> None:
    """Measure one A snapshot once and commit a separate factor readback."""
    from .verify import _check_factors

    start = time.monotonic()
    p = _registered_input(job, out, seed, step, ref, frozen_sha)
    name = pairs.label(job.profile.name, seed, step)
    root = out / "private" / name
    path = out / "data" / f"{name}.json"

    marker = out / "ready" / path.name
    for target in (root, path, marker):
        require(not target.is_symlink(), f"Linked selection output: {target}")
    complete = marker.exists()

    if not (complete or path.exists() or root.exists()):
        result = _construct(job, root, p, ref, frozen_sha, start)
        commit(root / "proposal.json", result)
    a, digest = _proposal(root, path, publish=not complete)
    validate_record(name, ref, a, frozen_sha)

    if complete:
        require(records.read(marker)["sha256"] == digest, f"Changed readback: {name}")
        check_tensor(root, a["factors"])
        return

    # An interrupted readback must reuse the committed proposal and factors.
    t = time.monotonic()
    factors = records.read_tensor(root, a["factors"])
    _check_factors(job, factors, p, a, pair_rule="mass")

    check_file(path.parent, path.name, digest)
    ready = dict(sha256=digest, utc=utc(), readback=records.cost(t, job.device))
    records.atomic_json(marker, ready)
    print("Verified", name, round(time.monotonic() - start, 1), "s", flush=True)


def _measure_cell(job: Run, out: Path, refs: dict, frozen_sha: str) -> None:
    """Use each trajectory's recorded device and keep failed attempts separate."""
    import torch

    hardware = job.gpu()
    for cell, seed, step in pairs.keys():
        if cell != job.profile.name:
            continue

        device = records.read(records.seed_dir(job, seed) / "device.json")
        require(hardware["model"] == device["model"], "Different measurement device")
        gc.collect()
        torch.cuda.empty_cache()
        name = pairs.label(cell, seed, step)

        try:
            measure_one(job, out, seed, step, refs[name], frozen_sha)
        except Exception as exc:
            path = out / "attempts" / f"{name}-{time.time_ns()}.json"
            failure = dict(key=name, utc=utc(), error=type(exc).__name__)

            records.atomic_json(path, dict(failure, reason=str(exc)[:500]))
            raise


def measure(runs: Path, design: Path, out: Path) -> None:
    """Measure the registered A states on the allocated device."""
    import torch

    frozen(design, out)
    frozen_sha = records.sha(out / "freeze.json")
    refs = records.read(design / "reference.json")
    device = torch.device("cuda:0")
    require(torch.get_num_threads() == 1, "One CPU thread required")

    for cell in pairs.CELLS:
        job = Run(None, runs / cell, device, DIRECTION_PROFILES[cell])
        _measure_cell(job, out, refs, frozen_sha)
    frozen(design, out)
    check_file(out, "freeze.json", frozen_sha)


def _readback(
    out: Path, name: str, ref: dict, frozen_sha: str, start: str, p: dict
) -> str:
    """Check a completed receipt and recover its signed scores from saved factors."""
    from .mass_factors import check_scores

    path = out / "data" / f"{name}.json"
    marker = out / "ready" / path.name
    require(not marker.is_symlink(), f"Linked readback: {name}")
    ready = records.read(marker)

    root = out / "private" / name
    a, digest = _proposal(root, path, publish=False)
    require(ready["sha256"] == digest, f"Changed readback: {name}")
    validate_record(name, ref, a, frozen_sha)

    ordered = start <= a["started"] <= a["finished"] <= ready["utc"]
    require(ordered, f"Invalid readback chronology: {name}")
    check_scores(records.read_tensor(root, a["factors"]), p, a, "mass")
    return records.sha(marker)


def verify(runs: Path, design: Path, out: Path) -> None:
    """Recheck every matched input, scalar record and private factor file."""
    import torch

    spec = frozen(design, out)
    refs = records.read(design / "reference.json")
    frozen_sha = records.sha(out / "freeze.json")
    require(refs == pairs.reference(runs), "Primary records changed")

    expected = {name + ".json" for name in spec["roster"]}
    for folder in ("ready", "data"):
        files = {path.name for path in (out / folder).iterdir()}
        require(files == expected, f"Unexpected or incomplete files in {folder}")

    receipts = {}
    for cell, seed, step in pairs.keys():
        name = pairs.label(cell, seed, step)
        job = Run(None, runs / cell, torch.device("cpu"), DIRECTION_PROFILES[cell])
        ref = refs[name]

        p = _registered_input(job, out, seed, step, ref, frozen_sha)
        receipts[name] = _readback(out, name, ref, frozen_sha, spec["utc"], p)
        del p
        print("Reverified", name, flush=True)

    check_file(out, "freeze.json", frozen_sha)
    result = dict(freeze_sha256=frozen_sha, readbacks=receipts, qc="PASS")
    records.same_or_new(out / "verified.json", result)


def _arguments() -> argparse.Namespace:
    """Parse the action and distinct primary, design and mass directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "measure", "verify"))
    parser.add_argument("--runs", type=Path, required=True, help="Completed P runs")

    parser.add_argument(
        "--design", type=Path, required=True, help="Directory containing reference.json"
    )
    output = "Separate directory for M receipts and factors"
    parser.add_argument("--out", type=Path, required=True, help=output)

    return parser.parse_args()


def main() -> None:
    """Run one selection action with exclusive access to the output directory."""
    import fcntl
    import os

    args = _arguments()
    runs, design = args.runs.resolve(strict=True), args.design.resolve(strict=True)
    out = args.out.resolve()
    guard_run(design, out, runs, *(runs / cell for cell in pairs.CELLS))
    _check_output(out)

    if (out / "freeze.json").is_file():
        _registration(out)
    if args.stage == "measure":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")

        require(
            bool(visible) and visible != "-1" and "," not in visible,
            "Set CUDA_VISIBLE_DEVICES to one allocated device before launch",
        )
    out.mkdir(parents=True, exist_ok=True)

    with (out / "series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stages = dict(preflight=preflight, measure=measure, verify=verify)
        stages[args.stage](runs, design, out)
        print(args.stage, "complete", utc(), flush=True)


if __name__ == "__main__":
    main()
