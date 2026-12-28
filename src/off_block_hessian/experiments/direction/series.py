"""Measure transfer only after committing A for the whole trajectory."""

from __future__ import annotations

import gc
import time
from argparse import Namespace
from pathlib import Path

import torch

from off_block_hessian.experiments import causal_diagnostics as cd

from . import measure, records, require, snapshot
from . import verify as readback
from .batches import TrainingPool
from .capture import capture, capture_dir, load_state
from .records import Run


def _cleanup() -> None:
    """Release unused allocations before restoring the next snapshot."""
    gc.collect()
    torch.cuda.empty_cache()


def _construct(job: Run, p: dict, digest: str, repeats: int) -> dict:
    """Construct the A corrections once and retain the factors needed for B."""
    seed, step = p["seed"], p["step"]
    item, archive = measure.construct(p, job.device, repeats)
    archive.update(seed=seed, step=step, drawset="primary", capture_sha256=digest)
    root = capture_dir(job, seed, step)

    item["factors"] = records.tensor_file(root, "factored_primary", archive)
    return item


def _deltas(job: Run, p: dict, a: dict) -> dict:
    """Load only the coupling-ranked corrections for this primary capture."""
    root = capture_dir(job, p["seed"], p["step"])
    record = records.read_tensor(root, a["factors"])
    fields = "seed", "step", "capture_sha256"
    require(all(record[k] == a[k] for k in fields), "Factor capture mismatch")

    rule = record.get("pair_rule", "coupling")
    require(record["drawset"] == "primary" and rule == "coupling", "Wrong A factors")
    return {k: v.to(job.device) for k, v in record["deltas"].items()}


def _transfer(
    job: Run, p: dict, a: dict, pool: TrainingPool, hashes: dict[int, str], repeats: int
) -> dict:
    """Measure the unchanged A rays on disjoint transfer batches."""
    seed, step = p["seed"], p["step"]
    root = capture_dir(job, seed, step)

    ds = _deltas(job, p, a)
    d = p["d0"].to(job.device)
    require(measure.scales(d, ds) == a["scales"], "Changed ray lengths")
    skipped: list[int] = []
    chosen = pool.transfer_ids(seed, step, p["ids"], hashes, skipped=skipped)

    items, reads = {}, {}
    with measure.restored(p, job.device) as model:
        for index, name in enumerate(readback.B_NAMES):
            ids = chosen[64 * index : 64 * (index + 1)]

            batch = pool.other_batch(seed, step, ids, hashes)
            item = records.tensor_file(root, name, batch)
            disk = records.read_tensor(root, item)
            pool.check_batch(disk, ids, hashes)
            require(torch.equal(disk["x"], batch["x"]), "Transfer image round trip")

            items[name] = dict(item, ids=ids, x_sha256=cd.tensor_sha256(disk["x"]))
            _, reads[name] = measure.evaluate(
                model, p["runtime"], disk["x"], disk["y"], d, ds, repeats
            )
    return dict(batches=items, reads=reads, duplicate_ids_skipped=skipped)


class _Phase:
    """Share the checked training split and capture identity across one trajectory."""

    def __init__(self, job: Run, cap: dict, name: str, frozen_a: str | None):
        """Keep the A manifest digest fixed for the duration of transfer."""
        self.job = job
        self.cap = cap
        self.name = name
        self.seed = cap["seed"]

        self.folder = records.seed_dir(job, self.seed)
        self.frozen_a = frozen_a
        self.pool, self.hashes = job.data()

    def _state(self, step: int) -> dict:
        """Measure the requested phase from a fixed saved training state."""
        start = time.monotonic()
        meta = self.cap["states"][str(step)]
        p = load_state(self.job, self.seed, step, meta, self.pool, self.hashes)
        repeats = 3 if (self.seed, step) == (9001, 20) else 1

        device = self.job.device
        initial = cd.execution_state(device)

        if self.name == "A":
            item = _construct(self.job, p, meta["capture_sha256"], repeats)
        else:
            a = records.read(self.folder / f"{step}-A.json")
            readback.check_state(a, self.cap, step, "A")

            item = _transfer(self.job, p, a, self.pool, self.hashes, repeats)
            item["frozen_a_sha256"] = self.frozen_a

        unchanged = measure.same_runtime(initial, cd.execution_state(device))
        require(unchanged, "Measurement altered random state or arithmetic settings")
        item.update(seed=self.seed, step=step, phase=self.name, qc="PASS")
        item["capture_sha256"] = meta["capture_sha256"]

        item.update(source_sha256=records.source_digest(), state_and_rng_unchanged=True)
        return dict(item, cost=records.cost(start, device))

    def commit(self, step: int, path: Path) -> None:
        """Commit one state or leave the phase open and record the failure."""
        _cleanup()
        print("Measure", self.seed, step, self.name, flush=True)

        try:
            item = self._state(step)
            readback.check_state(item, self.cap, step, self.name)
        except Exception as exc:
            failure = dict(seed=self.seed, step=step, phase=self.name, qc="FAIL")

            failure.update(error=type(exc).__name__, reason=str(exc)[:500])
            attempt = self.job.run / "attempts" / f"{time.time_ns()}.json"
            records.atomic_json(attempt, failure)
            raise

        records.atomic_json(path, item)
        elapsed = item["cost"]["seconds"]
        print(f"Verified {self.seed}/{step} {self.name} in {elapsed:.1f} s", flush=True)


def _current_capture(job: Run, seed: int) -> dict:
    """Require the registered training trajectory before measuring or resuming."""
    cap = records.read(records.seed_dir(job, seed) / "capture.json")
    require(cap["qc"] == "PASS" and cap["seed"] == seed, "Incomplete or wrong capture")
    info = job.check_registration()
    origin = cap["provenance"]

    expected = records.sha(job.run / "inventory.json"), info["source_sha256"]
    actual = origin["input_sha256"], origin["code_sha256"]
    require(actual == expected, "Capture inputs or source registration changed")
    return cap


def _construction(folder: Path, seed: int, phase: str) -> str | None:
    """Require all committed A records before the first or any resumed B read."""
    if phase == "A":
        return None
    return readback.phase_digest(folder, seed, "A", measure.roster(seed))


def measure_phase(job: Run, seed: int, phase: str) -> None:
    """Complete one seed’s measurement phase, reusing and checking committed states."""
    require(phase in ("A", "B"), "Unknown phase")
    steps = measure.roster(seed)
    root = records.seed_dir(job, seed)
    marker = root / f"{phase}.json"

    frozen_a = _construction(root, seed, phase)
    capture_path = root / "capture.json"
    capture_sha = records.sha(capture_path)
    cap = _current_capture(job, seed)

    if marker.is_file():
        readback.phase_digest(root, seed, phase, steps)
        return

    run = _Phase(job, cap, phase, frozen_a)
    files = {}
    for step in steps:
        path = root / f"{step}-{phase}.json"
        require(not path.is_symlink(), f"Linked state receipt: {path.name}")

        if not path.exists():
            run.commit(step, path)
        record = records.read(path)
        readback.check_state(record, cap, step, phase)

        if phase == "B":
            require(
                record["frozen_a_sha256"] == frozen_a, "Transfer used a different A"
            )
        files[path.name] = records.sha(path)

    require(records.sha(capture_path) == capture_sha, "Capture changed during phase")
    require(_construction(root, seed, phase) == frozen_a, "A changed during transfer")
    receipt = dict(qc="PASS", seed=seed, phase=phase, files=files)
    records.atomic_json(marker, dict(receipt, capture_record=capture_sha))


def _projection(seconds: dict) -> float:
    """Scale training by updates and measurement by the number of captured states."""
    smoke = measure.roster(9001)
    training = seconds["capture"] * (measure.STEPS[-1] + 1) / (smoke[-1] + 1)
    # The first smoke state includes repeats, making this estimate conservative.
    trials = (seconds["A"] + seconds["B"]) * len(measure.STEPS) / len(smoke)
    return len(measure.SEEDS) * (training + trials)


def _smoke(job: Run) -> None:
    """Check capture, construction and transfer on the technical trajectory."""
    root = records.seed_dir(job, 9001)
    if (root.parent / "summary.json").exists():
        _identity(job)
        return

    if not (root / "capture.json").exists():
        capture(job, 9001, root / "capture.json")
    for phase in ("A", "B"):
        measure_phase(job, 9001, phase)

    _cleanup()
    rows, trials, metrics = readback.verify_seed(job, 9001)
    batch_count = 1 + len(readback.B_NAMES)
    expected = batch_count * len(measure.roster(9001))
    count = (expected + 2 * batch_count) * len(measure.ARMS)

    require(
        len(rows) == expected and len(trials) == count, "Incomplete smoke observations"
    )
    projected = _projection(metrics["seconds"])
    tensors = capture_dir(job, 9001, 20).parent

    metrics["bytes"] = records.bytes_used(root) + records.bytes_used(tensors)
    metrics.update(estimated_e4_seconds=projected, rows=len(rows), readings=len(trials))
    metrics.update(qc="PASS", seed=9001, source_sha256=records.source_digest())
    records.atomic_json(root.parent / "summary.json", metrics)
    print(f"Smoke run verified; projected main run: {projected:.1f} s", flush=True)


def _identity(job: Run) -> dict:
    """Bind the smoke readback and input inventory to the installed sources."""
    info = job.check_registration()
    folder = records.seed_dir(job, 9001)
    smoke_path = folder.parent / "summary.json"
    smoke = records.read(smoke_path)

    source = snapshot.current_sources()
    valid = smoke["qc"] == "PASS" and smoke["seed"] == 9001
    same = smoke["source_sha256"] == source["sha256"] == info["source_sha256"]
    require(valid and same, "Smoke result does not match the current registration")

    readback.verified_capture(job, folder, 9001)
    files = [job.run / "inventory.json", job.run / "design.json", smoke_path]
    files.extend(folder / name for name in ("capture.json", "A.json", "B.json"))

    inputs = {path.relative_to(job.run).as_posix(): records.sha(path) for path in files}
    spec = dict(schema=info["registration_schema"], profile=job.profile.name)
    spec.update(design_sha256=info["design_sha256"], inputs=inputs, sources=source)
    spec.update(source_sha256=source["sha256"], versions=info["versions"])
    return dict(spec, seeds=list(measure.SEEDS), steps=list(measure.STEPS))


def _freeze(job: Run) -> None:
    """Keep a byte snapshot of the installed sources alongside the run manifest."""
    target = job.run / "freeze"
    current = _identity(job)
    snapshot.save_sources(target / "source", current["sources"])
    records.same_or_new(target / "manifest.json", current)


def _seed_stage(job: Run, args: Namespace, gpu: dict, manifest: Path) -> None:
    """Complete each primary trajectory before starting the next one."""
    seed = args.seed
    require(seed in measure.SEEDS, "Unregistered seed")
    root = records.seed_dir(job, seed)
    index = measure.SEEDS.index(seed)

    if index:
        previous = measure.SEEDS[index - 1]
        folder = records.seed_dir(job, previous)
        readback.phase_digest(folder, previous, "B", measure.STEPS)

    identity = dict(gpu, freeze_sha256=records.sha(manifest))
    records.same_or_new(root / "device.json", identity)
    if args.cmd == "capture":
        if not (root / "capture.json").exists():
            capture(job, seed, root / "capture.json")

    elif args.cmd == "measure":
        measure_phase(job, seed, args.phase)
    else:
        raise ValueError(f"Unknown experiment action: {args.cmd}")


def _check_paths(job: Run) -> None:
    """Reject links inside a live run before writing captures or registrations."""
    frozen = ("freeze", "freeze/source", "freeze/manifest.json")
    for key in (*frozen, "inventory.json", "design.json", "attempts"):
        require(not (job.run / key).is_symlink(), f"Linked run path: {key}")

    for seed in (*measure.SEEDS, 9001):
        folder = records.seed_dir(job, seed)
        private = capture_dir(job, seed, measure.roster(seed)[0]).parent
        for path in (folder, private):
            require(path.resolve() == path.absolute(), f"Linked run directory: {path}")


def stage(job: Run, args: Namespace) -> None:
    """Dispatch one action after checking the required trajectory receipts."""
    _check_paths(job)

    if args.cmd == "freeze":
        _freeze(job)
        return

    job.check_registration()
    gpu = job.gpu()
    if args.cmd == "smoke":
        _smoke(job)
        return

    manifest = job.run / "freeze/manifest.json"
    frozen = records.read(manifest)
    require(
        frozen == _identity(job), "Frozen design, environment, code or input changed"
    )

    snapshot.check_sources(manifest.parent / "source", frozen["sources"])
    if args.cmd == "verify":
        readback.verify(job)
    else:
        _seed_stage(job, args, gpu, manifest)
