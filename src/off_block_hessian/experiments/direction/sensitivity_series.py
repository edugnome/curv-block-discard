"""Measure sensitivity draws on A and transfer the frozen corrections to saved B batches."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from off_block_hessian.corrections.subspace import Degenerate
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.records import sensitivity as ledger
from off_block_hessian.records.sensitivity import Trajectory, commit, utc, verified
from off_block_hessian.records.sensitivity_inputs import Catalogue, PrimaryState

from . import measure, records, require
from . import sensitivity_checks as checks
from . import sensitivity_preflight as registration
from .measure import SEEDS, STEPS
from .sensitivity_factors import extract


def _cleanup(device: torch.device) -> None:
    """Release the previous checkpoint before opening another large tensor file."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _receipt(run: Trajectory, state: PrimaryState, phase: str, start: float) -> dict:
    """Identify the primary state and include device costs for one completed phase."""
    step = state.a["step"]
    row = dict(key=run.key(step), seed=run.seed, step=step, phase=phase, qc="PASS")
    row.update(capture_sha256=state.meta["capture_sha256"], state_and_rng_unchanged=True)
    return dict(row, freeze=run.freeze, utc=utc(), cost=records.cost(start, state.job.device))


def _first(run: Trajectory, step: int) -> bool:
    """The reverse reading applies only to the first checkpoint in series order."""
    return (run.cell, run.seed, step) == ledger.KEYS[0]


def _build(run: Trajectory, state: PrimaryState, p: dict, start: float) -> None:
    """Commit A before readback so all checks use the same recorded draw."""
    step = p["step"]
    device = state.job.device

    old = state.factors()["deltas"]
    paired = measure.PairedDraw(old, state.a["scales"], _first(run, step))
    before = cd.execution_state(device)

    try:
        a, factors = measure.construct(p, device, 1, paired=paired)
    except Degenerate as exc:
        unchanged = measure.same_runtime(before, cd.execution_state(device))
        require(unchanged, "Degenerate draw altered RNG")

        row = _receipt(run, state, "A", start)
        commit(run.phase(step, "A"), dict(row, qc="DEGENERATE", reason=str(exc)))
        return

    require(measure.same_runtime(before, cd.execution_state(device)), "Construction altered RNG")
    factors.update(seed=run.seed, step=step, drawset="sensitivity")
    factors["capture_sha256"] = state.meta["capture_sha256"]
    a["factors"] = records.tensor_file(run.heavy(step), "factored_sensitivity", factors)
    commit(run.phase(step, "A"), dict(a, **_receipt(run, state, "A", start)))


def _check_a(run: Trajectory, state: PrimaryState, a: dict) -> dict:
    """Check the shared snapshot and common A endpoints independently of effect signs."""
    require(a["capture_sha256"] == state.meta["capture_sha256"], f"Changed state: {a['key']}")
    require(a["state_and_rng_unchanged"], f"Construction altered RNG: {a['key']}")

    checks.construction(a, "sensitivity", run.seed)
    checks.extra_checks(a, _first(run, a["step"]))
    return checks.parity(a["reads"][0], state.a["reads"][0])


def construct(run: Trajectory, state: PrimaryState) -> None:
    """Resume at readback when the construction on A is already committed."""
    step, device = state.a["step"], state.job.device

    if run.phase(step, "ready").exists():
        a = run.ready(step)
        if a["qc"] == "PASS":
            _check_a(run, state, a)
        return

    _cleanup(device)
    start = time.monotonic()
    p = state.payload()

    if not run.phase(step, "A").exists():
        require(not run.heavy(step).exists(), f"Uncommitted factors: {run.key(step)}")
        _build(run, state, p, start)

    a = run.load(step, "A")
    if a["qc"] == "PASS":
        _check_a(run, state, a)
        before = cd.execution_state(device)
        obj = records.read_tensor(run.heavy(step), a["factors"])

        checks.readback(obj, a, p["d0"], device)
        require(measure.same_runtime(before, cd.execution_state(device)), "Readback altered RNG")
        records.same_or_new(run.small(step), extract(obj, a, p["d0"]))

    run.mark_ready(step, records.cost(start, device))


def _read_batches(state: PrimaryState, p: dict, obj: dict, a: dict) -> dict:
    """Evaluate the fixed A vectors and scales on the original B batches."""
    device = state.job.device
    d = p["d0"].to(device)
    ds = {k: v.to(device) for k, v in obj["deltas"].items()}
    require(measure.scales(d, ds) == a["scales"], f"Changed lengths: {a['key']}")

    reads = {}
    with measure.restored(p, device) as model:
        for name in checks.B_NAMES:
            batch = state.batch(name)

            args = model, p["runtime"], batch["x"], batch["y"]
            _, reads[name] = measure.evaluate(*args, d, ds, 1)
            del batch

    return dict(reads=reads, batches=state.b["batches"], factors_sha256=a["factors"]["sha256"])


def _check_b(state: PrimaryState, a: dict, b: dict, token: str) -> dict:
    """Check both the transfer inputs and all unchanged endpoint readings."""
    key = a["key"]
    require(b["frozen_a_sha256"] == token, f"Different A barrier: {key}")
    capture = state.meta["capture_sha256"]
    require(b["capture_sha256"] == a["capture_sha256"] == capture, f"Changed state: {key}")

    require(b["factors_sha256"] == a["factors"]["sha256"], f"Changed factors: {key}")
    require(b["batches"] == state.b["batches"], f"Different B batches: {key}")
    require(b["state_and_rng_unchanged"], f"Transfer altered RNG: {key}")
    checks.batches(b)

    prior = state.b["reads"]
    return {k: checks.parity(b["reads"][k][0], prior[k][0]) for k in checks.B_NAMES}


def transfer(run: Trajectory, state: PrimaryState) -> None:
    """Read B only after rechecking the A barrier, including on a resumed run."""
    token = run.barrier()
    step, device = state.a["step"], state.job.device
    path = run.phase(step, "B")
    a = run.load(step, "A")

    if a["qc"] == "DEGENERATE":
        require(not path.exists(), f"Transfer for a degenerate draw: {a['key']}")
        return

    if path.exists():
        _check_b(state, a, run.load(step, "B"), token)
        return

    _cleanup(device)
    start = time.monotonic()
    p = state.payload()
    before = cd.execution_state(device)
    obj = records.read_tensor(run.heavy(step), a["factors"])

    checks.factor_identity(obj, a)
    b = _read_batches(state, p, obj, a)
    require(measure.same_runtime(before, cd.execution_state(device)), "Transfer altered RNG")
    b.update(_receipt(run, state, "B", start), frozen_a_sha256=token)
    _check_b(state, a, b, token)

    commit(path, b)


def _verify_trajectory(run: Trajectory, states: list[PrimaryState], *, final: bool) -> list[dict]:
    """Join scalar outputs only after checking chronology, transfer and both draws."""
    token = run.barrier()
    lock = verified(run.folder / "A.json")
    entries = []

    for step, state in zip(STEPS, states, strict=True):
        a = run.load(step, "A")
        if final:
            state.recheck()

        if a["qc"] == "DEGENERATE":
            require(not run.phase(step, "B").exists(), f"Unexpected B: {a['key']}")
            continue

        b = run.load(step, "B")
        require(a["utc"] <= lock["utc"] <= b["utc"], f"Invalid phase order: {a['key']}")
        diff = {"A": _check_a(run, state, a)}
        diff.update(_check_b(state, a, b, token))

        path = run.out / "data/S" / f"{a['key']}.json"
        records.same_or_new(path, dict(key=[run.cell, run.seed, step], a=a, b=b))
        entry = dict(key=a["key"], data=records.sha(path), reduced=records.sha(run.small(step)))
        entries.append(dict(entry, parity=diff))

    receipt = dict(A=token, entries=entries, complete=len(entries) == len(STEPS))
    records.same_or_new(run.folder / "trajectory.json", receipt)
    return entries


def _trajectory(run: Trajectory, cat: Catalogue, *, final: bool) -> list[dict]:
    """Record all three constructions before transfer, then verify the trajectory."""
    states = [cat.state(run.seed, t) for t in STEPS]

    complete = (run.folder / "trajectory.json").exists()
    if not final and not complete:
        hardware = cat.job.gpu()
        if (run.folder / "A.json").exists():
            run.barrier()

        for state in states:
            require(state.meta["backend"] == hardware["backend"], "Different arithmetic settings")
            construct(run, state)

        run.barrier(create=True)
        for state in states:
            transfer(run, state)
    return _verify_trajectory(run, states, final=final)


def _failure(run: Trajectory, exc: Exception) -> None:
    """Keep a failed attempt outside the scientific observations."""
    error = dict(cell=run.cell, seed=run.seed, exception=type(exc).__name__, utc=utc())
    path = run.out / "qc/errors" / f"{time.time_ns()}.json"
    records.atomic_json(path, dict(error, freeze=run.freeze, reason=str(exc)[:500]))


def _series(runs: Path, out: Path, frozen: str, *, final: bool) -> list[dict]:
    """Process profiles and seeds in order, logging failures separately before stopping."""
    device = torch.device("cpu" if final else "cuda:0")
    entries: list[dict] = []

    for cell in ledger.CELLS:
        cat = registration.catalogue(runs, cell, device)
        for seed in SEEDS:
            run = Trajectory(out, cell, seed, frozen)

            try:
                rows = _trajectory(run, cat, final=final)
            except Exception as exc:
                _failure(run, exc)
                raise

            entries.extend(rows)
            print("Verified", cell, seed, len(rows), "paired checkpoints", flush=True)
    return entries


def _finish(out: Path, frozen: str, entries: list[dict]) -> None:
    """Count both draws, excluding the reverse check, and reject incomplete series."""
    keys = [ledger.label(*key) for key in ledger.KEYS]
    require([row["key"] for row in entries] == keys, "Missing or degenerate sensitivity draw")

    for folder in ("data/P", "data/S", "reduced/P", "reduced/S"):
        actual = {p.stem for p in (out / folder).glob("*.json")}
        require(actual == set(keys), f"Incorrect checkpoint set: {folder}")

    n = len(entries)
    batches = n * (1 + len(checks.B_NAMES))
    counts = dict(pairs=n, physical_batches=batches, CE=2 * batches * len(measure.ARMS))
    counts["decisions"] = 2 * n * len(measure.GATED)
    size = records.bytes_used(out / "private")

    expected = 0
    for key in keys:
        a = records.read(out / "data/S" / f"{key}.json")["a"]
        expected += a["factors"]["bytes"]
    require(size == expected, "Uncommitted files in the factor directory")

    report = dict(freeze=frozen, records=entries, private_bytes=size, input_sha_unchanged=True)
    records.same_or_new(out / "qc/verified.json", dict(report, counts=counts))


def execute(stage: str, runs: Path, out: Path, identity: str, lease: dict | None) -> None:
    """Run one stage under the exclusive output lock acquired by the CLI."""
    if stage == "preflight":
        return registration.preflight(runs, out, identity)
    if stage == "freeze":
        return registration.freeze(runs, out, identity)

    final = stage == "verify"
    require(final or stage in ("measure", "resume"), f"Unknown operation: {stage}")
    frozen = registration.frozen(out, identity, live=not final)

    if not final:
        require(not (out / "qc/verified.json").exists(), "Verified run; use verify to recheck")
        if lease is None:
            raise ValueError("Missing GPU lease")

        require(stage == "resume" or not (out / "jobs").exists(), "Use resume for an existing run")
        records.atomic_json(out / "qc/leases" / f"{time.time_ns()}.json", dict(utc=utc(), **lease))

    start, stamp = time.monotonic(), utc()
    entries = _series(runs, out, frozen, final=final)
    require(ledger.primary_identity(runs) == identity, "Primary input changed during the run")
    require(registration.frozen(out, identity, live=not final) == frozen, "Registration changed")

    if final:
        _finish(out, frozen, entries)
        return

    cost = records.cost(start, torch.device("cuda:0"))
    timing = dict(start=stamp, end=utc(), **cost)
    records.atomic_json(out / "qc/timing" / f"{time.time_ns()}.json", timing)
