"""Test construction and transfer receipts with local CPU fixtures."""

from pathlib import Path

import pytest
import torch

from off_block_hessian.experiments.direction import measure, records
from off_block_hessian.records.sensitivity import Trajectory, commit, verified


def test_phase_receipt_is_write_once(tmp_path: Path) -> None:
    """Reject a corrupt receipt on restart and forbid overwriting a committed receipt."""
    path = tmp_path / "phase.json"
    record = {"loss": 0.1}
    commit(path, record)
    assert verified(path) == record

    with pytest.raises(FileExistsError):
        commit(path, {"loss": 0.2})
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        verified(path)


def _ready(run: Trajectory, step: int) -> Path:
    """Publish an A record with a tiny real factor file and a reduced scalar."""
    factors = records.tensor_file(run.heavy(step), "factor", {"d": torch.ones(3)})
    record = dict(key=run.key(step), seed=run.seed, step=step, phase="A", qc="PASS")
    record.update(factors=factors, freeze=run.freeze, utc="2000-01-01")
    commit(run.phase(step, "A"), record)

    records.atomic_json(run.small(step), {"step": step})
    run.mark_ready(step, {})
    return run.heavy(step) / factors["name"]


def test_all_a_must_precede_b(tmp_path: Path) -> None:
    """Require validated phase A records for every registered step before opening phase B."""
    run = Trajectory(tmp_path, "example", 10, "freeze")

    for step in measure.STEPS[:-1]:
        _ready(run, step)
        with pytest.raises((ValueError, FileNotFoundError)):
            run.barrier(create=True)

    _ready(run, measure.STEPS[-1])
    with pytest.raises((ValueError, FileNotFoundError)):
        run.barrier()
    assert run.barrier(create=True) == run.barrier()


@pytest.mark.parametrize("changed", ["factor", "reduced", "receipt", "freeze"])
def test_restart_rechecks_frozen_inputs(tmp_path: Path, changed: str) -> None:
    """Recheck frozen inputs at restart and reject a stale ready marker."""
    run = Trajectory(tmp_path, "example", 10, "freeze")
    factors = [_ready(run, t) for t in measure.STEPS]
    run.barrier(create=True)

    step = measure.STEPS[0]

    if changed == "freeze":
        run = Trajectory(tmp_path, run.cell, run.seed, "different")
    else:
        paths = dict(factor=factors[0], reduced=run.small(step), receipt=run.phase(step, "A"))
        paths[changed].write_bytes(b"{}")

    with pytest.raises(ValueError):
        run.barrier()


def test_gpu_admission_requires_idle_memory_and_no_other_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """An assigned device can still be occupied, regardless of its model and index."""
    from off_block_hessian.experiments.direction import sensitivity

    gpu = ["3", "GPU-device", "0", "30000", "0"]
    clients: list[list[str]] = []

    def query(group: str, fields: str) -> list[list[str]]:
        """Return the simulated GPU and client inventory through a stub query."""
        return [gpu] if group == "gpu" else clients

    monkeypatch.setattr(sensitivity, "_query", query)
    assert sensitivity._device(gpu[0]) == sensitivity._device(gpu[1])
    clients.append([gpu[1], "1"])
    with pytest.raises(ValueError):
        sensitivity._device(gpu[0])

    clients.clear()
    gpu[3] = "0"
    with pytest.raises(ValueError):
        sensitivity._device(gpu[0])
