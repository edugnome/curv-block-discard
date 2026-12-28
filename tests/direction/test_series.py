"""Fail-closed stage boundaries and table construction from the saved decisions."""

from math import ceil
from pathlib import Path

import pytest
import torch

from off_block_hessian.experiments.direction import capture, cli, measure, records


def test_configuration_caps_and_cli():
    """Keep CLI requests within the capture budgets of the two trajectories."""
    seeds = (measure.SEEDS[0], 9001)

    for seed in seeds:
        t = capture.capture_config(seed).training
        budget = measure.roster(seed)[-1] + 1
        assert t.max_steps == budget

        assert t.epochs == ceil(budget / capture.ORIGINAL_DIRECTION.steps_per_epoch)
        assert (t.scheduler, t.weight_decay, t.lr) == ("none", 0.0, 1.0)
        assert t.seeds == [seed]

    args = ["--run", "run", "--device", "cuda:0"]
    roster = measure.roster(seeds[0])
    bad = [*map(str, roster[:-1]), str(roster[-1] + 1)]
    with pytest.raises(ValueError):
        cli.parse([*args, "capture", "--seed", str(seeds[0]), "--steps", *bad])

    with pytest.raises(SystemExit):
        cli.parse(args + ["measure", "--phase", "A", "--seed", "9001"])


def test_reuse_only_identical_captures():
    """Detect changes to saved inputs, metadata, model weights or random state."""

    state = {"a": torch.ones(1)}
    runtime = {"torch_cpu": torch.zeros(3)}
    p = dict(step=20, ids=[1, 2], state_dict=state, runtime=runtime)
    capture.check_prefix(p, p)

    metadata = ({"step": 60}, {"ids": [1, 6]})
    tensors = (
        {"state_dict": {"a": torch.zeros(1)}},
        {"runtime": {"torch_cpu": torch.ones(3)}},
    )

    for diff in metadata + tensors:
        with pytest.raises(ValueError):
            capture.check_prefix(p, {**p, **diff})


def test_require_completed_phase_and_all_hashes(tmp_path: Path):
    """Require one valid checksum for each expected step before accepting a phase."""
    path = tmp_path / "A.json"
    data = tmp_path / "20-A.json"
    data.write_text("{}")

    with pytest.raises(FileNotFoundError):
        records.phase_record(path, [20])
    records.atomic_json(path, {"qc": "PASS", "files": {data.name: records.sha(data)}})
    records.phase_record(path, [20])

    with pytest.raises(ValueError):
        records.phase_record(path, [20, 60])
    data.write_text('{"edited":true}')
    with pytest.raises(ValueError):
        records.phase_record(path, [20])


def test_trial_matrix_frozen_A_gate_and_repeats():
    """Apply the A decisions unchanged to every transfer trial."""
    from off_block_hessian.corrections.subspace import ERRORS
    from off_block_hessian.experiments.direction import verify

    losses = {k: float(j + 1) for j, k in enumerate(measure.ARMS)}
    readings = [losses, dict(reversed(list(losses.items()))), losses]
    verify.validate_readings(readings, 3)

    duplicate_order = [losses] * len(readings)
    changed_loss = [*readings[:2], dict(losses, base=losses["base"] + 0.1)]
    nonfinite = [dict(losses, full=float("inf"))]

    for bad in (duplicate_order, changed_loss, nonfinite):
        with pytest.raises(ValueError):
            verify.validate_readings(bad, len(bad))

    gates = {
        k: dict(accepted=k == "full", rejected_by=None if k == "full" else "model")
        for k in measure.GATED
    }

    a = dict(reads=[dict(losses, full=0.1)], gates=gates, scales={"shorter": "rest"})
    a.update(control=dict.fromkeys(ERRORS, 0.0), models={})
    b = {"reads": {f"B{i}": [losses] for i in range(1, 5)}}

    rows, trials = verify.rows_for_state(101, 20, a, b)
    assert {r["batch"] for r in rows} == {"A", *b["reads"]}
    assert all(r["accept_full"] == 1 for r in rows)
    assert all(r["accept_rest"] == 0 and r["qc"] == "PASS" for r in rows)

    obs = {(r["batch"], r["candidate"]): r for r in trials}
    assert len(trials) == len(obs)
    expected = {(batch, arm) for batch in {"A", *b["reads"]} for arm in losses}
    assert obs.keys() == expected

    for batch in b["reads"]:
        assert obs[batch, "rest"]["applied"] == losses["base"]
        assert obs[batch, "full"]["applied"] == losses["full"] > losses["base"]
    assert obs["A", "ctrl_U"]["applied"] is None


def test_construction_uses_one_real_autograd_graph(monkeypatch):
    """Construct the correction from autograd and check it before evaluating losses."""
    from torch import nn

    from off_block_hessian.experiments import causal_diagnostics as cd
    from off_block_hessian.experiments import residual_ablation as ra
    from off_block_hessian.experiments.config import Exp7Config
    from off_block_hessian.experiments.direction import verify
    from off_block_hessian.experiments.training import StepCtx

    class Network(nn.Sequential):
        """Provide separate linear blocks for the native curvature operator."""

        def __init__(self):
            """Create a small linear network whose parameters form six blocks."""
            super().__init__(*(nn.Linear(5, 5) for _ in range(6)))

        def get_param_groups(self):
            """Return each layer as a separate curvature block."""
            return {
                k: list(m.parameters()) for k, m in zip(ra.GROUPS, self, strict=True)
            }

    class Provider:
        """Supply a deterministic displacement by scaling the gradient directly."""

        def update(self, x, y):
            """Accept the batch and leave the test provider stateless."""
            pass

        def base_direction(self, g):
            """Take a scaled gradient displacement for the capture."""
            return -g * 0.2

    torch.manual_seed(29)
    net = Network()
    saved: list[dict] = []
    device = torch.device("cpu")
    monkeypatch.setattr(measure, "build_model", lambda cfg: Network())

    cfg = Exp7Config.b1_cars()
    hook = cd.build_capture_hook(
        net, cfg, seed=9001, steps=[20], sink=saved.append, provider=Provider()
    )
    hook(StepCtx(net, torch.randn(15, 5), torch.arange(15) % 5, 20, device))

    a, data = measure.construct(saved[0], device, 3)
    groups = len(net.get_param_groups())
    assert len(a["geometry"]["coupling"]) == groups * (groups - 1) // 2

    assert a["geometry"]["additivity"]["error"] < 1e-4
    assert set(data["deltas"]) == {"full", "rest", "ctrl_U", "off"}
    assert set(a["gates"]) == set(measure.GATED)
    assert a["control"]["gram_after"] <= 1e-9
    verify.validate_readings(a["reads"], 3)


def test_guard_data_and_symlink_overlap(tmp_path):
    """Reject run and input directories that resolve to the same path or contain one another."""
    data = tmp_path / "input"
    data.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(data, target_is_directory=True)

    for root in (data, data / "run", tmp_path, alias / "run"):
        with pytest.raises(ValueError):
            cli.guard_run(data, root)

    cli.guard_run(data, tmp_path / "results")


def test_resume_preserves_frozen_outputs(tmp_path):
    """Require a committed phase A receipt before starting transfer."""
    from off_block_hessian.experiments.direction.series import measure_phase

    job = records.Run(None, tmp_path / "run", torch.device("cpu"))
    folder = records.seed_dir(job, 101)
    records.atomic_json(folder / "capture.json", {"qc": "PASS"})

    with pytest.raises(FileNotFoundError) as error:
        measure_phase(job, 101, "B")
    assert error.value.filename == str(folder / "A.json")
    assert not (folder / "B.json").exists()


def test_report_neither_writes_to_the_input_nor_claims_unverified_results(tmp_path):
    """Write only a diagnostic, to a separate directory, when the source is incomplete."""
    from off_block_hessian.experiments.direction.report import report

    source = tmp_path / "source"
    dest = tmp_path / "results"
    source.mkdir()
    report(source, dest, "resnet50-cars")

    assert (dest / "REPORT.md").is_file()
    assert not any(source.iterdir())
    assert not (dest / "analysis.json").exists()
    with pytest.raises(FileExistsError):
        report(source, dest, "resnet50-cars")
