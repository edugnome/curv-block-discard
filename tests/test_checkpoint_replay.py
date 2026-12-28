"""Synthetic checkpoint trials, transfer readings and curvature at frozen weights."""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch
from torch import nn

from off_block_hessian.experiments import capture, checkpoint_data, runtime
from off_block_hessian.experiments.config import Exp7Config
from off_block_hessian.experiments.direction import measure
from off_block_hessian.experiments.models import SegmentedMLP
from off_block_hessian.records.checkpoints import Checkpoint

CPU = torch.device("cpu")


class _Classifier(nn.Module):
    """Stochastic classifier whose group order differs from module order."""

    def __init__(self):
        """Use double precision for the finite-difference curvature check."""
        super().__init__()
        self.norm = nn.BatchNorm1d(2)
        self.drop = nn.Dropout(p=0.25)
        self.head = nn.Linear(2, 2)

        self.double()

    def get_param_groups(self):
        """Place the classifier before normalisation in the flat vector."""
        return dict(head=list(self.head.parameters()), norm=list(self.norm.parameters()))

    def forward(self, x):
        """Perturb the normalised features only in training mode."""
        return self.head(self.drop(self.norm(x)))


def _observations(value: float, scale: float, transfer: bool) -> dict:
    """Distinguish the batches and give deliberately non-native scale factors."""
    scales = dict(full_B=scale, rest_F=1 / scale, base_scaled=1 + scale)
    gates = {k: {"accepted": False} for k in measure.GATED}
    losses = dict.fromkeys(measure.ARMS, value)
    record = {"a": dict(reads=[losses], gates=gates, scales=scales)}

    if transfer:
        reads = {f"B{i}": [dict.fromkeys(measure.ARMS, value + i)] for i in range(1, 5)}
        record["b"] = dict(reads=reads)
    return record


class _Archive:
    """A saved classifier with independently accessible observations and tensors."""

    def __init__(self, model, x, y):
        """Simulate a CUDA capture with incompatible arithmetic settings on CPU."""
        self.index = dict(cell="synthetic", seed=7, step=3, draws="PSM")
        self.observations = {"P": _observations(1.0, 0.1, True)}
        self.observations["S"] = _observations(2.0, 0.4, True)
        self.observations["M"] = _observations(3.0, 0.8, False)

        self.model = model
        layout = capture.parameter_layout(model)
        cfg = Exp7Config(model="mlp", dataset="synthetic", num_classes=2)
        modes = {k: m.training for k, m in model.named_modules()}
        d0 = torch.randn(layout[-1]["stop"], dtype=x.dtype) * 0.03

        saved = runtime.execution_state(CPU)
        saved.update(cuda_device=4, torch_cuda=torch.zeros(1, dtype=torch.uint8))
        backend = saved["backend"]
        backend["matmul_tf32"] = not backend["matmul_tf32"]
        backend["cublas_workspace_config"] = ":16:8"

        self.payload = dict(x=x, y=y, d0=d0, g0=-3 * d0, runtime=saved, layout=layout)
        self.payload.update(config=asdict(cfg), modes=modes, state_dict=model.state_dict())
        self.transfers = {"B3": dict(x=x.flip(0), y=y)}
        self.corrections: dict[str, dict] = {}

    def state(self):
        """Return the state directly so changes to the archive are observable."""
        return self.payload

    def batch(self, name):
        """Refuse to materialise a batch other than the one supplied."""
        return self.transfers[name]

    def factors(self, draw):
        """Only expose the requested correction set."""
        return self.corrections[draw]

    def direct(self, batch, step):
        """Measure an actual parameter update on a disposable classifier copy."""
        model = deepcopy(self.model)
        params = [p for group in model.get_param_groups().values() for p in group]
        updated = nn.utils.parameters_to_vector(params).detach() + step
        nn.utils.vector_to_parameters(updated, params)

        data = self.payload if batch == "A" else self.transfers[batch]
        with torch.no_grad():
            return float(nn.functional.cross_entropy(model(data["x"]), data["y"]))


@pytest.fixture
def archive():
    """Build a small checkpoint that the normal offline model factory supports."""
    with runtime.isolated_execution(runtime.execution_state(CPU), device=CPU):
        torch.default_generator.manual_seed(27)
        return _Archive(SegmentedMLP(num_classes=2), torch.randn(4, 64), torch.tensor([1, 1, 0, 0]))


@pytest.mark.parametrize(("draw", "batch"), [("P", "A"), ("S", "B3"), ("M", "A")])
def test_replay_measures_fixed_steps_before_acceptance(archive, draw, batch):
    """Match direct updates, even when A rejected every proposal and norms differ."""
    d = archive.payload["d0"]
    f, r, c = d.roll(1), d.roll(2), d.roll(3)
    archive.corrections[draw] = {"deltas": dict(full=f, rest=r, ctrl_U=c, off=f - r)}

    record = archive.observations[draw]
    scale = record["a"]["scales"]
    steps = dict(theta=0 * d, base=d, full=d + f, rest=d + r, ctrl_U=d + c, off=d + (f - r))
    steps.update(rest_F=d + r * scale["rest_F"], full_B=d + f * scale["full_B"])
    steps["base_scaled"] = d * scale["base_scaled"]

    expected = {k: archive.direct(batch, step) for k, step in steps.items()}
    reads = record["a"]["reads"] if batch == "A" else record["b"]["reads"][batch]
    errors = {k: abs(loss - reads[0][k]) for k, loss in expected.items()}
    before = runtime.execution_state(CPU)

    report = checkpoint_data.replay(archive, draw, batch)
    assert measure.same_runtime(before, runtime.execution_state(CPU))
    assert report["recorded"] == reads[0]
    assert report["replayed"] == pytest.approx(expected)
    assert report["absolute_error"] == pytest.approx(errors)

    assert report["max_absolute_error"] == pytest.approx(max(errors.values()))


@pytest.fixture
def stochastic(monkeypatch):
    """Freeze a model with mixed training modes and an active dropout layer."""
    monkeypatch.setattr(measure, "build_model", lambda cfg: _Classifier())

    with runtime.isolated_execution(runtime.execution_state(CPU), device=CPU):
        torch.default_generator.manual_seed(15)
        model = _Classifier()
        model.head.eval()
        yield _Archive(model, torch.randn(6, 2, dtype=torch.float64), torch.arange(6) % 2)


def test_custom_step_and_hvp_preserve_streams_modes_and_buffers(stochastic):
    """Reproduce training-mode dropout and isolate BatchNorm updates from the live model."""
    saved = stochastic.payload["runtime"]
    direction = stochastic.payload["d0"] * 10
    reference = stochastic.direct("A", direction)
    before = runtime.execution_state(CPU)

    with checkpoint_data.evaluation(stochastic) as trial:
        modes = {k: m.training for k, m in trial.model.named_modules()}
        assert modes == stochastic.payload["modes"]
        assert runtime.execution_state(CPU)["backend"] == before["backend"]
        assert trial.loss(direction) == pytest.approx(reference)

        torch.rand(12)
        assert trial.loss(direction) == pytest.approx(reference)
        cur = trial.curvature()
        assert cur.loss == pytest.approx(trial.loss(0 * direction))

        h = 1e-3
        centred = trial.loss(h * direction) + trial.loss(-h * direction) - 2 * cur.loss
        quadratic = float(direction @ cur.hvp(direction))
        assert centred / h**2 == pytest.approx(quadratic, abs=1e-7)

        state = trial.model.state_dict()
        for k, tensor in stochastic.model.state_dict().items():
            assert torch.equal(tensor, state[k])

    assert measure.same_runtime(before, runtime.execution_state(CPU))
    assert saved["cuda_device"] == 4
    assert saved["backend"] != before["backend"]


@pytest.mark.parametrize("bad", ["too long", "non-finite", "broadcast"])
def test_invalid_step_restores_callers_random_stream(archive, bad):
    """Reject malformed displacement vectors and restore the caller’s random streams."""
    d = archive.payload["d0"]
    steps = {"too long": d.repeat(2), "non-finite": d * torch.inf, "broadcast": d[:1]}
    before = runtime.execution_state(CPU)

    with pytest.raises(ValueError), checkpoint_data.evaluation(archive) as trial:
        torch.rand(1)
        trial.loss(steps[bad])
    assert measure.same_runtime(before, runtime.execution_state(CPU))


def test_unmeasured_draw_or_batch_has_no_replay(archive):
    """Require the selected mass draw and transfer batch to have recorded observations."""
    with pytest.raises(ValueError):
        checkpoint_data.replay(archive, "M", "B3")

    del archive.observations["M"]
    with pytest.raises(ValueError):
        checkpoint_data.replay(archive, "M", "A")


def test_incomplete_or_invalid_observations_cannot_be_compared(archive):
    """A descriptive comparison still requires a genuine loss at every endpoint."""
    losses = archive.observations["P"]["a"]["reads"][0]
    losses["off"] = None
    with pytest.raises(ValueError):
        checkpoint_data.replay(archive, "P", "A")

    del losses["off"]
    with pytest.raises(ValueError):
        checkpoint_data.replay(archive, "P", "A")


def test_cli_compares_the_requested_transfer_with_its_own_draw(archive, monkeypatch, capsys):
    """The selected transfer reference agrees between inspection and replay."""
    monkeypatch.setattr(Checkpoint, "open", lambda path, **kwargs: archive)
    empty = torch.zeros_like(archive.payload["d0"])
    deltas = dict.fromkeys(("full", "rest", "ctrl_U", "off"), empty)
    archive.corrections["S"] = {"deltas": deltas}

    args = ["synthetic.zip", "--draw", "S"]
    checkpoint_data.main(["inspect", *args])
    observed = json.loads(capsys.readouterr().out)
    checkpoint_data.main(["replay", *args, "--batch", "B3"])
    report = json.loads(capsys.readouterr().out)

    assert report["recorded"] == observed["B"]["B3"]
    assert report["recorded"] != observed["A"]
    assert report["replayed"]["full"] == report["replayed"]["base"]


def test_observation_export_excludes_repeats_and_preserves_destinations(archive, tmp_path):
    """Export one loss row per measured batch and keep reverse checks in the raw record."""
    archive.observations["M"]["a"]["reverse_qc"] = {"base": 99.0}
    out = tmp_path / "export"
    checkpoint_data.export(archive, out)

    with (out / "losses.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    actual = {(row["draw"], row["batch"]): float(row["base"]) for row in rows}
    expected = {}

    for draw, record in archive.observations.items():
        expected[draw, "A"] = record["a"]["reads"][0]["base"]

        for name, readings in record.get("b", {}).get("reads", {}).items():
            expected[draw, name] = readings[0]["base"]
    assert actual == expected and len(rows) == len(expected)
    with pytest.raises(FileExistsError):
        checkpoint_data.export(archive, out)

    assert json.loads((out / "observations.json").read_text()) == archive.observations
