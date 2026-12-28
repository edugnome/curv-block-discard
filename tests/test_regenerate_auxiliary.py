"""Exercise offline checkpoint training plans and the pilot on synthetic CPU batches."""

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

# isort: split

from typing import Any

import pytest
import torch
from torch import nn

from off_block_hessian import cli
from off_block_hessian.experiments import arguments, block_profiles, capture, data

# isort: split

from off_block_hessian.experiments import protocol, provenance, runtime
from off_block_hessian.experiments import regenerate_auxiliary as auxiliary
from off_block_hessian.experiments.direction import snapshot
from off_block_hessian.experiments.frozen_branches import BranchTape

# isort: split

from off_block_hessian.analysis.statistics import checkpoint_epochs
from off_block_hessian.records import factors, residual_ablation, residual_candidates
from off_block_hessian.records.integrity import checksum


@pytest.fixture
def local_cli(monkeypatch):
    """Keep the CLI drivers in process so they see the synthetic model and data."""
    cpu = torch.device("cpu")

    def dispatch(argv, *, env):
        """Restore the parent's random streams between simulated child processes."""
        with runtime.isolated_execution(runtime.execution_state(cpu), device=cpu):
            return subprocess.CompletedProcess(argv, cli.main(argv[4:]))

    monkeypatch.setattr(auxiliary, "subprocess", SimpleNamespace(run=dispatch))
    monkeypatch.setattr(provenance, "code_provenance", lambda: {})


def _cifar(tmp_path: Path) -> list[str]:
    """Use separate local inputs and outputs, including spaces in directory names."""
    inputs = ["cifar", "--data-root", str(tmp_path / "local images")]
    return [*inputs, "--output", str(tmp_path / "new"), "--device", "cpu"]


def test_preview_preserves_both_schedules(tmp_path, capsys):
    """Parse both schedules with the training driver and check that preview leaves the output absent."""
    auxiliary.main(_cifar(tmp_path))
    jobs = json.loads(capsys.readouterr().out)
    assert not (tmp_path / "new").exists()

    parser = argparse.ArgumentParser()
    arguments.block_profiles(parser)

    schedules = {}
    for job in jobs:
        opts = parser.parse_args(job["argv"][6:])
        assert opts.data_root == tmp_path / "local images"
        cfg = block_profiles.build_config(opts)

        assert cfg.save_checkpoints and cfg.restore_checkpoints_dir is None
        assert cfg.with_rank1 and cfg.n_probes == cfg.probe_sweep[1]

        (seed,) = cfg.training.seeds
        assert (cfg.training.epochs, seed) not in schedules
        assert cfg.num_workers == 2
        schedules[cfg.training.epochs, seed] = cfg

    assert set(schedules) == {(e, s) for e in (100, 300) for s in residual_candidates.SEEDS}
    assert len({c.output_dir for c in schedules.values()}) == len(schedules)
    short, long = schedules[100, 42], schedules[300, 42]
    assert short.archs == long.archs == ["resnet18", "plain_resnet18"]
    assert short.dataset == long.dataset == "cifar100"

    assert short.granularity == ["block", "layer"] and not long.granularity
    assert checkpoint_epochs(100, short.checkpoint_epochs) == [0, 50, 100]
    assert checkpoint_epochs(300, long.checkpoint_epochs) == list(range(0, 301, 25))
    assert short.probe_sweep == [10, 30, 100] and long.probe_sweep == [30, 100, 300]


def test_cifar_weights_round_trip(tmp_path, monkeypatch, local_cli):
    """Train tiny classifiers and restore the weights under each independent schedule."""
    (tmp_path / "local images").mkdir()
    batch = [(torch.eye(2), torch.tensor([0, 1]))]
    monkeypatch.setattr(block_profiles, "get_cifar100_image_loaders", lambda size: (batch, batch))

    monkeypatch.setattr(
        block_profiles, "_build_model", lambda cfg, arch: nn.Linear(2, cfg.num_classes)
    )

    def skip_curvature(*args, **kwargs):
        """Return synthetic curvature results while exercising optimisation and serialisation."""
        return dict(phi=0.0, test_acc=0.0, diag_frob={}, coupling={})

    monkeypatch.setattr(block_profiles, "_measure_checkpoint", skip_curvature)
    auxiliary.main([*_cifar(tmp_path), "--execute"])
    weights = {}

    for epochs in (100, 300):
        for seed in residual_candidates.SEEDS:
            root = tmp_path / "new" / f"epochs_{epochs}" / f"seed_{seed}"
            config = json.loads((root / "results.json").read_text())["meta"]["config"]
            requested = checkpoint_epochs(epochs, config["checkpoint_epochs"])

            assert config["training"]["seeds"] == [seed]
            for arch in config["archs"]:
                saved = protocol.load_checkpoints(root, arch=arch, seed=seed, epochs=requested)
                assert not torch.equal(saved[0]["weight"], saved[epochs]["weight"])
                weights[epochs, arch, seed] = saved[0]["weight"]

    for arch in config["archs"]:
        for seed in residual_candidates.SEEDS:
            assert torch.equal(weights[100, arch, seed], weights[300, arch, seed])


def test_failure_prevents_more_training(tmp_path, monkeypatch):
    """A failed first run stops the schedule and reserves its output directory."""
    (tmp_path / "local images").mkdir()
    args = [*_cifar(tmp_path), "--execute"]
    monkeypatch.setenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", "1")
    calls = []

    def fail(argv, *, env):
        """Simulate a failed isolated worker with downloads disabled."""
        assert env["OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS"] == "0"
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 3)

    monkeypatch.setattr(auxiliary, "subprocess", SimpleNamespace(run=fail))
    with pytest.raises(SystemExit) as error:
        auxiliary.main(args)
    assert error.value.code == 3

    with pytest.raises(FileExistsError):
        auxiliary.main(args)
    assert len(calls) == 1


def test_protect_local_inputs(tmp_path):
    """Reject indirect writes into a cache as well as an occupied output link."""
    cache = tmp_path / "weights"
    cache.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(cache, target_is_directory=True)

    (tmp_path / "cars").mkdir()
    args = ["pilot", "--data-root", str(tmp_path / "cars"), "--torch-home", str(cache)]
    with pytest.raises(ValueError):
        auxiliary.main([*args, "--output", str(alias / "inside"), "--execute"])
    assert not (cache / "inside").exists()

    link = tmp_path / "link"
    link.symlink_to(tmp_path / "unused")
    with pytest.raises(FileExistsError):
        auxiliary.main([*args, "--output", str(link)])


class _Classifier(nn.Module):
    """A small six-block model with both kinds of branch intervention."""

    def __init__(self, classes: int):
        """Give each block a separate linear map into two spatial channels."""
        super().__init__()
        self.classes = classes
        layers = {k: nn.Linear(2, 8, bias=False) for k in residual_candidates.GROUPS}
        self.blocks = nn.ModuleDict(layers)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        """Mix all parameter groups before choosing the largest activation."""
        hidden = sum(block(x) for block in self.blocks.values())
        logits = self.pool(self.relu(hidden.reshape(-1, 2, 2, 2))).flatten(1)
        return nn.functional.pad(logits, (0, self.classes - 2))

    def get_param_groups(self):
        """Retain the six stage identities required by loading preflight."""
        return {key: list(block.parameters()) for key, block in self.blocks.items()}


def _local_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Substitute a synthetic batch and model, with empty files for the input checks."""
    from off_block_hessian.experiments import training_comparison

    cars, cache = tmp_path / "cars", tmp_path / "torch"
    annotations = cars / "car_devkit" / "devkit" / "cars_train_annos.mat"
    weights = cache / "hub" / "checkpoints" / "resnet50-11ad3fa6.pth"

    for path in (annotations, weights):
        path.parent.mkdir(parents=True)
        path.touch()

    def loaders(size, **options):
        """Use the same labelled examples throughout each small trajectory."""
        x = torch.tensor([[1.0, 0.3], [0.2, 0.4], [-0.3, 0.7], [-0.8, 1.4]])
        return [(x, torch.tensor([0, 1, 0, 1]))], []

    # The in-process workers share one installed snapshot, even during local edits.
    package = snapshot.current_sources()
    monkeypatch.setattr(snapshot, "current_sources", lambda: package)

    profile = SimpleNamespace(checkpoint=weights.name, weight_sha256=checksum(weights))
    monkeypatch.setattr(auxiliary, "ORIGINAL_DIRECTION", profile)
    monkeypatch.setattr(data, "get_stanford_cars_loaders", loaders)

    monkeypatch.setattr(
        training_comparison, "build_model", lambda cfg: _Classifier(cfg.num_classes)
    )
    return ["pilot", "--data-root", str(cars), "--torch-home", str(cache), "--device", "cpu"]


def _check_endpoints(directory: Path, state: dict[str, Any], digest: str) -> None:
    """Recover the proposal, reference derivatives and discrete branch patterns."""

    def read(name: str) -> dict[str, Any]:
        """Deserialise only synthetic tensors and primitive values."""
        return torch.load(directory / name, weights_only=True, map_location="cpu")

    decision = read("decision_bundle.pt")
    assert decision["capture_sha256"] == digest
    basis = factors.to_space(decision["subspace"])
    correction = basis.lift(decision["coordinates"]["original"])
    assert torch.equal(state["d0"] + correction, decision["raw_d1"])

    reference = read("base_geometry.pt")["reference_jet"]
    assert torch.equal(reference["gradient"], state["g0"])
    tape = BranchTape.from_payload(read("branches.pt"))
    assert {event.kind for event in tape.events} == {"relu", "pool"}

    for mode in ("native", "sham", "relu", "pool", "both"):
        jet = read(f"jet_{mode}.pt")
        torch.testing.assert_close(jet["gradient"], reference["gradient"])
        for name, vector in reference["hvps"].items():
            torch.testing.assert_close(jet["hvps"][name], vector)


def test_modified_weights_block_capture(tmp_path, monkeypatch, local_cli):
    """Reject an unexpected weight file before creating any trajectory."""
    args = _local_inputs(tmp_path, monkeypatch)
    cached = tmp_path / "torch" / "hub" / "checkpoints" / auxiliary.ORIGINAL_DIRECTION.checkpoint
    cached.write_bytes(b"not the expected weights")
    output = tmp_path / "study"

    with pytest.raises(ValueError):
        auxiliary.main([*args, "--output", str(output), "--execute"])
    assert not output.exists()


def test_pilot_from_capture_to_both_frozen_draws(tmp_path, monkeypatch, local_cli):
    """Run the public drivers in process, including both calibrations and all draws."""
    args = _local_inputs(tmp_path, monkeypatch)
    output = tmp_path / "study"
    auxiliary.main([*args, "--output", str(output), "--execute"])

    root = output / "retained" / "residual_ablation_v2"
    context = residual_ablation.load_final_context(
        root / "final_registration.json", root / "smoke" / "thresholds.json"
    )

    endpoint_file = output / "calibration/endpoints/thresholds.json"
    calibration = json.loads(endpoint_file.read_text())

    for entry in context["registration"]["capture_roster"]:
        state, manifest = capture.load_capture(Path(entry["capture_path"]))
        seed, step = state["seed"], state["step"]
        name = f"seed_{seed}_step_{step:06d}"
        _check_endpoints(output / "diagnostics" / name, state, manifest["sha256"])

        assert manifest["provenance"]["seeds"] == [seed]
        assert manifest["provenance"]["steps"] == [*residual_candidates.STEPS, 600]

        fixed = json.loads((output / "diagnostics" / name / "thresholds.json").read_text())
        assert Path(fixed["registration_file"]) == endpoint_file.resolve()
        assert fixed["calibration_capture_sha256"] == calibration["calibration_capture_sha256"]
        assert fixed["gain_floor"] == calibration["gain_floor"]

        directory = root / "final" / name
        record, _ = residual_ablation.read_final_run(directory, context)
        assert record["result"]["capture_sha256"] == manifest["sha256"]

        for draw in residual_candidates.DRAWS:
            result = record["result"]["drawsets"][draw]
            geometry = result["factored_geometry"]
            path = directory / geometry["filename"]
            factor = factors.load_factor(path, geometry, (seed, step, draw))

            space = factors.to_space(factor["subspace"])
            assert space.dim == state["d0"].numel()
            assert list(map(list, space.pairs)) == result["selected_pairs"]


def test_frozen_calibration_skips_the_extra_endpoint_probe(tmp_path, capsys):
    """An independently fixed floor must apply to every measurement, including 42/60."""
    fixed = tmp_path / "thresholds.json"
    args = ["pilot", "--data-root", str(tmp_path / "cars"), "--torch-home", str(tmp_path / "cache")]
    auxiliary.main([*args, "--endpoint-thresholds", str(fixed), "--output", str(tmp_path / "run")])

    commands = [j["argv"] for j in json.loads(capsys.readouterr().out)]
    probes = [c for c in commands if "probe" in c]
    assert probes and all(c[c.index("--thresholds") + 1] == str(fixed) for c in probes)
    assert any("smoke" in c for c in commands)


def test_pilot_accepts_a_separate_calibration_file(tmp_path, monkeypatch):
    """Check a frozen threshold file before launching any training processes."""
    from dataclasses import asdict

    args = _local_inputs(tmp_path, monkeypatch)
    fixed = tmp_path / "fixed.json"
    values = asdict(capture.DEFAULT_TOLERANCES)
    fixed.write_text(json.dumps(dict(tolerances=values, gain_floor=values["gain_floor"])))

    args += ["--output", str(tmp_path / "run"), "--endpoint-thresholds", str(fixed)]
    parsed = auxiliary._parser().parse_args([*args, "--execute"])
    auxiliary._validate(parsed)

    fixed.write_text(json.dumps(dict(tolerances=values, gain_floor=-1)))
    with pytest.raises(ValueError):
        auxiliary._validate(parsed)
    assert not parsed.output.exists()
