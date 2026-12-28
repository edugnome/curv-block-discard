"""Exercise independent capture, frozen transfer and mass selection on a small CPU model."""

from pathlib import Path

import pytest
import torch

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.corrections.subspace import Degenerate
from off_block_hessian.experiments import regenerate_trajectory, runtime
from off_block_hessian.experiments.config import ORIGINAL_DIRECTION, DirectionProfile
from off_block_hessian.experiments.direction import batches, capture, measure, records

# isort: split

from off_block_hessian.experiments.direction import regeneration, snapshot, verify
from off_block_hessian.records.sensitivity_inputs import PrimaryState, TrainingIndex
from tests.direction.test_sensitivity_series import Network


def _args(root: Path, cell: str, seed: int, output: Path) -> list[str]:
    """Point the command at disposable local inputs."""
    data = ["--data-root", str(root / "images"), "--torch-home", str(root / "cache")]
    return [cell, str(seed), *data, "--output", str(output)]


def _inputs(root: Path) -> tuple[Path, Path]:
    """Prepare empty, disjoint dataset and weight directories."""
    images, cache = root / "images", root / "cache"
    images.mkdir()
    (cache / "hub/checkpoints").mkdir(parents=True)
    return images, cache


def test_protect_inputs_and_incomplete_output(tmp_path, monkeypatch):
    """Reject paths that overlap inputs and reserve the directory after a failed input check."""
    data, cache = _inputs(tmp_path)
    alias = tmp_path / "link"
    alias.symlink_to(data, target_is_directory=True)
    profile = ORIGINAL_DIRECTION

    def run(output: Path) -> None:
        """Try the same command with different output locations."""
        regenerate_trajectory.main(_args(tmp_path, profile.name, measure.SEEDS[-1], output))

    for path in (Path("relative"), data / "out", cache / "out", alias / "out"):
        with pytest.raises(ValueError):
            run(path)

    monkeypatch.setattr(regeneration, "_device", lambda: torch.device("cpu"))
    output = tmp_path / "fresh"
    weight = cache / "hub/checkpoints" / profile.checkpoint
    weight.write_bytes(b"not the specified weights")

    with pytest.raises(ValueError):
        run(output)
    assert weight.read_bytes() == b"not the specified weights"
    with pytest.raises(FileExistsError):
        run(output)


def test_local_study_only(tmp_path, monkeypatch):
    """Reject the technical seed and require local inputs even if downloads are enabled."""
    _inputs(tmp_path)
    cell = ORIGINAL_DIRECTION.name
    output = tmp_path / "unused"
    monkeypatch.setattr(regeneration, "_device", lambda: torch.device("cpu"))

    with pytest.raises(SystemExit):
        regenerate_trajectory.main(_args(tmp_path, cell, 9001, output))
    monkeypatch.setenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", "1")
    with pytest.raises(ValueError):
        regenerate_trajectory.main(_args(tmp_path, cell, measure.SEEDS[0], output))

    assert not output.exists()


def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the real training hook and readbacks but use a CPU random stream."""
    device = torch.device("cpu")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(regeneration, "_device", lambda: device)
    backend = runtime.execution_state(device)["backend"]

    monkeypatch.setattr(records.Run, "gpu", lambda self: dict(backend=backend))
    monkeypatch.setattr(capture.training_comparison, "build_model", lambda *a, **kw: Network())
    monkeypatch.setattr(measure, "build_model", lambda cfg: Network())
    size = sum(p.numel() for p in Network().parameters())
    monkeypatch.setattr(DirectionProfile, "parameters", size)

    def payload(state: PrimaryState) -> dict:
        """Load the verified capture with only the recorded CPU RNG state."""
        return capture.load_snapshot(state.job, state.a["seed"], state.a["step"], state.meta)

    monkeypatch.setattr(PrimaryState, "payload", payload)
    monkeypatch.setattr(torch.hub, "set_dir", lambda path: None)
    modules = (capture, measure, regeneration)
    files = [Path(m.__file__).resolve() for m in modules if m.__file__]
    monkeypatch.setattr(snapshot, "scientific_files", lambda: files)


def _toy_data(root: Path, patch: pytest.MonkeyPatch) -> None:
    """Replace image decoding and shape checks with indexed, synthetic feature vectors."""
    data, cache = _inputs(root)
    for i in range(320):
        (data / str(i)).write_text(str(i))
    patch.setattr(DirectionProfile, "train_size", 320)

    path = cache / "hub/checkpoints" / "toy.pth"
    path.write_bytes(b"synthetic initialisation")
    patch.setattr(DirectionProfile, "weight_sha256", records.sha(path))
    patch.setattr(DirectionProfile, "checkpoint", path.name)
    patch.setattr(records, "_annotations", lambda *args: {})

    generator = torch.Generator().manual_seed(7)
    x = torch.randn(320, len(Network().parts), 4, generator=generator)
    y = torch.arange(len(x)) % 3

    def pool_init(pool, base, profile):
        """Use the standard transfer sampler and distinct, labelled source files."""
        pool.profile = profile
        pool.train = list(range(profile.train_size))
        pool.labels = dict(enumerate(y.tolist()))
        pool.samples = {i: (str(base / str(i)), label) for i, label in pool.labels.items()}

        pool.images = list(zip(x, y, strict=True))
        pool.ordered = list(pool.samples.values())
        pool.positions = {i: i for i in pool.train}

    def loader(samples, ids, *, batch_size, **kwargs):
        """Supply complete labelled training batches with the original sample IDs."""
        return [(x[group], y[group], group) for group in torch.tensor(ids).split(batch_size)]

    def check_batch(self, batch, ids, hashes=None):
        """Check the correspondence between stored tensors and source IDs."""
        assert batch["ids"] == ids
        assert torch.equal(batch["x"], x[ids])
        assert torch.equal(batch["y"], y[ids])

    patch.setattr(batches.TrainingPool, "__init__", pool_init)
    patch.setattr(batches.data, "image_train_loader", loader)
    patch.setattr(batches.TrainingPool, "check_batch", check_batch)
    patch.setattr(TrainingIndex, "check_batch", check_batch)
    patch.setattr(capture, "check_payload", lambda *args: None)


def _check_saved(root: Path, seed: int, step: int, *, mass: bool) -> dict:
    """Bind every tensor to its state and compare both draws on the same transfer inputs."""
    manifest = records.read(root / "manifest.json")
    p = measure.safe_load(root / "state.pt", manifest["sha256"])
    assert (p["seed"], p["step"], p["phase"]) == (seed, step, capture.cd.PHASE)
    assert p["config"]["training"]["max_steps"] == measure.STEPS[-1] + 1

    obs = records.read(root / "observations.json")
    assert ("M" in obs) == mass
    primary, sensitivity = obs["P"], obs["S"]
    assert primary["a"]["geometry"]["seeds"] != sensitivity["a"]["geometry"]["seeds"]
    assert primary["b"]["batches"] == sensitivity["b"]["batches"]

    for draw, entry in obs.items():
        a = entry["a"]
        obj = measure.safe_load(root / "corrections" / f"{draw}.pt", a["factors"]["sha256"])
        assert a["capture_sha256"] == obj["capture_sha256"] == manifest["sha256"]
        assert measure.scales(p["d0"], obj["deltas"]) == a["scales"]

    if mass:
        assert "b" not in obs["M"]
        pairs.check_geometry(primary["a"]["geometry"], obs["M"]["a"]["geometry"])

    used = set(p["ids"])
    for name in verify.B_NAMES:
        batch = primary["b"]["batches"][name]
        data = measure.safe_load(root / "batches" / f"{name}.pt", batch["sha256"])
        assert not used.intersection(data["ids"])

        used.update(data["ids"])
        assert runtime.tensor_sha256(data["x"]) == batch["x_sha256"]
    return obs


@pytest.mark.parametrize(
    "cell,seed", [(ORIGINAL_DIRECTION.name, measure.SEEDS[-1]), (pairs.CELLS[0], measure.SEEDS[0])]
)
def test_independent_trajectory(tmp_path, monkeypatch, cell, seed):
    """Run K-FAC, both coupled draws and the applicable mass construction on CPU."""

    _cpu(monkeypatch)
    _toy_data(tmp_path, monkeypatch)
    output = tmp_path / "new"
    regenerate_trajectory.main(_args(tmp_path, cell, seed, output))

    states = []
    for step in measure.STEPS:
        root = output / pairs.label(cell, seed, step)
        states.append(_check_saved(root, seed, step, mass=cell in pairs.CELLS))

    for draw in ("P", "S"):
        barrier = states[0][draw]["b"]["frozen_a_sha256"]
        assert all(state[draw]["b"]["frozen_a_sha256"] == barrier for state in states)


def test_degenerate_sensitivity_stops_before_transfer(tmp_path, monkeypatch):
    """A degenerate final draw blocks transfer for the entire set, including earlier valid draws."""
    _cpu(monkeypatch)
    _toy_data(tmp_path, monkeypatch)
    construct = measure.construct
    reached_last = False

    def fail_last(p, *args, **kwargs):
        """Remove the last sensitivity subspace after successful primary measurement."""
        nonlocal reached_last
        if kwargs.get("paired") is not None and p["step"] == measure.STEPS[-1]:
            reached_last = True
            raise Degenerate("synthetic degeneracy")

        return construct(p, *args, **kwargs)

    def unexpected_transfer(*args):
        """Any sensitivity evaluation on B before the barrier would invalidate the run."""
        pytest.fail("premature sensitivity transfer")

    monkeypatch.setattr(measure, "construct", fail_last)
    monkeypatch.setattr(PrimaryState, "batch", unexpected_transfer)
    args = _args(tmp_path, ORIGINAL_DIRECTION.name, measure.SEEDS[-1], tmp_path / "incomplete")

    with pytest.raises(ValueError):
        regenerate_trajectory.main(args)
    assert reached_last
