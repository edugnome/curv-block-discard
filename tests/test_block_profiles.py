"""ResNet partitions, checkpoint replay and probe streams on synthetic images."""

import argparse
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev

# isort: split

from typing import Any
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import get_model, get_model_weights

from off_block_hessian.experiments import arguments

# isort: split

from off_block_hessian.experiments import block_profiles as profiles
from off_block_hessian.experiments import config, data, models
from off_block_hessian.experiments.config import Exp8Config
from off_block_hessian.experiments.phi import measure_phi
from off_block_hessian.experiments.regroup import Regrouped

_DEVICE = torch.device("cpu")


@pytest.fixture
def image_loaders(monkeypatch: pytest.MonkeyPatch) -> list[DataLoader]:
    """Use a fixed validation split and track the training streams used by the runner."""

    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 16, 16, generator=gen)
    y = torch.randint(0, 10, (4,), generator=gen)
    dataset = TensorDataset(x, y)

    streams: list[DataLoader] = []

    def loaders(batch_size: int) -> tuple[DataLoader, DataLoader]:
        """Create new loaders for the same images."""
        train = DataLoader(dataset, batch_size=batch_size)
        streams.append(train)
        return train, DataLoader(dataset, batch_size=batch_size)

    monkeypatch.setattr(profiles, "get_cifar100_image_loaders", loaders)
    return streams


def _config(epochs: int = 0, **options: Any) -> Exp8Config:
    """Measure a single initialisation or a short training run on the image fixture."""
    base = Exp8Config(
        archs=["resnet18"], num_classes=10, n_probes=1, hessian_batch_size=2
    )

    training = replace(
        base.training, epochs=epochs, seeds=[7], batch_size=2, deterministic=False
    )
    checkpoints = ["init", "final"] if epochs else ["init"]
    return replace(base, training=training, checkpoint_epochs=checkpoints, **options)


def _measure(**options: Any) -> dict[str, Any]:
    """Return the unaveraged initial checkpoint report."""
    cfg = _config(**options)
    bundle = profiles.Exp8Runner(cfg, _DEVICE).run()
    entry = bundle[cfg.archs[0]]["init"]
    return entry["seeds"][f"seed_{cfg.training.seeds[0]}"]


@torch.no_grad()
def classifier_logits(
    model: models.SegmentedResNet18 | models.SegmentedMLP,
    inputs: torch.Tensor, classes: int,
) -> torch.Tensor:
    """Require a complete trainable partition and one finite logit per class."""

    groups = model.get_param_groups()
    assert len(groups) > 1 and all(groups.values())
    grouped = sorted(id(p) for params in groups.values() for p in params)
    assert grouped == sorted(id(p) for p in model.parameters() if p.requires_grad)

    logits = model.eval()(inputs)
    assert logits.shape == (len(inputs), classes)
    assert torch.isfinite(logits).all()
    return logits


def image_parameter_budget(name: str, classes: int) -> int:
    """Count parameters from the reference classifier’s shapes on the meta device."""
    with torch.device("meta"):
        reference = get_model(name, num_classes=classes, weights=None)
    return sum(p.numel() for p in reference.parameters())


def cache_zero_backbone(
    monkeypatch: pytest.MonkeyPatch, root: Path, profile: config.DirectionProfile,
) -> None:
    """Supply only the requested weight revision with input-independent features."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(root))

    checkpoint = root / "checkpoints" / profile.checkpoint
    checkpoint.parent.mkdir()
    checkpoint.touch()
    with torch.device("meta"):
        shapes = get_model(profile.model, weights=None).state_dict()

    state = {
        key: torch.zeros((), dtype=t.dtype).expand(t.shape) for key, t in shapes.items()
    }
    weights = get_model_weights(profile.model)[profile.weights]
    monkeypatch.setattr(weights, "get_state_dict", lambda **kwargs: state)


@torch.no_grad()
def test_only_residual_stages_pass_input_when_the_main_path_is_zero() -> None:
    """Zeroing the first constant-width stage isolates its identity shortcut."""
    cfg = Exp8Config()
    images = torch.randn(2, 3, 32, 32)
    budgets = {}

    for arch in ("resnet18", "plain_resnet18"):
        model = profiles._build_model(cfg, arch)
        classifier_logits(model, images, cfg.num_classes)
        budgets[arch] = sum(p.numel() for p in model.parameters())

        stem, stage, *_ = model.get_segments()
        features = torch.ones_like(stem(images))
        for parameter in list(model.get_param_groups().values())[1]:
            parameter.zero_()

        expected = features if arch == "resnet18" else torch.zeros_like(features)
        torch.testing.assert_close(stage(features), expected)

    assert budgets["plain_resnet18"] < budgets["resnet18"]


def test_unsupported_block_profiles_are_rejected() -> None:
    """Reject unknown architectures and incompatible pretrained profiles."""
    with pytest.raises(ValueError):
        profiles._build_model(Exp8Config(), "vit")
    with pytest.raises(ValueError):
        profiles._build_model(Exp8Config.a2_pretrained(), "resnet18")


def test_pretrained_profile_uses_cached_features_and_new_classifier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Use the cached ImageNet trunk with a classifier for the target classes."""
    cfg = Exp8Config.a2_pretrained()
    profile = config.DIRECTION_PROFILES["resnet50-cars"]

    cache_zero_backbone(monkeypatch, tmp_path, profile)
    (arch,) = cfg.archs
    model = profiles._build_model(cfg, arch)
    assert sum(p.numel() for p in model.parameters()) == profile.parameters

    images = torch.randn(2, 3, 32, 32)
    logits = classifier_logits(model, images, cfg.num_classes)
    torch.testing.assert_close(logits[0], logits[1])


def test_width_and_depth_change_the_parameter_budget() -> None:
    """Halving widths reduces capacity; deeper stages add parameters at fixed width."""
    cfg = Exp8Config.a1_width()
    images = torch.randn(2, 3, 32, 32)
    widths, budgets = {}, {}

    for arch in ("resnet18_w0.5", "resnet18", "resnet34"):
        model = profiles._build_model(cfg, arch)
        classifier_logits(model, images, cfg.num_classes)
        widths[arch] = model.get_segments()[0](images).shape[1]
        budgets[arch] = sum(p.numel() for p in model.parameters())

    for arch in ("resnet18", "resnet34"):
        assert budgets[arch] == image_parameter_budget(arch, cfg.num_classes)
    assert 2 * widths["resnet18_w0.5"] == widths["resnet18"] == widths["resnet34"]
    assert budgets["resnet18_w0.5"] < budgets["resnet18"] < budgets["resnet34"]


def test_measure_phi_matches_partition() -> None:
    """Align each diagonal norm and unordered block pair with the model's groups."""
    torch.manual_seed(0)
    model = models.SegmentedResNet18(num_classes=10).eval()
    x, y = torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))
    report = measure_phi(model, x, y, torch.nn.CrossEntropyLoss(), n_probes=1)

    groups = model.get_param_groups()
    assert 0.0 <= report["phi"] <= 1.0
    assert list(report["diag_frob"]) == list(groups)
    assert all(math.isfinite(v) and v >= 0 for v in report["diag_frob"].values())

    sizes = [sum(p.numel() for p in ps) for ps in groups.values()]
    names = list(groups)

    assert report["group_sizes"] == sizes
    assert set(report["coupling"]) == {
        f"{v}->{w}" for i, v in enumerate(names) for w in names[i + 1 :]
    }
    assert all(isinstance(v, float) for v in report["coupling"].values())


def test_aggregate() -> None:
    """Average each block and pair separately and keep the original reports."""
    first = {"phi": 0.4, "test_acc": 0.1, "diag_frob": {"stem": 1.0, "head": 2.0}}
    second = {"phi": 0.6, "test_acc": 0.2, "diag_frob": {"stem": 3.0, "head": 4.0}}

    seeds: dict[str, Any] = {
        "a": {**first, "coupling": {"stem->head": 0.3}},
        "b": {**second, "coupling": {"stem->head": 0.5}},
    }

    agg = profiles.aggregate({"net": {"init": seeds}})["net"]["init"]
    assert agg["seeds"] == seeds and agg["n_seeds"] == len(seeds)
    for key in ("phi", "test_acc"):
        values = [r[key] for r in seeds.values()]

        assert agg[f"{key}_mean"] == pytest.approx(mean(values))
        assert agg[f"{key}_std"] == pytest.approx(pstdev(values))

    assert agg["diag_frob"]["stem"]["mean"] == pytest.approx(mean([1.0, 3.0]))
    assert agg["diag_frob"]["head"]["mean"] == pytest.approx(mean([2.0, 4.0]))
    assert agg["coupling"]["stem->head"]["mean"] == pytest.approx(mean([0.3, 0.5]))


def test_imagenet32_profile() -> None:
    """Use the same architecture comparison with the ImageNet-32 class mapping."""
    parser = argparse.ArgumentParser()
    arguments.block_profiles(parser)
    cfg = profiles.build_config(parser.parse_args(["--profile", "a1_imagenet32"]))

    assert cfg.dataset == "imagenet32"
    assert cfg.num_classes == data.DATASET_NUM_CLASSES[cfg.dataset]
    assert cfg.archs == Exp8Config.a1_from_scratch().archs


def test_saved_checkpoints_replay_without_training(
    tmp_path: Path, image_loaders: list[DataLoader]
) -> None:
    """Check relative paths, restore both states and forbid any further training.

    Training consumes random numbers, so independent Hutchinson estimates may
    differ on replay. Validation accuracy and the partition must agree exactly.
    """

    cfg = _config(epochs=2, output_dir=str(tmp_path), save_checkpoints=True)
    arch = cfg.archs[0]
    key = f"seed_{cfg.training.seeds[0]}"
    trained = profiles.Exp8Runner(cfg, _DEVICE).run()[arch]

    paths = trained["init"]["seeds"][key]["checkpoints"]
    assert set(map(int, paths)) == {0, cfg.training.epochs}
    assert trained["final"]["seeds"][key]["checkpoints"] == paths
    for path in paths.values():
        assert not Path(path).is_absolute() and (tmp_path / path).is_file()

    image_loaders.clear()
    replay = replace(cfg, save_checkpoints=False, restore_checkpoints_dir=str(tmp_path))
    with patch.object(profiles.Trainer, "train", side_effect=AssertionError):
        restored = profiles.Exp8Runner(replay, _DEVICE).run()[arch]

    assert len(image_loaders) == 1  # Only the pair supplying validation data.
    for label in cfg.checkpoint_epochs:
        measured = trained[label]["seeds"][key]
        loaded = restored[label]["seeds"][key]

        assert loaded["test_acc"] == measured["test_acc"]
        assert loaded["group_sizes"] == measured["group_sizes"]
        assert math.isfinite(loaded["phi"]) and "checkpoints" not in loaded
        for field in ("diag_frob", "coupling"):
            assert list(loaded[field]) == list(measured[field])


def test_restore_checkpoints_dir_cli_override(tmp_path: Path) -> None:
    """Selecting a restore directory leaves checkpoint saving disabled by default."""
    parser = argparse.ArgumentParser()
    arguments.block_profiles(parser)
    assert profiles.build_config(parser.parse_args([])).restore_checkpoints_dir is None

    args = parser.parse_args(["--restore-checkpoints-dir", str(tmp_path)])
    cfg = profiles.build_config(args)
    assert cfg.restore_checkpoints_dir == str(tmp_path) and not cfg.save_checkpoints


def test_train_streams_are_independent(image_loaders: list[DataLoader]) -> None:
    """Use a fresh training loader for each seed so that worker state stays seed-specific."""
    base = _config()
    cfg = replace(base, training=replace(base.training, seeds=[7, 8]))
    profiles.Exp8Runner(cfg, _DEVICE).run()

    streams = image_loaders[1:]
    assert len({id(loader) for loader in streams}) == len(cfg.training.seeds)


@pytest.mark.usefixtures("image_loaders")
def test_default_measurement_omits_optional_estimates() -> None:
    """Include checkpoint references and extra estimates only when requested."""
    report = _measure()

    assert "checkpoints" not in report and "phi_by_probes" not in report
    assert "phi_rank1" not in report and "lambda_max" not in report
    assert (
        "phi_by_granularity" not in report and "diag_frob_by_granularity" not in report
    )


@pytest.mark.usefixtures("image_loaders")
def test_probe_sweep_is_independent_of_primary_measurement() -> None:
    """Keep the sweep results identical when the primary probe count changes."""
    counts = [2, 5]
    sweep = _measure(probe_sweep=counts)["phi_by_probes"]
    assert set(map(int, sweep)) == set(counts)

    assert all(math.isfinite(v) for v in sweep.values())
    assert _measure(probe_sweep=counts, n_probes=7)["phi_by_probes"] == sweep


@pytest.mark.usefixtures("image_loaders")
def test_rank_one_reference() -> None:
    """A normalised eigenvector gives a finite rank-one fraction."""
    report = _measure(with_rank1=True)
    assert 0 <= report["phi_rank1"] <= 1
    assert math.isfinite(report["lambda_max"])


@pytest.mark.usefixtures("image_loaders")
def test_granularity_measures_only_new_partitions() -> None:
    """Skip the stage partition and preserve the finer block order."""
    report = _measure(granularity=["stage", "block"])
    values = report["phi_by_granularity"]
    diagonals = report["diag_frob_by_granularity"]

    assert list(values) == list(diagonals) == ["block"]

    model = models.SegmentedResNet18(num_classes=10)
    groups = Regrouped(model, "block").get_param_groups()
    assert list(diagonals["block"]) == list(groups)
    assert math.isfinite(values["block"])
    assert all(math.isfinite(v) and v >= 0 for v in diagonals["block"].values())


def test_hf_image_classification_wrapper() -> None:
    """Validation preprocessing preserves RGB layout, resolution and class labels."""
    split = [{"image": Image.new("RGB", (32, 32)), "label": 7} for _ in range(3)]
    ds = data._HFImageClassification(split, data._imagenet32_transforms(train=False))
    assert len(ds) == len(split)

    image, label = ds[0]
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32 and label == split[0]["label"]
