"""Offline contracts for the three prospective configuration replications."""

from math import ceil
from pathlib import Path

import pytest
import torch

from off_block_hessian.experiments.config import DIRECTION_PROFILES
from off_block_hessian.experiments.direction import capture, measure
from off_block_hessian.experiments.training_comparison import build_model
from tests.test_block_profiles import cache_zero_backbone, classifier_logits


@pytest.mark.parametrize("name", DIRECTION_PROFILES)
def test_capture_profile_matches_split_classifier_and_budget(name):
    """Check that the model and training budget agree with the selected local dataset."""

    profile = DIRECTION_PROFILES[name]
    cfg = capture.capture_config(101, profile)
    assert cfg.model == profile.model and cfg.num_classes == profile.num_classes
    assert cfg.dataset == profile.dataset and cfg.pretrained

    batch_size = cfg.training.batch_size
    budget = measure.roster(101)[-1] + 1
    assert cfg.training.max_steps == budget
    assert profile.steps_per_epoch == profile.train_size // batch_size
    assert cfg.training.epochs == ceil(budget / profile.steps_per_epoch)

    cfg.pretrained = False
    model = build_model(cfg)
    classifier_logits(model, torch.randn(2, 3, 32, 32), profile.num_classes)
    assert sum(p.numel() for p in model.parameters()) == profile.parameters


def test_only_explicit_compatible_weights_use_the_cached_backbone(monkeypatch, tmp_path):
    """Only a compatible opt-in may replace random features with cached ones."""
    profile = DIRECTION_PROFILES["resnet18-cub"]
    cfg = capture.capture_config(101, profile)
    torch.manual_seed(101)

    with pytest.raises(FileNotFoundError):
        build_model(cfg, imagenet_weights=profile.weights)
    with pytest.raises(ValueError):
        build_model(cfg, imagenet_weights="IMAGENET1K_V2")

    cache_zero_backbone(monkeypatch, tmp_path, profile)
    images = torch.randn(2, 3, 32, 32)
    cached = build_model(cfg, imagenet_weights=profile.weights)
    logits = classifier_logits(cached, images, profile.num_classes)
    torch.testing.assert_close(logits[0], logits[1])

    fresh = build_model(cfg)
    predictions = classifier_logits(fresh, images, profile.num_classes)
    assert not torch.allclose(predictions[0], predictions[1])


def write_meta(root: Path):
    """Write a small CUB training split with shuffled annotation rows."""
    (root / "images.txt").write_text("2 002.b/y.jpg\n1 001.a/x.jpg\n3 001.a/z.jpg\n")
    (root / "image_class_labels.txt").write_text("1 1\n3 1\n2 2\n")
    (root / "train_test_split.txt").write_text("3 1\n2 1\n1 0\n")

    for key in ("002.b/y.jpg", "001.a/z.jpg"):
        f = root / "images" / key
        f.parent.mkdir(parents=True)
        f.touch()


def test_cub_annotation_ids_not_positions_and_no_test_images(tmp_path):
    """Read stable annotation IDs while leaving test images unopened."""

    from off_block_hessian.experiments.data import load_cub_train_samples

    write_meta(tmp_path)
    samples = load_cub_train_samples(tmp_path)
    assert list(samples) == [2, 3]
    assert samples[2] == (str(tmp_path / "images/002.b/y.jpg"), 1)
    assert samples[3][1] == 0


_BAD_IMAGES = (
    ("images.txt", "2 002.b/y.jpg\n1 001.a/x.jpg\n3 ../../z.jpg"),
    ("images.txt", "2 002.b/y.jpg\n1 001.a/x.jpg\n3 002.b/y.jpg"),
)

_BAD_CLASSES = (
    ("image_class_labels.txt", "1 1\n2 2\n3 2"),
    ("image_class_labels.txt", "1 1\n2 2\n3 201"),
)

_BAD_SPLITS = (
    ("train_test_split.txt", "1 0\n2 1"),
    ("train_test_split.txt", "1 0\n2 1\n2 1\n3 1"),
    ("train_test_split.txt", "1 0\n2 1\n3 2"),
)


@pytest.mark.parametrize("name,content", _BAD_IMAGES + _BAD_CLASSES + _BAD_SPLITS)
def test_corrupt_manifest_is_not_a_different_split(tmp_path, name, content):
    """Reject ambiguous paths, IDs and labels in the recorded training split."""

    from off_block_hessian.experiments.data import load_cub_train_samples

    write_meta(tmp_path)
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError):
        load_cub_train_samples(tmp_path)


def test_cell_id_and_data_rng(tmp_path):
    """Isolate dataset-specific random draws and reject a mismatched run profile."""
    from off_block_hessian.experiments.direction import batches, cli, records

    ids = list(range(11, 1101, 2))
    hashes = {i: str(i) for i in ids}

    a = ids[:64]
    b = batches.choose(101, 20, ids, a, hashes, dataset="cub")
    assert b == batches.choose(101, 20, ids[::-1], a, hashes, dataset="cub")
    assert set(b) <= set(ids) - set(a) and len(set(b)) == 256
    assert b != batches.choose(101, 20, ids, a, hashes)

    profile = DIRECTION_PROFILES["resnet50-cub"]
    options = ["--profile", profile.name, "--device", "cuda:0", "--run", "run"]
    inputs = ["--data-root", str(tmp_path), "--torch-home", str(tmp_path)]
    args = cli.parse([*options, "inventory", *inputs])
    assert args.profile == profile.name and args.data_root == tmp_path

    root = tmp_path / "run"
    root.mkdir()
    (root / "inventory.json").write_text('{"profile":"resnet18-cub"}')
    job = records.Run(None, root, torch.device("cpu"), profile)

    with pytest.raises(ValueError):
        job.check_identity()


def test_cub_not_accepted_under_historical_profile():
    """Reject a CUB capture when restoring the original Cars profile."""
    from off_block_hessian.experiments import causal_diagnostics as cd
    from off_block_hessian.experiments.provenance import config_to_dict

    profile = DIRECTION_PROFILES["resnet18-cub"]

    p = dict(phase=cd.PHASE, seed=101, step=20, trajectory="new_plain_kfac_d0_only")
    p["config"] = config_to_dict(capture.capture_config(101, profile))

    with pytest.raises(ValueError):
        measure.check_payload(p, 101, 20)


def test_undamped_native_values_use_the_whole_displacement_and_no_extra_hvp():
    """Check the full displacement against the dense quadratic, with one HVP per proposal."""
    from off_block_hessian.hessian.param_space import ParamCurvature

    torch.manual_seed(101)
    grad, d, f, b = torch.randn(4, 8, dtype=torch.float64)
    h = torch.randn(8, 8, dtype=torch.float64)
    h = (h + h.T) / 2
    calls = []

    def hvp(x):
        """Return the dense Hessian action and record that it was requested."""
        calls.append(x)
        return h @ x

    cur = ParamCurvature(0.0, grad, hvp, lambda: {})
    ds = {"full": f, "rest": b}
    result = measure.models(cur, h @ d, d, ds)
    assert len(calls) == len(measure.GATED)

    for key, w in measure.rays(d, ds, ("base", *measure.GATED)):
        q = float(grad @ w + 0.5 * w @ (h @ w))
        assert result[key]["undamped"] == pytest.approx(q)
        assert result[key]["model"] == pytest.approx(q + 0.5 * float(w @ w))


def test_cub_source_association_after_shuffle(tmp_path):
    """Check that shuffled augmented images still carry the corresponding IDs."""
    from PIL import Image

    from off_block_hessian.experiments.data import (
        image_train_loader,
        load_cub_train_samples,
    )

    write_meta(tmp_path)
    d = load_cub_train_samples(tmp_path)
    for idx, (filename, _) in d.items():
        Image.new("RGB", (16, 16), color=(idx * 60, 0, 0)).save(filename)

    settings = dict(batch_size=2, image_size=8, num_workers=0)
    loader = image_train_loader(
        list(d.values()), list(d), **settings, augment=True, with_train_ids=True
    )

    x, y, ids = next(iter(loader))
    assert sorted(ids.tolist()) == [2, 3]

    for im, lab, i in zip(x, y, ids.tolist(), strict=True):
        assert lab.item() == d[i][1]
        assert (float(im[0].mean()) * 0.229 + 0.485) * 255 == pytest.approx(
            i * 60, abs=2
        )
