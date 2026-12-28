"""Compare block-wise spectral measurements with small dense Hessians."""

import argparse
import json
import math
from dataclasses import replace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from off_block_hessian.experiments import arguments

# isort: split

from off_block_hessian.experiments import conditioning as study
from off_block_hessian.experiments import models
from off_block_hessian.experiments.config import Exp10Config
from off_block_hessian.hessian import ExactBlockHessian, ParamBlockEstimator
from off_block_hessian.hessian.spectrum import conditioning_from_spectrum

_DEVICE = torch.device("cpu")
_LAMBDAS = [1e-2, 1e-1]


def _tiny_cifar_loaders(part: str) -> tuple[DataLoader, DataLoader]:
    """Use in-memory RGB images for both architecture families."""
    gen = torch.Generator().manual_seed(0 if part == "mlp" else 1)
    x = torch.randn(64, 3, 32, 32, generator=gen)
    y = torch.randint(0, 10, (64,), generator=gen)

    train = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    val = DataLoader(TensorDataset(x[:32], y[:32]), batch_size=16)
    return train, val


def _tiny_cfg() -> Exp10Config:
    """Limit each architecture to one short trajectory with two checkpoints."""
    cfg = Exp10Config(
        depth=3, width=8, n_lanczos_iter=2, n_probes=2, hessian_batch_size=8
    )

    settings: dict[str, Any] = {"epochs": 2, "seeds": [42], "deterministic": False}
    mlp = replace(cfg.mlp_training, max_steps=3, **settings)
    resnet = replace(cfg.resnet_training, max_steps=2, **settings)

    return replace(cfg, mlp_training=mlp, resnet_training=resnet)


def _check_kappa_rule(record: dict[str, Any]) -> None:
    """The condition number is infinite for a non-positive shifted minimum."""
    assert set(map(float, record["kappa"])) == set(_LAMBDAS)
    for key, kappa in record["kappa"].items():
        lam = float(key)
        denom = record["lambda_min"] + lam

        if denom <= 0:
            assert math.isinf(kappa)
        else:
            expected = (record["lambda_max"] + lam) / denom
            assert math.isclose(kappa, expected, rel_tol=1e-9)


def _check_spectrum(record: dict[str, Any], dim: int, tol: float) -> None:
    """Recover the norm, stable rank and negative fraction from all eigenvalues."""
    eig = torch.tensor(record["eigenvalues"], dtype=torch.float64)
    assert eig.numel() == dim and torch.all(eig[1:] >= eig[:-1])
    assert record["lambda_max"] == eig.max().item()
    assert record["lambda_min"] == eig.min().item()

    sigma = eig.abs().max().item()
    assert record["sigma"] == sigma
    assert math.isclose(record["frob_sq"], eig.square().sum().item())
    assert math.isclose(record["stable_rank"], record["frob_sq"] / sigma**2)
    assert record["neg_frac"] == (eig < -tol * sigma).sum().item() / dim


def _check_lanczos(record: dict[str, Any], budget: int) -> None:
    """Report a non-negative residual at each end and honour the iteration budget."""
    assert record["sigma"] >= 0 and record["frob_sq"] >= 0
    assert record["residual_min"] >= 0 and record["residual_max"] >= 0
    assert 0 < record["n_iter_used"] <= budget
    assert isinstance(record["converged"], bool) and "neg_frac" not in record


def test_assemble_activation_hessian_matches_blocks() -> None:
    """Compare upper, lower and diagonal entries with separate block derivatives."""
    torch.manual_seed(0)
    width, depth = 8, 3
    model = models.PlainMLP(input_dim=48, width=width, depth=depth).eval()
    x, y = torch.randn(4, 48), torch.randint(0, 10, (4,))

    loss_fn = nn.CrossEntropyLoss()
    matrix, ranges = study.assemble_activation_hessian(model, x, y, loss_fn)
    assert matrix.dtype == torch.float64 and matrix.shape == (width * depth,) * 2
    assert torch.equal(matrix, matrix.T)
    assert list(ranges) == model.get_layer_names()

    exact = ExactBlockHessian(model, loss_fn)
    for v, sv in ranges.items():
        assert sv.stop - sv.start == width
        for w, sw in ranges.items():
            block = exact.compute_block(x, y, v, w).matrix.double()

            assert torch.allclose(matrix[sv, sw], block, atol=1e-5 if v == w else 1e-4)


def test_exact_conditioning_record() -> None:
    """Full and diagonal spectra obey the same shifted condition-number rule."""
    torch.manual_seed(1)
    width, depth = 8, 3
    model = models.PlainMLP(input_dim=48, width=width, depth=depth).eval()
    x, y = torch.randn(4, 48), torch.randint(0, 10, (4,))

    loss = nn.CrossEntropyLoss()
    rec = study.exact_conditioning(model, x, y, loss, _LAMBDAS, neg_tol=1e-8)
    assert list(rec["blocks"]) == model.get_layer_names()
    _check_spectrum(rec["full"], width * depth, 1e-8)

    _check_kappa_rule(rec["full"])
    for block in rec["blocks"].values():
        _check_kappa_rule(block)
        assert 0.0 <= block["neg_frac"] <= 1.0


def _dense_param_hessian(model: models.SegmentedMLP, x: Tensor, y: Tensor) -> Tensor:
    """Differentiate the flat parameter loss directly, independently of the HVP."""
    by_id = {id(p): name for name, p in model.named_parameters()}
    params = [p for group in model.get_param_groups().values() for p in group]
    sizes = [p.numel() for p in params]
    flat = torch.cat([p.detach().flatten() for p in params])

    def loss(vector: Tensor) -> Tensor:
        """Reshape the flat coordinates into temporary weights for a functional forward pass."""
        chunks = zip(params, vector.split(sizes), strict=True)
        weights = {by_id[id(p)]: part.view_as(p) for p, part in chunks}
        logits = torch.func.functional_call(model, weights, (x,))
        return nn.functional.cross_entropy(logits, y)

    return torch.autograd.functional.hessian(loss, flat)


def test_block_hvp_and_matrix_free_summaries_match_dense() -> None:
    """Check every diagonal action and its Lanczos and Hutchinson estimates."""
    torch.manual_seed(2)
    model = models.SegmentedMLP(in_dim=4, hidden=4, depth=2, num_classes=3).eval()
    x, y = torch.randn(6, 4), torch.randint(0, 3, (6,))
    h = _dense_param_hessian(model, x, y)

    n = h.shape[0]
    assert torch.allclose(h, h.T, atol=1e-5)
    ranges = study._block_ranges(model.get_param_groups())
    assert list(ranges) == list(model.get_param_groups())
    assert max(span.stop for span in ranges.values()) == n

    loss = nn.CrossEntropyLoss()
    curvature = ParamBlockEstimator(model, loss).curvature(x, y)
    gen = torch.Generator().manual_seed(0)
    for sv in ranges.values():
        z = torch.randn(sv.stop - sv.start, generator=gen)

        action = study._block_hvp(curvature.hvp, sv, n)
        assert torch.allclose(action(z), h[sv, sv] @ z, atol=1e-5)

    budgets = {"n_lanczos_iter": 400, "n_probes": 2000, "seed": 0}
    rec = study.matrix_free_block_conditioning(model, x, y, loss, _LAMBDAS, **budgets)
    assert list(rec["blocks"]) == list(ranges)
    operators = {"full": h, **{v: h[sv, sv] for v, sv in ranges.items()}}

    for name, a in operators.items():
        est = rec["full"] if name == "full" else rec["blocks"][name]
        exact = conditioning_from_spectrum(torch.linalg.eigvalsh(a.double()), _LAMBDAS)
        tol = 2e-2 * exact["sigma"]

        for key in ("lambda_max", "lambda_min", "sigma"):
            assert abs(est[key] - exact[key]) <= tol, (name, key)

        assert abs(est["stable_rank"] - exact["stable_rank"]) <= 0.15 * max(
            exact["stable_rank"], 1.0
        )
        _check_kappa_rule(est)
        _check_lanczos(est, budgets["n_lanczos_iter"])


def test_aggregate_keeps_seeds_and_propagates_inf() -> None:
    """Retain an infinite mean at the affected damping and a finite mean at another."""

    def sample(low: float, high: float, accuracy: float) -> dict[str, Any]:
        """Use a two-dimensional spectrum with a positive diagonal block."""
        eig = torch.tensor([low, high], dtype=torch.float64)
        full = conditioning_from_spectrum(eig, _LAMBDAS)
        full["eigenvalues"] = eig.tolist()
        block = conditioning_from_spectrum(eig[1:], _LAMBDAS)

        return {"full": full, "blocks": {"block": block}, "test_acc": accuracy}

    seeds = {"a": sample(-0.05, 2.0, 0.1), "b": sample(0.5, 4.0, 0.3)}
    agg = study._aggregate({"plain": {"init": seeds}})["plain"]["init"]
    assert agg["seeds"] == seeds and agg["n_seeds"] == len(seeds)
    assert math.isclose(agg["test_acc_mean"], 0.2)
    assert math.isclose(agg["test_acc_std"], 0.1)

    full = agg["full"]
    assert full["lambda_max"] == {"mean": 3.0, "std": 1.0}
    assert math.isinf(full["kappa"]["0.01"]["mean"])
    assert math.isnan(full["kappa"]["0.01"]["std"])
    assert math.isfinite(full["kappa"]["0.1"]["mean"])

    assert agg["blocks"]["block"]["kappa"]["0.01"]["mean"] == 1
    assert full["neg_frac"]["mean"] == 0.25
    assert "eigenvalues" not in full


def test_conditioning_on_synthetic_images() -> None:
    """Check spectra and seed summaries before and after each short training run."""
    cfg = _tiny_cfg()
    results = study.Exp10Runner(cfg, _DEVICE, loaders=_tiny_cifar_loaders).run()
    json.dumps(results)

    assert results["meta"]["lambdas"] == cfg.lambdas
    assert results["meta"]["depth"] == cfg.depth

    mlp = models.PlainMLP(width=cfg.width, depth=cfg.depth)
    resnet = models.SegmentedResNet18(num_classes=10)
    assert set(results["mlp"]) == {"plain", "residual"}
    assert set(results["resnet18"]) == {"resnet18"}

    for part in cfg.parts:
        for checkpoints in results[part].values():
            assert list(checkpoints) == cfg.checkpoint_epochs
            for entry in checkpoints.values():
                (seed,) = entry["seeds"].values()

                assert entry["n_seeds"] == 1 and 0 <= seed["test_acc"] <= 1
                assert entry["full"]["lambda_max"]["mean"] == seed["full"]["lambda_max"]
                assert entry["full"]["lambda_max"]["std"] == 0
                assert "eigenvalues" not in entry["full"]

                if part == "mlp":
                    assert list(seed["blocks"]) == mlp.get_layer_names()
                    _check_spectrum(seed["full"], cfg.depth * cfg.width, cfg.neg_tol)
                else:
                    assert list(seed["blocks"]) == list(resnet.get_param_groups())

                for record in [seed["full"], *seed["blocks"].values()]:
                    _check_kappa_rule(record)
                    if part == "resnet18":
                        _check_lanczos(record, cfg.n_lanczos_iter)


def test_run_rejects_unknown_part() -> None:
    """Raise ValueError when the requested architecture is unsupported."""
    cfg = replace(_tiny_cfg(), parts=["vit"])
    with pytest.raises(ValueError):
        study.Exp10Runner(cfg, _DEVICE, loaders=_tiny_cifar_loaders).run()


def test_conditioning_cli_overrides() -> None:
    """Explicit settings apply to both schedules; other defaults remain distinct."""
    parser = argparse.ArgumentParser()
    arguments.conditioning(parser)
    defaults = Exp10Config()
    assert study.build_config(parser.parse_args([])) == defaults

    cmd = "--part mlp --seeds 1 2 --epochs 3 --max-steps 5 --depth 4 --n-probes 7"
    cfg = study.build_config(parser.parse_args(cmd.split()))
    assert cfg.parts == ["mlp"] and cfg.depth == 4 and cfg.n_probes == 7
    assert cfg.width == defaults.width
    assert cfg.n_lanczos_iter == defaults.n_lanczos_iter

    for key in ("mlp_training", "resnet_training"):
        source = getattr(defaults, key)
        assert getattr(cfg, key) == replace(source, seeds=[1, 2], epochs=3, max_steps=5)
