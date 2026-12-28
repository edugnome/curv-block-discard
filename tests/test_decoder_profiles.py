"""Frozen-decoder measurements on synthetic token batches."""

import argparse
from dataclasses import replace
from itertools import combinations
from statistics import mean, pstdev
from types import SimpleNamespace

import pytest
import torch

from off_block_hessian.experiments import arguments

# isort: split

from off_block_hessian.experiments import decoder_profiles as profiles
from off_block_hessian.experiments.config import Exp9Config
from off_block_hessian.experiments.llm import CausalLMCrossEntropy, SegmentedTransformer
from off_block_hessian.experiments.merge_results import merge_exp9
from off_block_hessian.experiments.phi import group_sizes_of, measure_phi

_DEVICE = torch.device("cpu")
_CFG = replace(Exp9Config(), hessian_batch_size=2, seq_len=8, n_probes=2)


def test_toy_model_and_tokens() -> None:
    """Generate reproducible token IDs directly from the local decoder vocabulary."""
    model, tokenizer = profiles._build_model(_CFG, "tiny", _DEVICE, torch.float32)
    assert isinstance(model, SegmentedTransformer) and not model.training
    assert tokenizer is None
    assert profiles._count_params(model) == sum(p.numel() for p in model.parameters())

    ids = profiles._make_token_batch(_CFG, model, tokenizer, _DEVICE)
    assert ids.shape == (_CFG.hessian_batch_size, _CFG.seq_len)
    assert ids.dtype == torch.long
    assert 0 <= int(ids.min()) and int(ids.max()) < model.vocab_size

    torch.manual_seed(42)
    replay = profiles._make_token_batch(_CFG, model, tokenizer, _DEVICE)
    assert torch.equal(ids, replay)


def _pretrained_config(*options: str) -> Exp9Config:
    """Use small probe and sequence budgets with the pretrained decoder parser."""
    parser = argparse.ArgumentParser()
    arguments.decoder_profiles(parser)
    args = ["--profile", "a3_llm", "--n-probes", "1", "--seq-len", "7", "--seeds", "3", "5"]
    return profiles.build_config(parser.parse_args([*args, *options]))


@pytest.fixture
def decoder_inputs(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[torch.Size]]:
    """Trace the actual Hessian inputs using a small decoder and a fixed token stream."""
    shapes: dict[str, list[torch.Size]] = {}
    spec = profiles.llm.TransformerSpec(4, 0, 1, 6, vocab_size=7)

    def tokenise(*args: object, **kwargs: object) -> SimpleNamespace:
        """Return a short token stream for the sampler to fill the batch by repetition alone."""
        return SimpleNamespace(input_ids=torch.arange(spec.vocab_size)[None, :])

    def load(name: str, **kwargs: object) -> tuple[SegmentedTransformer, object]:
        """Record the shape of every forward pass on this checkpoint."""
        model = SegmentedTransformer(spec)
        seen = shapes.setdefault(name, [])
        model.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
        return model, tokenise

    monkeypatch.setattr(profiles.llm, "load_hf_segmented", load)
    return shapes


def test_decoder_budgets_survive_model_shards(decoder_inputs: dict[str, list[torch.Size]]) -> None:
    """Preserve checkpoint token budgets and shared settings across model shards."""
    cfg = _pretrained_config()
    whole = profiles.Exp9Runner(cfg, _DEVICE).run()
    sizes = {name: decoder_inputs[name][0][0] for name in cfg.models}
    assert len(set(sizes.values())) > 1

    shards = []
    for name in reversed(cfg.models):
        single = _pretrained_config("--models", name)
        shards.append(profiles.Exp9Runner(single, _DEVICE).run())

        assert set(decoder_inputs[name]) == {(sizes[name], cfg.seq_len)}
        assert whole[name]["hessian_batch_size"] == sizes[name]
        assert whole[name]["seq_len"] == cfg.seq_len

    assert merge_exp9(shards) == whole


def test_uniform_decoder_override_is_a_new_protocol(decoder_inputs: dict[str, list[torch.Size]]) -> None:
    """An explicit size, even one used by a default checkpoint, applies to all models."""
    cfg = _pretrained_config()
    original = profiles.Exp9Runner(cfg, _DEVICE).run()
    size = max(shapes[0][0] for shapes in decoder_inputs.values())
    decoder_inputs.clear()

    uniform = _pretrained_config("--hessian-batch-size", str(size), "--seeds", "17")
    changed = profiles.Exp9Runner(uniform, _DEVICE).run()
    for name in cfg.models:
        assert set(decoder_inputs[name]) == {(size, cfg.seq_len)}
        assert changed[name]["hessian_batch_size"] == size

    with pytest.raises(ValueError):
        merge_exp9([original, changed])


def test_build_model_unknown_backend_raises() -> None:
    """Reject an unknown backend before attempting model retrieval."""
    bad = replace(_CFG, backend="unknown")
    with pytest.raises(ValueError):
        profiles._build_model(bad, "tiny", _DEVICE, torch.float32)


def test_decoder_phi_uses_next_token_loss() -> None:
    """Reusing a probe seed on unshifted inputs must reproduce the decoder report."""
    model, tokenizer = profiles._build_model(_CFG, "tiny", _DEVICE, torch.float32)
    ids = profiles._make_token_batch(_CFG, model, tokenizer, _DEVICE)
    loss_fn = CausalLMCrossEntropy()

    torch.manual_seed(42)
    report = profiles._measure_phi(model, ids, loss_fn, _CFG.n_probes, None)
    names = list(model.get_param_groups())
    assert list(report["diag_frob"]) == names
    assert report["group_sizes"] == group_sizes_of(model)

    assert 0 <= report["phi"] <= 1
    assert set(report["coupling"]) == {f"{v}->{w}" for v, w in combinations(names, 2)}
    torch.manual_seed(42)
    assert report == measure_phi(model, ids, ids, loss_fn, _CFG.n_probes)


def test_layer_key() -> None:
    """Only numbered decoder layers have a layer key."""
    for layer in (0, 12):
        assert profiles._layer_key(f"L{layer}.attn_q") == f"L{layer}"
    assert profiles._layer_key("embed") is None
    assert profiles._layer_key("head") is None


@pytest.mark.parametrize("band", [0, 1, 3])
def test_coupling_band_preserves_intra_layer_pairs(band: int) -> None:
    """Combine the distance band with all pairs in each decoder layer."""
    blocks = ["attn_q", "attn_k", "attn_v", "attn_o", "mlp"]
    layers = [[f"L{i}.{b}" for b in blocks] for i in range(2)]

    names = ["embed", *layers[0], *layers[1], "head"]
    expected = {p for layer in layers for p in combinations(layer, 2)}
    for i, name in enumerate(names):
        expected.update((name, other) for other in names[i + 1 : i + 1 + band])

    pairs = profiles._coupling_pairs(names, band)
    assert pairs == [p for p in combinations(names, 2) if p in expected]
    assert profiles._coupling_pairs(names, None) is None


def test_aggregate() -> None:
    """Average scalar estimates across seeds and keep statistics indexed by model and group."""
    first = {"phi": 0.4, "diag_frob": {"embed": 1.0}, "coupling": {"embed->head": 0.2}}
    second = {"phi": 0.6, "diag_frob": {"embed": 3.0}, "coupling": {"embed->head": 0.4}}
    reports = {"a": first, "b": second}
    sizes = {"tiny": 1234}

    agg = profiles.aggregate({"tiny": reports}, sizes)["tiny"]
    assert agg["seeds"] == reports
    assert agg["n_seeds"] == len(reports) and agg["n_params"] == sizes["tiny"]
    assert agg["phi"]["mean"] == pytest.approx(mean([0.4, 0.6]))
    assert agg["phi"]["std"] == pytest.approx(pstdev([0.4, 0.6]))

    assert agg["diag_frob"]["embed"]["mean"] == pytest.approx(mean([1.0, 3.0]))
    assert agg["coupling"]["embed->head"]["mean"] == pytest.approx(mean([0.2, 0.4]))
    assert "hessian_batch_size" not in agg and "seq_len" not in agg


@pytest.mark.parametrize("other_shape", [[3, 5], [2, 6], None])
def test_decoder_rejects_mixed_batches(other_shape: list[int] | None) -> None:
    """Reject mixed batch sizes, sequence lengths or missing shapes before averaging across seeds."""
    first = {"phi": 0.6, "diag_frob": {}, "coupling": {}}
    second = first.copy()

    if other_shape is not None:
        second["input_shape"] = other_shape
    reports = {"a": dict(first, input_shape=[2, 5]), "b": second}
    with pytest.raises(ValueError):
        profiles.aggregate({"model": reports}, {"model": 100})
