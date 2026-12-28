"""Decoder parameter partitions, token sampling and next-token curvature."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from off_block_hessian.experiments import llm
from off_block_hessian.experiments.config import Exp9Config
from off_block_hessian.experiments.decoder_profiles import _build_model
from off_block_hessian.hessian.param_space import ParamBlockEstimator
from tests.test_group_sizes import _fake_model


def _assert_partition(model: llm.SegmentedTransformer) -> None:
    """Every decoder parameter belongs to exactly one group."""
    groups = model.get_param_groups()
    grouped = [p for ps in groups.values() for p in ps]
    grouped_ids = {id(p) for p in grouped}
    all_ids = {id(p) for p in model.parameters()}

    assert len(grouped_ids) == len(grouped), "a parameter appears in two groups"
    assert grouped_ids == all_ids, "groups must partition the model parameters exactly"


def _parameter_ids(*modules: torch.nn.Module) -> set[int]:
    """Collect parameter identities across adjacent decoder operations."""
    return {id(p) for module in modules for p in module.parameters()}


def test_param_groups_visible_attention() -> None:
    """Separate projections have disjoint blocks in layer order."""
    model = llm.SegmentedTransformer.from_preset("tiny")
    _assert_partition(model)
    groups = iter(model.get_param_groups().values())
    next(groups)  # The embedding group precedes the attention blocks.

    for layer in model.blocks:
        block = cast(llm._DecoderBlock, layer)
        qkv = [block.q_proj, block.k_proj, block.v_proj, block.o_proj]
        expected = [_parameter_ids(qkv[0], block.ln1)]
        expected.extend(_parameter_ids(proj) for proj in qkv[1:])

        expected.append(_parameter_ids(block.fc1, block.fc2, block.ln2))

        for block_ids in expected:
            assert {id(p) for p in next(groups)} == block_ids


def test_toy_decoder_partition_composition() -> None:
    """The first and last groups combine the embedding and prediction modules."""
    model = llm.SegmentedTransformer.from_preset("tiny")
    groups = list(model.get_param_groups().values())

    assert {id(p) for p in groups[0]} == _parameter_ids(model.tok_emb, model.pos_emb)
    assert {id(p) for p in groups[-1]} == _parameter_ids(model.ln_f, model.lm_head)


def test_pretrained_partition_composition_tied_embeddings() -> None:
    """Assign tied output weights once, to the embedding group."""
    model = _fake_model()
    model.lm_head.weight = model.model.embed_tokens.weight

    groups = list(llm.HFSegmentedCausalLM(model).get_param_groups().values())

    norm_ids = {id(p) for p in model.model.norm.parameters()}
    lm_head_ids = {id(p) for p in model.lm_head.parameters()}
    embed_ids = {id(p) for p in groups[0]}
    head_ids = {id(p) for p in groups[-1]}

    assert lm_head_ids <= embed_ids
    assert head_ids == norm_ids

    grouped = [p for ps in groups for p in ps]
    grouped_ids = {id(p) for p in grouped}
    all_ids = {id(p) for p in model.parameters()}
    assert len(grouped_ids) == len(grouped), "a parameter appears in two groups"
    assert grouped_ids == all_ids, "groups must partition the model parameters exactly"


def test_pretrained_partition_composition_untied_embeddings() -> None:
    """Keep an independent output projection with the final normalisation."""
    model = _fake_model()

    groups = list(llm.HFSegmentedCausalLM(model).get_param_groups().values())

    norm_ids = {id(p) for p in model.model.norm.parameters()}
    lm_head_ids = {id(p) for p in model.lm_head.parameters()}
    head_ids = {id(p) for p in groups[-1]}

    assert norm_ids and lm_head_ids and norm_ids.isdisjoint(lm_head_ids)
    assert head_ids == norm_ids | lm_head_ids, (
        "without tying, head must fuse the final norm with the output projection"
    )


def test_param_groups_block_granularity() -> None:
    """Coarse partitioning groups the attention projections together and keeps the MLP separate."""
    model = llm.SegmentedTransformer.from_preset("tiny", attn_granularity="block")
    _assert_partition(model)
    groups = iter(model.get_param_groups().values())
    next(groups)

    for layer in model.blocks:
        block = cast(llm._DecoderBlock, layer)
        projections = (block.q_proj, block.k_proj, block.v_proj, block.o_proj)
        assert {id(p) for p in next(groups)} == _parameter_ids(*projections, block.ln1)

        assert {id(p) for p in next(groups)} == _parameter_ids(
            block.fc1, block.fc2, block.ln2
        )


def test_forward_shape() -> None:
    """Return a vocabulary score for each example and token position."""
    model = llm.SegmentedTransformer.from_preset("tiny")
    ids = torch.randint(0, model.vocab_size, (2, 8))
    out = model(ids)
    assert out.shape == (2, 8, model.vocab_size), "logits shape (B, S, V)"


def test_from_preset_unknown_raises() -> None:
    """Reject an unknown decoder preset."""
    with pytest.raises(ValueError):
        llm.SegmentedTransformer.from_preset("missing")


def test_invalid_granularity_raises() -> None:
    """Reject an unsupported attention partition."""
    with pytest.raises(ValueError):
        llm.SegmentedTransformer.from_preset("tiny", attn_granularity="heads")


def test_causal_lm_cross_entropy_shift() -> None:
    """Compare the loss with an explicit next-token shift."""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    targets = torch.randint(0, 7, (2, 5))
    loss = llm.CausalLMCrossEntropy()(logits, targets)

    manual = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 7), targets[:, 1:].reshape(-1)
    )
    assert torch.allclose(loss, manual), "loss must score logits_t against token_{t+1}"


def test_random_token_batch_deterministic() -> None:
    """Equal seeds draw equal batches with IDs within the vocabulary."""
    a = llm.random_token_batch(50, 4, 6, generator=torch.Generator().manual_seed(3))
    b = llm.random_token_batch(50, 4, 6, generator=torch.Generator().manual_seed(3))
    assert a.shape == (4, 6) and a.dtype == torch.long, "shape / dtype"
    assert torch.equal(a, b), "same seed must give the same batch"

    assert int(a.min()) >= 0 and int(a.max()) < 50, "ids must lie in the vocabulary"


def test_sample_token_batch_is_padding_free() -> None:
    """Fill each sequence by cycling through the same token stream across sequence boundaries."""
    stream = torch.tensor([3, 11, 7, 5, 2])

    class _FakeTok:
        """Supply a short token stream independently of the measurement text."""

        def __call__(self, _text: str, *, return_tensors: str) -> SimpleNamespace:
            """Return the supplied stream as a single token row."""
            return SimpleNamespace(input_ids=stream.unsqueeze(0))

    size, length = 3, 4
    batch = llm.sample_token_batch(_FakeTok(), batch_size=size, seq_len=length)
    indices = torch.arange(size * length).remainder(stream.numel())
    assert batch.shape == (size, length)
    torch.testing.assert_close(batch.flatten(), stream[indices])


def test_estimate_phi_report_respects_coupling_pairs() -> None:
    """Only requested pairs appear in coupling while diagonals cover all groups."""
    torch.manual_seed(0)
    model = llm.SegmentedTransformer.from_preset("tiny")
    model.eval()

    ids = llm.random_token_batch(
        model.vocab_size, 2, 8, generator=torch.Generator().manual_seed(0)
    )
    est = ParamBlockEstimator(model, llm.CausalLMCrossEntropy(), n_probes=2)
    names = list(model.get_param_groups().keys())

    subset = [(names[0], names[1]), (names[1], names[2])]
    report = est.estimate_phi_report(ids, ids, coupling_pairs=subset)
    assert set(report.coupling) == set(subset), "coupling restricted to the given pairs"
    assert list(report.diag_frob.keys()) == names, "diagonals still cover every block"
    assert 0 <= report.phi <= 1


def test_is_param_grouped_model_for_phi() -> None:
    """A toy decoder provides finite curvature and every off-block pair."""
    torch.manual_seed(0)
    model = llm.SegmentedTransformer.from_preset("tiny")
    model.eval()

    ids = llm.random_token_batch(
        model.vocab_size, 2, 8, generator=torch.Generator().manual_seed(0)
    )

    report = ParamBlockEstimator(
        model, llm.CausalLMCrossEntropy(), n_probes=2
    ).estimate_phi_report(ids, ids)

    names = list(model.get_param_groups().keys())
    assert list(report.diag_frob.keys()) == names, "diag_frob must be group-major"
    assert 0 <= report.phi <= 1

    expected_pairs = {(v, w) for i, v in enumerate(names) for w in names[i + 1 :]}
    assert set(report.coupling) == expected_pairs, "coupling must cover all v<w pairs"


@pytest.mark.parametrize("via_profile", [False, True])
@pytest.mark.parametrize("allow_downloads", [None, "true", "1"])
def test_hf_model_and_tokenizer_share_download_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,

    via_profile: bool, allow_downloads: str | None,
) -> None:
    """Resolve the same local snapshot for both loaders unless explicitly permitted."""

    import huggingface_hub

    monkeypatch.delenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", raising=False)
    if allow_downloads is not None:
        monkeypatch.setenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", allow_downloads)

    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name)

    model_id = "fixture/decoder"
    cache = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", cache)

    backbone = torch.nn.Linear(2, 2).requires_grad_(False)
    weights, tokens = Mock(return_value=backbone), Mock(return_value=object())

    transformers = SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=weights),
        AutoTokenizer=SimpleNamespace(from_pretrained=tokens),
    )

    monkeypatch.setitem(sys.modules, "transformers", transformers)

    cfg = Exp9Config(backend="hf", dtype="float32")
    if via_profile:
        _, tokenizer = _build_model(cfg, model_id, torch.device("cpu"), torch.float32)
    else:
        _, tokenizer = llm.load_hf_segmented(model_id, dtype=cfg.dtype)

    local_only = allow_downloads != "1"
    if local_only:
        cache.assert_called_once_with(model_id, local_files_only=True)
    else:
        cache.assert_not_called()

    source = str(tmp_path) if local_only else model_id

    weights.assert_called_once_with(
        source, torch_dtype=torch.float32, local_files_only=local_only
    )
    tokens.assert_called_once_with(source, local_files_only=local_only)

    assert tokenizer is tokens.return_value
    assert all(p.requires_grad for p in backbone.parameters())
