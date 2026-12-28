"""Check protocol metadata, JSON conversion and shard compatibility."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from off_block_hessian.experiments import block_profiles
from off_block_hessian.experiments import config as presets
from off_block_hessian.experiments import provenance as protocol
from off_block_hessian.experiments.decoder_profiles import Exp9Runner

if TYPE_CHECKING:
    from collections.abc import Iterator

_DEVICE = torch.device("cpu")

_CONFIGS: list[tuple[str, Any]] = [
    ("exp7", presets.Exp7Config.b1_cars()),
    ("exp7", presets.Exp7Config.b1_mlp()),
    ("exp8", presets.Exp8Config.a1_from_scratch()),
    ("exp8", presets.Exp8Config.a2_pretrained()),

    ("exp9", presets.Exp9Config.a3_toy()),
    ("exp9", presets.Exp9Config.a3_llm()),
    ("exp10", presets.Exp10Config()),
    ("exp11", presets.Exp11Config.b1_cars()),
]

# These field names may indicate credentials in a saved configuration.
_SECRET_HINTS = ("token", "secret", "password", "credential", "api_key")


def _reference(config: Any) -> Any:
    """Use the standard serialisers as a reference for the runner presets."""
    fields = dataclasses.asdict(config)
    if isinstance(config, presets.Exp8Config):
        del fields["output_dir"]

    return json.loads(json.dumps(fields))


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Every scalar of a nested block with the dotted path that reaches it."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else str(key))

    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


@pytest.mark.parametrize(("name", "config"), _CONFIGS)
def test_provenance_records_the_config(name: str, config: Any) -> None:
    """Compare recorded fields with an independent JSON representation."""
    block = protocol.provenance(config, experiment=name)
    assert block["experiment"] == name

    assert block["config"] == _reference(config)
    assert block["torch"] == str(torch.__version__)
    assert json.loads(json.dumps(block)) == block


def _assert_leaks_nothing(block: dict[str, Any], host: str, home: str) -> None:
    """Reject machine-specific paths, hostnames and credential fields."""
    for path, value in _leaves(block):
        assert not any(hint in path.lower() for hint in _SECRET_HINTS), path
        if not isinstance(value, str):
            continue

        assert not value.startswith(("/", "~", "\\")), (path, value)
        assert home not in value, (path, value)
        if len(host) >= 4:
            assert host not in value, (path, value)


def test_provenance_leaks_no_machine_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omit local machine details in checkout and synced-source metadata."""
    import socket

    host = socket.gethostname()
    home = str(Path.home())
    for name, config in _CONFIGS:
        _assert_leaks_nothing(protocol.provenance(config, experiment=name), host, home)

    monkeypatch.setattr(protocol, "git_commit", lambda: None)
    monkeypatch.setattr(protocol, "sync_source", lambda: _VALID_SYNC_SOURCE)
    synced = protocol.provenance(presets.Exp8Config(), experiment="exp8")
    _assert_leaks_nothing(synced, host, home)

    source_path = str(protocol._REPO_ROOT / protocol.SYNC_SOURCE_FILE)
    for _, value in _leaves(synced):
        if isinstance(value, str):
            assert source_path not in value


def test_config_to_dict_rejects_anything_but_a_config_instance() -> None:
    """Accept only a dataclass instance as protocol configuration."""
    with pytest.raises(TypeError):
        protocol.config_to_dict({"width": 64})

    with pytest.raises(TypeError):
        protocol.config_to_dict(presets.Exp8Config)


def _git_unavailable(*args: Any, **kwargs: Any) -> Any:
    """Simulate a missing Git binary."""
    raise FileNotFoundError("git")


def _git_times_out(*args: Any, **kwargs: Any) -> Any:
    """Simulate Git exceeding its subprocess deadline."""
    raise subprocess.TimeoutExpired(cmd="git", timeout=1.0)


def _no_checkout(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Simulate Git rejecting the checkout path."""
    return subprocess.CompletedProcess(args=["git"], returncode=128, stdout="")


@pytest.mark.parametrize("run", [_git_unavailable, _git_times_out, _no_checkout])
def test_git_provenance_unavailable(monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    """Report unknown commit and status when the Git commands fail."""
    monkeypatch.setattr(protocol.subprocess, "run", run)
    assert protocol.git_commit() is None
    assert protocol.git_dirty() is None


@pytest.mark.parametrize("status", [" M changed.py\n", ""])
def test_git_dirty_uses_the_working_tree_status(
    monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    """Distinguish a changed checkout from a clean one using Git status."""

    def git_status(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Return the selected porcelain status."""
        return subprocess.CompletedProcess(args=["git"], returncode=0, stdout=status)

    monkeypatch.setattr(protocol.subprocess, "run", git_status)
    assert protocol.git_dirty() is bool(status)


_VALID_SYNC_SOURCE = {
    "git_commit": "a" * 40,
    "git_dirty": True,
    "synced_at": "2026-09-22T00:00:00Z",
}


def test_sync_source_reads_a_valid_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read all fields of a valid synced-source note."""

    monkeypatch.setattr(protocol, "_REPO_ROOT", tmp_path)
    (tmp_path / protocol.SYNC_SOURCE_FILE).write_text(json.dumps(_VALID_SYNC_SOURCE))
    assert protocol.sync_source() == _VALID_SYNC_SOURCE


def test_sync_source_is_none_when_malformed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject a missing file, invalid JSON, a malformed 40-digit lowercase hex hash or a non-Boolean flag."""
    monkeypatch.setattr(protocol, "_REPO_ROOT", tmp_path)
    assert protocol.sync_source() is None, "no file at all"

    source_file = tmp_path / protocol.SYNC_SOURCE_FILE
    source_file.write_text("not json{")
    assert protocol.sync_source() is None, "not JSON"

    source_file.write_text(json.dumps({**_VALID_SYNC_SOURCE, "git_commit": "ABC123"}))
    assert protocol.sync_source() is None, "not a 40-char lowercase-hex commit"

    source_file.write_text(json.dumps({**_VALID_SYNC_SOURCE, "git_dirty": "yes"}))
    assert protocol.sync_source() is None, "git_dirty is not a bool"


def test_code_provenance_is_empty_when_there_is_neither(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return empty source metadata when both checkout and sync identities are unavailable."""

    monkeypatch.setattr(protocol, "git_commit", lambda: None)
    monkeypatch.setattr(protocol, "sync_source", lambda: None)
    assert protocol.code_provenance() == {}


def test_code_provenance_on_the_checkout_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefer checkout identity when Git is available."""
    monkeypatch.setattr(protocol, "git_commit", lambda: "a" * 40)
    monkeypatch.setattr(protocol, "git_dirty", lambda: True)

    assert protocol.code_provenance() == {
        "git_commit": "a" * 40,
        "git_dirty": True,
        "git_tree": "checkout",
    }


def test_code_provenance_on_the_synced_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fall back to the synced identity when the checkout is absent."""
    monkeypatch.setattr(protocol, "git_commit", lambda: None)
    monkeypatch.setattr(protocol, "sync_source", lambda: _VALID_SYNC_SOURCE)

    assert protocol.code_provenance() == {
        **_VALID_SYNC_SOURCE, "git_tree": "synced",
    }


def test_environment_block_is_torch_plus_code_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combine the Torch version with the checkout or synced-source identity."""

    monkeypatch.setattr(protocol, "git_commit", lambda: "b" * 40)
    monkeypatch.setattr(protocol, "git_dirty", lambda: False)
    environment = protocol.environment_block()
    assert environment == {"torch": str(torch.__version__), **protocol.code_provenance()}


def test_provenance_includes_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attach the recorded environment to the experiment protocol."""

    monkeypatch.setattr(protocol, "git_commit", lambda: "c" * 40)
    monkeypatch.setattr(protocol, "git_dirty", lambda: True)
    config = presets.Exp8Config()

    assert protocol.provenance(config, experiment="exp8") == {
        "experiment": "exp8",
        "config": protocol.config_to_dict(config),
        **protocol.environment_block(),
    }


def test_provenance_omits_git_commit_when_there_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave unavailable source fields out of the provenance record."""

    monkeypatch.setattr(protocol, "git_commit", lambda: None)
    monkeypatch.setattr(protocol, "sync_source", lambda: None)
    block = protocol.provenance(presets.Exp8Config(), experiment="exp8")
    assert not {"git_commit", "git_dirty", "git_tree", "synced_at"} & set(block)


def test_provenance_uses_the_checkout_when_there_is_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record checkout identity, including cleanliness only when known."""

    monkeypatch.setattr(protocol, "git_commit", lambda: "a" * 40)
    monkeypatch.setattr(protocol, "git_dirty", lambda: True)
    block = protocol.provenance(presets.Exp8Config(), experiment="exp8")

    assert block["git_commit"] == "a" * 40
    assert block["git_dirty"] is True
    assert block["git_tree"] == "checkout"
    assert "synced_at" not in block

    monkeypatch.setattr(protocol, "git_dirty", lambda: None)
    block = protocol.provenance(presets.Exp8Config(), experiment="exp8")
    assert block["git_tree"] == "checkout"
    assert "git_dirty" not in block


def test_provenance_falls_back_to_the_sync_source_when_there_is_no_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Include the synced identity in the result metadata."""

    monkeypatch.setattr(protocol, "git_commit", lambda: None)
    monkeypatch.setattr(protocol, "sync_source", lambda: _VALID_SYNC_SOURCE)
    block = protocol.provenance(presets.Exp8Config(), experiment="exp8")

    assert block["git_commit"] == _VALID_SYNC_SOURCE["git_commit"]
    assert block["git_dirty"] == _VALID_SYNC_SOURCE["git_dirty"]
    assert block["git_tree"] == "synced"
    assert block["synced_at"] == _VALID_SYNC_SOURCE["synced_at"]


def _block_meta(width: int = 4, **fields: Any) -> dict[str, Any]:
    """Build metadata for a synthetic block-profile shard."""

    return {
        "experiment": "exp8", "config": {"width": width, **fields},
        "torch": str(torch.__version__), "git_commit": "a" * 40,
        "git_dirty": False, "git_tree": "checkout",
    }


def test_merge_provenance_keeps_distinct_git_dirty_values() -> None:
    """Record both cleanliness states alongside their shared checkout identity."""
    meta = _block_meta()
    shards = [{protocol.META_KEY: {**meta, "git_dirty": dirty}} for dirty in (True, False)]
    merged = protocol.merge_provenance(shards)
    assert merged is not None

    assert merged["git_dirty"] == [False, True]
    assert merged["git_tree"] == meta["git_tree"]
    assert merged["git_commit"] == meta["git_commit"]


def test_merge_provenance_keeps_distinct_restore_locations(tmp_path: Path) -> None:
    """Retain the distinct restore locations and preserve the common protocol width."""
    dirs = [str(tmp_path / name) for name in ("second", "first", "second", "third")]
    shards = [{protocol.META_KEY: _block_meta(restore_checkpoints_dir=path)} for path in dirs]

    merged = protocol.merge_provenance(shards)
    assert merged is not None
    assert merged["config"]["restore_checkpoints_dir"] == sorted(set(dirs))
    assert merged["config"]["width"] == _block_meta()["config"]["width"]


def test_merge_provenance_rejects_a_measurement_field_mismatch() -> None:
    """Reject a disagreement over model width even with matching restore locations."""
    first = {protocol.META_KEY: _block_meta(width=4, restore_checkpoints_dir="previous")}
    second = {protocol.META_KEY: _block_meta(width=8, restore_checkpoints_dir="previous")}

    with pytest.raises(ValueError):
        protocol.merge_provenance([first, second])


@dataclasses.dataclass
class _WithARunLocation:
    """A config with one field excluded from protocol metadata."""

    kept: int = 1

    hidden: str = dataclasses.field(
        default="/should/not/appear", metadata={"provenance": False}
    )


@dataclasses.dataclass
class _OuterWithNestedRunLocation:
    """A config containing a nested run location."""

    top: int = 9
    inner: _WithARunLocation = dataclasses.field(default_factory=_WithARunLocation)


def test_config_to_dict_skips_a_field_marked_provenance_false() -> None:
    """The marked field is gone; every other field of the same config is untouched."""
    assert protocol.config_to_dict(_WithARunLocation()) == {"kept": 1}


def test_config_to_dict_skips_a_marked_field_on_a_nested_dataclass() -> None:
    """Exclude a run location at any nesting depth."""

    assert protocol.config_to_dict(_OuterWithNestedRunLocation()) == {
        "top": 9,
        "inner": {"kept": 1},
    }


def test_exp8_output_dir_never_reaches_the_block_even_when_absolute(tmp_path: Path) -> None:
    """Omit an output-only path from the recorded configuration even when it is absolute."""
    checkpoint_dir = str(tmp_path / "checkpoints")
    config = dataclasses.replace(presets.Exp8Config.a1_from_scratch(), output_dir=checkpoint_dir)
    block = protocol.provenance(config, experiment="exp8")
    assert "output_dir" not in block["config"]

    for path, value in _leaves(block):
        if isinstance(value, str):
            assert checkpoint_dir not in value, (path, value)


def test_exp8_restore_checkpoints_dir_is_recorded_unlike_output_dir() -> None:
    """Record which checkpoint inputs were restored, if any."""
    checkpoint_dir = "checkpoints/previous-run"
    base = presets.Exp8Config.a1_from_scratch()
    config = dataclasses.replace(base, restore_checkpoints_dir=checkpoint_dir)

    restored = protocol.provenance(config, experiment="exp8")
    assert restored["config"]["restore_checkpoints_dir"] == checkpoint_dir

    trained = protocol.provenance(base, experiment="exp8")
    assert trained["config"]["restore_checkpoints_dir"] is None


def test_data_keys_and_items_hide_the_reserved_key() -> None:
    """Return data in order with metadata removed."""
    bundle = {protocol.META_KEY: {"experiment": "exp8"}, "8": {"a": 1}, "12": {"a": 2}}
    assert protocol.data_keys(bundle) == ["8", "12"], "data order is the bundle's own"
    assert protocol.data_items(bundle) == [("8", {"a": 1}), ("12", {"a": 2})]

    assert protocol.data_keys({"8": {}}) == ["8"], "a bundle from before the block is untouched"
    assert protocol.data_keys({protocol.META_KEY: {}}) == []


_TRAINING = presets.TrainingConfig(epochs=1, seeds=[42], batch_size=2)


def _image_loaders(size: int = 16) -> tuple[DataLoader, DataLoader]:
    """Return small in-memory image batches for block measurements."""
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(4, 3, size, size), torch.randint(0, 10, (4,)))

    return DataLoader(data, batch_size=2), DataLoader(data, batch_size=2)


def _assert_runner_protocol(
    bundle: dict[str, Any], config: Any, experiment: str, keys: list[str]
) -> None:
    """Check that result data and the supplied protocol coexist in a JSON bundle."""

    assert protocol.data_keys(bundle) == keys, experiment
    assert bundle[protocol.META_KEY]["experiment"] == experiment
    assert bundle[protocol.META_KEY]["config"] == _reference(config), experiment
    json.dumps(bundle)  # Missing diagnostics may be NaN in result bundles.


def test_exp7_bundle_carries_its_provenance() -> None:
    """Record the supplied protocol in the synthetic optimiser comparison."""
    from tests.test_merge_results import synthetic_exp7_bundle, synthetic_exp7_config

    config = synthetic_exp7_config()
    _assert_runner_protocol(synthetic_exp7_bundle(), config, "exp7", config.methods)


def test_exp8_bundle_carries_its_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record the protocol used for the block measurements."""
    monkeypatch.setattr(
        block_profiles, "get_cifar100_image_loaders", lambda *_a, **_k: _image_loaders()
    )

    training = dataclasses.replace(_TRAINING, epochs=0)
    config = presets.Exp8Config(
        archs=["resnet18"], num_classes=10, checkpoint_epochs=["init"],
        n_probes=1, hessian_batch_size=2, training=training,
    )

    results = block_profiles.Exp8Runner(config, _DEVICE).run()
    _assert_runner_protocol(results, config, "exp8", config.archs)


def test_exp9_bundle_carries_its_provenance() -> None:
    """Use the self-contained toy decoder to check the provenance of a synthetic run."""
    config = presets.Exp9Config(
        models=["tiny"], seq_len=8, hessian_batch_size=2, n_probes=1, seeds=[42]
    )

    _assert_runner_protocol(Exp9Runner(config, _DEVICE).run(), config, "exp9", config.models)
