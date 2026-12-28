"""Record experiment protocols and check whether result shards can be merged."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

log = logging.getLogger(__name__)

META_KEY: Final = "meta"
SPLIT_AXIS_FIELDS: Final = frozenset({"seeds", "methods", "archs", "models", "parts"})

# Retain shard-specific metadata separately from the measurement keys.
SORTED_DISTINCT_FIELDS: Final = frozenset({
    "torch", "git_commit", "git_dirty", "git_tree", "synced_at",
    "restore_checkpoints_dir",
})

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_GIT_TIMEOUT: Final = 5.0

# Restrict the provenance check to the measurement code and dependency specifications.
_PROVENANCE_PATHS: Final = ("src", "tools", "pyproject.toml", "uv.lock")
SYNC_SOURCE_FILE: Final = ".provenance-source"


def _git(*args: str) -> str | None:
    """Run Git against this checkout only, even inside another repository."""
    command = ["git", "-C", str(_REPO_ROOT), "--git-dir", str(_REPO_ROOT / ".git"), *args]

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=_GIT_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None

    return result.stdout.strip() if result.returncode == 0 else None


def git_commit() -> str | None:
    """Return the checkout's HEAD, if available."""
    return _git("rev-parse", "HEAD") or None


def git_dirty() -> bool | None:
    """Return whether the measured-code paths differ from HEAD, if known."""
    status = _git("status", "--porcelain", "--", *_PROVENANCE_PATHS)
    return bool(status) if status is not None else None


def sync_source() -> dict[str, Any] | None:
    """Read the source identity from a legacy synced checkout, if present."""
    import json

    try:
        raw = (_REPO_ROOT / SYNC_SOURCE_FILE).read_text()
    except OSError:
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        log.info("Ignoring malformed JSON in %s", SYNC_SOURCE_FILE)
        return None

    if not _is_valid_sync_source(data):
        log.info("Ignoring unexpected schema in %s", SYNC_SOURCE_FILE)
        return None

    return {key: data[key] for key in ("git_commit", "git_dirty", "synced_at")}


def _is_valid_sync_source(data: Any) -> bool:
    """Reject partial or malformed legacy source identities."""
    if not isinstance(data, dict):
        return False

    commit = data.get("git_commit")
    dirty = data.get("git_dirty")
    synced_at = data.get("synced_at")

    if not isinstance(commit, str) or len(commit) != 40:
        return False
    if set(commit) - set("0123456789abcdef"):
        return False

    return isinstance(dirty, bool) and isinstance(synced_at, str) and bool(synced_at)


def code_provenance() -> dict[str, Any]:
    """Prefer the local checkout to a legacy synced-source record."""
    commit = git_commit()
    if commit is None:
        return _synced_provenance()

    block: dict[str, Any] = {"git_commit": commit}
    dirty = git_dirty()
    if dirty is not None:
        block["git_dirty"] = dirty

    block["git_tree"] = "checkout"
    return block


def _synced_provenance() -> dict[str, Any]:
    """Describe a synced source tree only when its identity is available."""
    source = sync_source()
    if source is None:
        return {}

    return {
        "git_commit": source["git_commit"], "git_dirty": source["git_dirty"],
        "git_tree": "synced", "synced_at": source["synced_at"],
    }


def environment_block() -> dict[str, Any]:
    """Return the Torch version and available source identity."""
    import torch

    return {"torch": str(torch.__version__), **code_provenance()}


def config_to_dict(config: Any) -> dict[str, Any]:
    """Convert a config to JSON data, omitting fields marked as run locations."""
    if not _is_dataclass_instance(config):
        kind = type(config).__name__
        raise TypeError(f"config_to_dict() needs a config dataclass instance, got {kind}")

    converted = _jsonify(config)
    assert isinstance(converted, dict)
    return converted


def provenance(config: Any, *, experiment: str) -> dict[str, Any]:
    """Record the experiment name, config and runtime environment."""
    protocol = {"experiment": experiment, "config": config_to_dict(config)}
    return protocol | environment_block()


def _is_dataclass_instance(value: Any) -> bool:
    """Distinguish a dataclass instance from its class."""
    from dataclasses import is_dataclass

    return is_dataclass(value) and not isinstance(value, type)


def _jsonify(value: Any) -> Any:
    """Convert nested fields to JSON values, preserving their order."""
    if _is_dataclass_instance(value):
        return _jsonify_dataclass(value)

    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _jsonify_dataclass(config: Any) -> dict[str, Any]:
    """Serialise only the dataclass fields that describe measurement inputs."""
    from dataclasses import fields

    return {
        field.name: _jsonify(getattr(config, field.name))
        for field in fields(config)
        if field.metadata.get("provenance", True) is not False
    }


def data_keys(bundle: Mapping[str, Any]) -> list[str]:
    """Return the keys in record order, excluding metadata."""
    return [key for key in bundle if key != META_KEY]


def data_items(bundle: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Return the key-value pairs in record order, excluding metadata."""
    return [(key, bundle[key]) for key in data_keys(bundle)]


def merge_provenance(shards: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Merge compatible protocols, or return None for entirely unlabelled shards.

    Combine split axes and retain differences between environments. Conflicting
    protocol fields or incomplete metadata coverage raise ValueError.
    """
    blocks = [shard[META_KEY] for shard in shards if META_KEY in shard]
    if not blocks:
        return None

    missing = len(shards) - len(blocks)
    if missing:
        raise ValueError(f"{missing} of {len(shards)} shards lack the {META_KEY!r} block")

    return _merge_block(blocks)


def _merge_block(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Require matching field order before merging each metadata field."""
    fields = list(blocks[0])

    for block in blocks[1:]:
        if list(block) != fields:
            differing = f"{fields} vs {list(block)}"
            raise ValueError(f"{META_KEY}: shards record different fields ({differing})")

    return _merge_mapping(fields, blocks, path=META_KEY)


def _merge_field(field: str, values: Sequence[Any], *, path: str) -> Any:
    """Merge one field; split-axis and environment rules apply at any depth."""
    first, rest = values[0], values[1:]

    if isinstance(first, Mapping):
        fields = list(first)
        _require_matching_fields(fields, rest, path=path)
        return _merge_mapping(fields, values, path=path)

    if all(other == first for other in rest):
        return first
    if field in SPLIT_AXIS_FIELDS and all(isinstance(v, list) for v in values):
        return sorted({item for value in values for item in value})

    if field in SORTED_DISTINCT_FIELDS:
        return _distinct(values)

    other = next(other for other in rest if other != first)
    raise ValueError(f"{path}: differs between shards ({first!r} vs {other!r})")


def _require_matching_fields(fields: list[str], values: Sequence[Any], *, path: str) -> None:
    """Require matching ordered keys in a nested provenance mapping."""
    for value in values:
        if not isinstance(value, Mapping) or list(value) != fields:
            raise ValueError(f"{path}: shards record different fields here")


def _merge_mapping(
    fields: list[str], blocks: Sequence[Mapping[str, Any]], *, path: str
) -> dict[str, Any]:
    """Merge verified mappings while retaining field order and error paths."""

    return {
        key: _merge_field(key, [block[key] for block in blocks], path=f"{path}.{key}")
        for key in fields
    }


def _distinct(values: Sequence[Any]) -> Any:
    """Return one shared value or a sorted list of distinct values."""
    groups = (value if isinstance(value, list) else [value] for value in values)
    unique = sorted({item for group in groups for item in group})
    return unique[0] if len(unique) == 1 else unique
