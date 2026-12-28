"""Load and cache experiment results.json files."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from off_block_hessian.records.article import Record

from .config import DataPaths

log = logging.getLogger(__name__)

_cache: dict[Path, Record] = {}


def load(paths: DataPaths, experiment: str) -> Record:
    """Read a measurement bundle once per resolved path."""
    p = paths.get(experiment).resolve()
    if p in _cache:
        return _cache[p]
    log.info("Loading %s from %s", experiment, p)

    with p.open() as f:
        data = json.load(f)
    _cache[p] = data
    return data


def clear_cache() -> None:
    """Discard cached measurements before reloading changed inputs."""
    _cache.clear()
