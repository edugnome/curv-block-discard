"""Keep test data and model loading offline."""

from __future__ import annotations

import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest


def _block_network(event: str, args: tuple[Any, ...]) -> None:
    """Reject network audit events but allow local IPC for sharing tensor storage."""
    if event not in {"socket.connect", "socket.sendto", "urllib.Request"}:
        return

    if event != "urllib.Request" and args and getattr(args[0], "family", None) == socket.AF_UNIX:
        return
    _reject_download()


def _reject_download(*args: Any, **kwargs: Any) -> Any:
    """Fail immediately if a test attempts network access or a download."""
    raise AssertionError("network/download access is forbidden in synthetic tests")


# Active during test-module collection, before fixtures or scientific imports.
sys.addaudithook(_block_network)


def _guard_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local socket connections but block network clients and sockets."""
    import requests

    original_connect = socket.socket.connect

    def connect(sock: socket.socket, address: Any) -> None:
        """Delegate to the original connection only for local IPC."""
        if sock.family == socket.AF_UNIX:
            return original_connect(sock, address)
        _reject_download(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", _reject_download)
    monkeypatch.setattr(urllib.request, "urlopen", _reject_download)
    monkeypatch.setattr(requests.sessions.Session, "request", _reject_download)


def _guard_downloaders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable public download entry points even when they could use local caches."""
    import kagglehub
    import torch.hub
    import torchvision.datasets.utils
    import torchvision.models._api

    monkeypatch.setattr(kagglehub, "dataset_download", _reject_download)
    monkeypatch.setattr(torch.hub, "download_url_to_file", _reject_download)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", _reject_download)
    monkeypatch.setattr(torchvision.models._api, "load_state_dict_from_url", _reject_download)

    utils = torchvision.datasets.utils
    monkeypatch.setattr(utils, "download_url", _reject_download)
    monkeypatch.setattr(utils, "download_file_from_google_drive", _reject_download)
    monkeypatch.setattr(torchvision.datasets.CIFAR10, "download", _reject_download)
    monkeypatch.setattr(torchvision.datasets.CIFAR100, "download", _reject_download)


def _isolate_data_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests independent of the caller's data paths and model caches."""
    monkeypatch.setenv("OFF_BLOCK_HESSIAN_DATA_ROOT", str(tmp_path / "nonexistent-datasets"))
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", raising=False)
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_CARS_ROOT", raising=False)

    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    for name in ("XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "KAGGLEHUB_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / "empty-cache" / name))


@pytest.fixture(autouse=True)
def offline_test_boundary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Block downloads and isolate datasets and caches for each test."""

    _guard_network(monkeypatch)
    _guard_downloaders(monkeypatch)
    _isolate_data_paths(monkeypatch, tmp_path)
