"""Check GPU selection with the CUDA runtime inactive."""

from __future__ import annotations

import argparse
import os

import pytest
import torch

from off_block_hessian.experiments.cli import resolve_device


@pytest.fixture(autouse=True)
def _no_cuda_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the CUDA runtime inactive while varying the visibility mask."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _args(gpu: int | None, device: str = "auto") -> argparse.Namespace:
    """Build the device options passed to the selector."""
    return argparse.Namespace(gpu=gpu, device=device)


def test_gpu_pins_the_card_when_nothing_is_restricted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select one physical device from an unrestricted environment."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")

    assert resolve_device(_args(1)) == torch.device("cuda")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_gpu_narrows_a_visible_list_to_the_named_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Narrow the caller’s mask to the requested GPU."""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0, 2")

    assert resolve_device(_args(2)) == torch.device("cuda")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"


def test_gpu_outside_the_visible_list_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a hidden GPU and preserve the existing visibility mask."""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

    with pytest.raises(SystemExit):
        resolve_device(_args(0))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"


def test_without_gpu_flag_the_environment_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the visibility mask when selecting an automatic or explicit device."""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")

    assert resolve_device(_args(None)) == torch.device("cpu")
    assert resolve_device(_args(None, device="cuda")) == torch.device("cuda")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
