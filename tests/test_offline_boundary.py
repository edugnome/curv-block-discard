"""Check the download guards using synthetic audit events and blocked download entry points."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.parametrize("event", ["socket.connect", "socket.sendto", "urllib.Request"])
def test_network_audit_boundary_is_active(event: str) -> None:
    """Reject every monitored network audit event."""
    with pytest.raises(AssertionError):
        sys.audit(event, None)


def _run_isolated(command: str, cwd: Path, *args: str) -> None:
    """Run the check in an isolated Python subprocess with its own process-wide hooks."""
    subprocess.run([sys.executable, "-I", "-B", "-c", command, *args], cwd=cwd, check=True)


def test_boundary_is_active_before_fixtures_or_test_collection(tmp_path: Path) -> None:
    """Block networking as soon as the test configuration is loaded."""
    conftest = Path(__file__).with_name("conftest.py")

    command = (
        'import runpy, sys\n'
        'from pytest import raises\n'
        'runpy.run_path(sys.argv[1])\n'

        'with raises(AssertionError):\n'
        '    sys.audit("socket.connect", None)\n'
    )

    _run_isolated(command, tmp_path, str(conftest))


@pytest.fixture
def download_owners() -> dict[str, Any]:
    """Find the download entry points after installing the offline boundary."""

    import kagglehub
    import requests
    import torch.hub
    import torchvision.datasets.utils
    import torchvision.models._api

    return {
        "kaggle": kagglehub, "session": requests.sessions.Session,
        "hub": torch.hub, "weights": torchvision.models._api,
        "datasets": torchvision.datasets.utils,

        "cifar10": torchvision.datasets.CIFAR10,
        "cifar100": torchvision.datasets.CIFAR100,
    }


_DOWNLOAD_OPERATIONS = [
    ("kaggle", "dataset_download"), ("session", "request"),
    ("hub", "download_url_to_file"), ("hub", "load_state_dict_from_url"),
    ("weights", "load_state_dict_from_url"),

    ("datasets", "download_url"), ("datasets", "download_file_from_google_drive"),
    ("cifar10", "download"), ("cifar100", "download"),
]


@pytest.mark.parametrize(("owner", "name"), _DOWNLOAD_OPERATIONS)
def test_download_entry_points_are_replaced(
    download_owners: dict[str, Any], owner: str, name: str,
) -> None:
    """Reject downloader calls before they can fetch or reuse data."""

    with pytest.raises(AssertionError):
        getattr(download_owners[owner], name)("unused")


def test_dataset_and_model_caches_are_fresh_missing_paths() -> None:
    """Keep tests independent of existing datasets and cached models."""
    assert not Path(os.environ["OFF_BLOCK_HESSIAN_DATA_ROOT"]).exists()
    assert "OFF_BLOCK_HESSIAN_CARS_ROOT" not in os.environ

    for name in ("XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "KAGGLEHUB_CACHE"):
        assert not Path(os.environ[name]).exists()


def test_merge_help_needs_no_measurement_runtime(tmp_path: Path) -> None:
    """Show shard merge help with the PyTorch import blocked."""

    command = (
        'import sys\n'
        'sys.modules["torch"] = None\n'

        'from off_block_hessian.experiments.merge_results import main\n'
        'main(["--help"])\n'
    )

    _run_isolated(command, tmp_path)


def test_hidden_gpu_rejected_before_driver_import(tmp_path: Path) -> None:
    """Reject a masked GPU before importing PyTorch."""
    script = (
        'import os, sys\n'
        'from off_block_hessian.cli import main\n'
        'os.environ["CUDA_VISIBLE_DEVICES"] = ""\n'

        'try:\n'
        '    main(["train", "compare", "--gpu", "7"])\n'
        'except SystemExit as error:\n'
        '    assert error.code and "torch" not in sys.modules\n'

        'else:\n'
        '    raise AssertionError("Expected rejection of an invisible device")\n'
    )
    _run_isolated(script, tmp_path)
