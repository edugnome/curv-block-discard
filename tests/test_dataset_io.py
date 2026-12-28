"""Check local dataset resolution and offline measurement defaults."""

import sys
from types import SimpleNamespace

import pytest

from off_block_hessian.experiments import data


def test_cifar_uses_configured_root_and_does_not_download(monkeypatch, tmp_path):
    """Use the configured data directory for both splits with downloads disabled."""
    observed = []

    class Dataset:
        """Record CIFAR constructor arguments in a stub dataset."""

        def __init__(self, root, *, train, download, transform):
            """Record the selected split, root and download policy."""
            observed.append((root, train, download))

    monkeypatch.setenv("OFF_BLOCK_HESSIAN_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", raising=False)
    monkeypatch.setattr(data.torchvision.datasets, "CIFAR100", Dataset)
    monkeypatch.setattr(data, "DataLoader", lambda dataset, **kwargs: dataset)
    data.get_cifar100_loaders(2)

    assert observed == [(str(tmp_path), True, False), (str(tmp_path), False, False)]


def test_cars_missing_root_fails_without_a_network_fallback(monkeypatch):
    """Raise FileNotFoundError for a missing Cars mirror in offline mode."""

    def forbidden_download(*args, **kwargs):
        """Fail the test if a downloader is called."""
        raise AssertionError("network fallback was attempted")

    monkeypatch.setitem(
        sys.modules, "kagglehub", SimpleNamespace(dataset_download=forbidden_download)
    )
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_CARS_ROOT", raising=False)
    monkeypatch.delenv("OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS", raising=False)

    with pytest.raises(FileNotFoundError):
        data._cars_root()


@pytest.mark.parametrize("existing", [False, True])
def test_missing_cifar_is_an_error_with_no_downloader(monkeypatch, tmp_path, existing):
    """Report missing data for both absent and empty CIFAR directories."""
    root = tmp_path / "empty-cifar"
    if existing:
        root.mkdir()

    with pytest.raises(RuntimeError):
        data.get_cifar100_loaders(2, data_root=str(root))


@pytest.mark.parametrize("existing", [False, True])
def test_missing_cars_is_an_error_with_no_downloader(monkeypatch, tmp_path, existing):
    """Reject a missing or incomplete local Cars mirror."""
    root = tmp_path / "empty-cars"
    if existing:
        root.mkdir()

    monkeypatch.setenv("OFF_BLOCK_HESSIAN_CARS_ROOT", str(root))
    with pytest.raises(FileNotFoundError):
        data.get_stanford_cars_loaders(2, num_workers=0)
