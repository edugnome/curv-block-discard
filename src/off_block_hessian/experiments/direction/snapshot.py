"""Inventory source files for new measurements directly from the installed package."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from off_block_hessian.records.integrity import checksum as sha
from off_block_hessian.records.integrity import digest as digest

from . import require

PACKAGE = Path(__file__).resolve().parents[2]


def scientific_files(root: Path = PACKAGE) -> list[Path]:
    """Bind every measurement to the complete installed Python package."""
    numerical = ("hessian", "corrections", "experiments")
    modules = ("", *numerical, "analysis", "records", "reporting")

    for module in modules:
        folder = root / module
        require((folder / "__init__.py").is_file(), f"Missing package: {folder}")
    return sorted(root.rglob("*.py"))


def manifest(root: Path, paths: Iterable[Path]) -> dict[str, Any]:
    """Record the size and SHA-256 of each named Python source."""
    files = {}
    for path in paths:
        key = path.relative_to(root).as_posix()

        require(path.is_file(), f"Missing measurement source: {key}")
        require(
            path.suffix == ".py" and path.resolve() == path, f"Unsafe source: {key}"
        )
        files[key] = {"sha256": sha(path), "bytes": path.stat().st_size}

    require(bool(files), "Empty measurement source manifest")
    return {"sha256": digest(files), "n_files": len(files), "files": files}


def current_sources() -> dict[str, Any]:
    """Record the installed Python files, independent of their absolute path."""
    return manifest(PACKAGE, scientific_files())


def check_sources(root: Path, spec: dict[str, Any]) -> None:
    """Verify the source snapshot's file contents against its declared receipts."""

    files = spec["files"]
    size_ok = 0 < len(files) == spec["n_files"]
    require(size_ok and digest(files) == spec["sha256"], "Invalid source manifest")
    root = root.resolve()
    paths = []

    for key in files:
        name = Path(key)
        safe = not name.is_absolute() and ".." not in name.parts
        require(safe and name.as_posix() == key, f"Invalid source name: {key}")
        paths.append(root / name)

    require(manifest(root, paths) == spec, "Source snapshot differs from its manifest")


def save_sources(root: Path, spec: dict[str, Any]) -> None:
    """Save or check the source bytes before committing a new registration."""
    from .records import exclusive

    check_sources(PACKAGE, spec)

    for key in spec["files"]:
        path = root / key
        if not path.exists():
            require(path.resolve() == path, f"Unsafe snapshot target: {key}")
            exclusive(path, (PACKAGE / key).read_bytes())

    check_sources(root, spec)
