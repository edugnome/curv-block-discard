"""Check the origin and completeness of the reference measurements."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .article import Record


def require(condition: bool, message: str) -> None:
    """Reject an inconsistent measurement even when Python assertions are off."""
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    """Compute the SHA-256 digest of the original bytes."""
    return hashlib.sha256(data).hexdigest()


def checksum(path: Path) -> str:
    """Read a file in bounded chunks for checksum comparison."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(record: object) -> str:
    """Hash the sorted JSON representation used by the measurement ledger."""
    return sha(json.dumps(record, sort_keys=True, allow_nan=False).encode())


def verify_source(root: Path, name: str, record: Record) -> None:
    """Match one original source file to its recorded size and digest."""
    path = (root / name).resolve()
    valid = path.is_relative_to(root.resolve()) and path.suffix == ".py"
    require(valid and path.is_file(), f"Invalid measurement source: {name}")

    size_ok = path.stat().st_size == record["bytes"]
    if not size_ok or checksum(path) != record["sha256"]:
        raise ValueError(f"Measurement source differs from its snapshot: {name}")


def check_snapshot(spec: Record, root: Path) -> None:
    """Verify a saved code tree independently of the import path of the reader."""
    files = spec["files"]
    if not files or spec["n_files"] != len(files) or digest(files) != spec["sha256"]:
        raise ValueError("Incomplete or inconsistent source manifest")

    for name, record in files.items():
        verify_source(root, name, record)


def _index(text: str) -> dict[str, str]:
    """Read an unambiguous digest list, accepting the leading ./ in older lists."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.removeprefix("./")

        if name in result:
            raise ValueError(f"Duplicate checksum for {name}")
        result[name] = expected

    require(bool(result), "Empty checksum list")
    return result


def _data_files(root: Path) -> set[str]:
    """List all measurement inputs, including provenance and the study design."""
    folder = root / "data"
    names: set[str] = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink(), f"Symbolic link in measurement data: {path}")

        if path.is_file():
            names.add(path.relative_to(root).as_posix())
    return names - {"data/SHA256SUMS", "data/README.md", "data/LICENSE"}


def checked_inputs(root: Path) -> dict[str, str]:
    """Check both the membership and the contents of the public measurement set."""
    folder = root / "data"
    manifest = folder / "SHA256SUMS"
    require(not folder.is_symlink() and not manifest.is_symlink(), "Invalid data path")
    index = _index(manifest.read_text(encoding="utf-8"))

    changed = index.keys() ^ _data_files(root)
    if changed:
        raise ValueError(f"Files differ from the measurement inventory: {sorted(changed)}")

    for name, expected in index.items():
        path = root / name
        require(not path.is_symlink(), f"Invalid input path: {name}")
        require(checksum(path) == expected, f"Checksum mismatch: {name}")
    return index


def verify_inputs(root: Path) -> int:
    """Count the study inputs that agree with the reference inventory."""
    return len(checked_inputs(root))
