"""Read the checkpoint catalogue and fetch one explicitly selected Zenodo file."""

from __future__ import annotations

import csv
import hashlib
import os
import re
from io import StringIO

# isort: split

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO, Any
from urllib.request import HTTPRedirectHandler, build_opener

Record = dict[str, Any]
MAX_ARCHIVE_BYTES = 6_000_000_000
MAX_METADATA_BYTES = 16 * 1024**2
CHUNK_BYTES = 1024**2
_FIELDS = ("cell", "seed", "step", "filename", "bytes", "sha256", "draws")

_DATASETS = {"cars": "stanford_cars", "cub": "cub_200_2011"}
_CELLS = re.compile(r"resnet(?:18|50)-(?:cars|cub)")
_RECORD_URL = re.compile(r"https://zenodo\.org/records/[1-9][0-9]*(?:/files)?/?")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]{0,18})")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def key_of(record: Record) -> tuple[str, int, int]:
    """Check the profile, integer trajectory key and corresponding draw roster."""
    cell, seed, step = (record.get(field) for field in ("cell", "seed", "step"))
    if not isinstance(cell, str) or not _CELLS.fullmatch(cell):
        raise ValueError(f"Invalid checkpoint cell: {cell!r}")

    if type(seed) is not int or type(step) is not int or min(seed, step) < 0:
        raise ValueError("Invalid checkpoint seed or step")

    expected = "PS" if cell == "resnet50-cars" else "PSM"
    if record.get("draws") != expected:
        raise ValueError(f"Invalid draw roster for {cell}: expected {expected}")
    return cell, seed, step


def capture_config_key(cell: str) -> tuple[str, str]:
    """Translate the catalogue cell into the historical model and dataset names."""
    model, abbreviation = cell.split("-")
    return model, _DATASETS[abbreviation]


def checked_sha256(value: object, label: str) -> str:
    """Normalise a syntactically valid SHA-256 digest."""
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"Invalid SHA-256 for {label}")
    return value.lower()


def _decimal(value: str) -> int:
    """Parse a canonical, non-negative integer from the catalogue."""
    if not _DECIMAL.fullmatch(value):
        raise ValueError(f"Invalid catalogue integer: {value!r}")
    return int(value)


def _row(values: list[str]) -> Record:
    """Check the row identity, flat archive filename and download bounds."""
    if len(values) != len(_FIELDS):
        raise ValueError("Wrong number of fields in checkpoint catalogue row")

    row: Record = dict(zip(_FIELDS, values, strict=True))
    for field in ("seed", "step", "bytes"):
        row[field] = _decimal(row[field])

    cell, seed, step = key_of(row)
    if row["filename"] != f"{cell}_{seed}_{step}.zip":
        raise ValueError(f"Invalid archive filename for {cell}/{seed}/{step}")

    if not 0 < row["bytes"] <= MAX_ARCHIVE_BYTES:
        raise ValueError(f"Invalid archive size for {row['filename']}")
    row["sha256"] = checked_sha256(row["sha256"], row["filename"])
    return row


def read_index(path: Path) -> list[Record]:
    """Read the local CSV catalogue independently of the checkpoint ZIPs it lists."""
    with path.open("rb") as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    if len(data) > MAX_METADATA_BYTES:
        raise ValueError("Checkpoint catalogue is too large")

    reader = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    try:
        if next(reader, None) != list(_FIELDS):
            raise ValueError("Invalid checkpoint catalogue header")

        rows = [_row(fields) for fields in reader]
    except csv.Error as exc:
        raise ValueError(f"Invalid checkpoint catalogue at line {reader.line_num}") from exc

    if len({row["filename"] for row in rows}) != len(rows):
        raise ValueError("Duplicate checkpoint catalogue key")
    return rows


def copy_verified(
    source: IO[bytes], size: int, sha256: str, label: str, *, sink: IO[bytes] | None = None
) -> None:
    """Check a bounded stream and optionally retain the same checked bytes."""
    digest = hashlib.sha256()
    remaining = size

    while remaining:
        chunk = source.read(min(remaining, CHUNK_BYTES))
        if not chunk:
            break

        remaining -= len(chunk)
        digest.update(chunk)
        if sink is not None:
            sink.write(chunk)

    if remaining or source.read(1):
        raise ValueError(f"Size mismatch for {label}")
    if digest.hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {label}")


class _NoRedirect(HTTPRedirectHandler):
    """Restrict downloads to the specified HTTPS file URL."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """Limit each download to its original URL by rejecting redirects."""
        return None


def _download(url: str, row: Record, destination: Path) -> None:
    """Stage the download in a private file and publish it only at a new path."""
    with NamedTemporaryFile(dir=destination.parent, prefix=".checkpoint-", delete_on_close=False) as staged:
        with build_opener(_NoRedirect()).open(url, timeout=60) as source:
            copy_verified(source, row["bytes"], row["sha256"], row["filename"], sink=staged)

        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, destination)


def fetch(
    index: Path, cell: str, seed: int, step: int, *, base_url: str, output: Path
) -> Path:
    """Fetch one indexed ZIP using an explicit HTTPS Zenodo record or files URL."""
    if not _RECORD_URL.fullmatch(base_url):
        raise ValueError("Use an HTTPS Zenodo record URL, optionally ending in /files")

    if type(seed) is not int or type(step) is not int:
        raise ValueError("Expected an integer checkpoint seed and step")

    rows = read_index(index)
    row = next((r for r in rows if key_of(r) == (cell, seed, step)), None)
    if row is None:
        raise ValueError(f"No checkpoint in the index for {cell}/{seed}/{step}")

    output.mkdir(parents=True, exist_ok=True)
    destination = output / row["filename"]

    if os.path.lexists(destination):
        raise FileExistsError(destination)

    base = base_url.rstrip("/").removesuffix("/files")
    _download(f"{base}/files/{destination.name}", row, destination)
    return destination
