"""Inspect and verify a single captured checkpoint directly in its ZIP archive."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zlib

# isort: split

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BufferedReader, BytesIO
from pathlib import Path

# isort: split

from tempfile import SpooledTemporaryFile
from types import MappingProxyType
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from . import checkpoint_index as catalogue
from .checkpoint_index import Record

fetch = catalogue.fetch
read_index = catalogue.read_index

_BATCHES = ("B1", "B2", "B3", "B4")
_METADATA = ("index.json", "manifest.json", "observations.json")
_SCHEMA = "off-block-hessian/checkpoint/1"
_CAPTURE_PHASE = "after_provider_refresh_before_gradient_forward"
_MAX_EXPANDED_BYTES = 2 * catalogue.MAX_ARCHIVE_BYTES


@dataclass(frozen=True)
class _Member:
    """The expected uncompressed byte count and hash of a ZIP member."""

    size: int
    sha256: str


class _ZipStream(BufferedReader):
    """Bound individual ZIP reads, including the eager central directory read."""

    def read(self, size: int | None = -1, /) -> bytes:
        """Reject oversized reads before the ZIP parser allocates memory."""
        if size is None or size < 0:
            size = max(0, os.fstat(self.fileno()).st_size - self.tell())

        if size > catalogue.MAX_METADATA_BYTES:
            raise ValueError("Oversized ZIP directory or header")
        return super().read(size)


@contextmanager
def _archive(path: Path, sha256: str | None = None) -> Iterator[ZipFile]:
    """Use a single stream for optional ZIP hashing and archive access."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)

    with _ZipStream(os.fdopen(os.open(path, flags), "rb", buffering=0)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > catalogue.MAX_ARCHIVE_BYTES:
            raise ValueError("Expected a regular checkpoint ZIP of at most 6 GB")

        if sha256 is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("SHA-256 mismatch for checkpoint ZIP")
            stream.seek(0)

        try:
            with ZipFile(stream) as archive:
                yield archive
        except (BadZipFile, EOFError, zlib.error) as exc:
            raise ValueError(f"Invalid checkpoint ZIP: {exc}") from exc


def _object(value: object, label: str) -> Record:
    """Require a JSON object or tensor dictionary with context on failure."""
    if not isinstance(value, dict):
        raise ValueError(f"Expected a dictionary for {label}")
    return value


def _unique(pairs: list[tuple[str, object]]) -> Record:
    """Reject checkpoint metadata when a field appears more than once."""
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate field in checkpoint metadata")
    return record


def _invalid_constant(value: str) -> None:
    """Reject non-standard JSON constants in checkpoint metadata."""
    raise ValueError(f"Invalid JSON constant: {value}")


def _json(data: bytes, name: str) -> Record:
    """Decode one JSON member with unambiguous fields."""
    try:
        value = json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid {name}: {exc}") from exc

    return _object(value, name)


def _validate_info(info: ZipInfo) -> None:
    """Accept only regular, unencrypted, stored or deflated members."""
    kind = stat.S_IFMT(info.external_attr >> 16)
    ordinary = kind in (0, stat.S_IFREG) and not info.external_attr & 0x18
    if not ordinary or info.is_dir():
        raise ValueError(f"Not a regular ZIP member: {info.orig_filename!r}")

    # Reject encryption, patched data, strong encryption and masked headers.
    if info.orig_filename != info.filename or info.flag_bits & 0x2061:
        raise ValueError(f"Unsupported ZIP member flags or name: {info.orig_filename!r}")
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ValueError(f"Unsupported ZIP compression for {info.orig_filename!r}")


def _structure(archive: ZipFile) -> dict[str, ZipInfo]:
    """Reject unexpected paths, duplicate names and excessive expansion."""
    entries: dict[str, ZipInfo] = {}
    allowed = _names("PSM") | {"index.json"}

    for info in archive.infolist():
        name = info.orig_filename
        if name in entries or name not in allowed:
            raise ValueError(f"Unexpected or duplicate ZIP member: {name!r}")

        _validate_info(info)
        entries[name] = info

    if sum(info.file_size for info in entries.values()) > _MAX_EXPANDED_BYTES:
        raise ValueError("Checkpoint ZIP expands beyond 12 GB")

    for name in _METADATA:
        if name not in entries or not 0 < entries[name].file_size <= catalogue.MAX_METADATA_BYTES:
            raise ValueError(f"Missing or oversized checkpoint metadata: {name}")

    for info in entries.values():
        with archive.open(info):
            pass  # Opening a member checks its local header; tensor contents stay unread.
    return entries


def _names(draws: str) -> set[str]:
    """Enumerate the exact archive paths from the fixed layout and requested draws."""
    return {"manifest.json", "observations.json", "state.pt"} | {
        f"batches/{name}.pt" for name in _BATCHES
    } | {f"corrections/{draw}.pt" for draw in draws}


def _receipt(value: object, name: str) -> _Member:
    """Read the size and SHA-256 from the receipt, ignoring its historical path."""
    entry = _object(value, name)
    size = entry.get("bytes")

    if type(size) is not int or not 0 < size <= _MAX_EXPANDED_BYTES:
        raise ValueError(f"Invalid byte count for {name}")
    return _Member(size, catalogue.checked_sha256(entry.get("sha256"), name))


def _index_files(index: Record, entries: dict[str, ZipInfo]) -> dict[str, _Member]:
    """Cross-check ZIP membership and sizes against the complete index."""
    if index.get("schema") != _SCHEMA:
        raise ValueError("Unsupported checkpoint index schema")
    catalogue.key_of(index)
    files = _object(index.get("files"), "files")

    expected = _names(index["draws"])
    if files.keys() != expected or entries.keys() != expected | {"index.json"}:
        raise ValueError("ZIP members, draws and checkpoint index do not agree")

    result = {name: _receipt(files[name], name) for name in files}
    for name, spec in result.items():
        if entries[name].file_size != spec.size:
            raise ValueError(f"ZIP size does not match checkpoint index for {name}")
    return result


def _identity(record: Record, index: Record, phase: str, label: str) -> None:
    """Match a historical record to the checkpoint key and its expected phase."""
    cell, seed, step = catalogue.key_of(index)

    for name, expected in (("seed", seed), ("step", step)):
        value = record.get(name)
        if type(value) is not int or value != expected:
            raise ValueError(f"Checkpoint {name} differs in {label}")

    if record.get("phase") != phase or record.get("cell", cell) != cell:
        raise ValueError(f"Checkpoint phase or cell differs in {label}")
    if "key" in record:
        _record_key(record["key"], (cell, seed, step), label)


def _record_key(value: object, key: tuple[str, int, int], label: str) -> None:
    """Check legacy string identifiers and structured paired-record keys."""
    cell, seed, step = key
    if value == f"{cell}_{seed}_{step}":
        return

    if isinstance(value, list) and value == list(key):
        if all(type(part) is int for part in value[1:]):
            return
    raise ValueError(f"Checkpoint key differs in {label}")


def _bind_capture(manifest: Record, index: Record, capture: str) -> None:
    """Bind the unchanged manifest and its model profile to the state file."""
    _identity(manifest, index, _CAPTURE_PHASE, "capture manifest")
    config = _object(manifest.get("config"), "capture configuration")
    if (config.get("model"), config.get("dataset")) != catalogue.capture_config_key(index["cell"]):
        raise ValueError("Capture configuration does not match the checkpoint cell")

    if catalogue.checked_sha256(manifest.get("sha256"), "capture manifest") != capture:
        raise ValueError("State hash differs from the capture manifest")


def _phase(record: object, index: Record, phase: str, capture: str, label: str) -> Record:
    """Match one A or B receipt to the state and require its readings container."""
    row = _object(record, label)
    _identity(row, index, phase, label)
    if catalogue.checked_sha256(row.get("capture_sha256"), label) != capture:
        raise ValueError(f"State hash differs from {label}")

    container = list if phase == "A" else dict
    if not isinstance(row.get("reads"), container) or not row["reads"]:
        raise ValueError(f"Invalid readings for {label}")
    return row


def _transfer(record: Record, specs: dict[str, _Member], draw: str, factor: _Member) -> None:
    """Cross-check transfer input hashes with the indexed batches and factors."""
    batches = _object(record.get("batches"), f"{draw} transfer batch receipts")
    if batches.keys() != set(_BATCHES) or record["reads"].keys() != set(_BATCHES):
        raise ValueError(f"Wrong transfer batch roster for draw {draw}")

    for name in _BATCHES:
        label = f"{draw} {name} transfer receipt"
        if _receipt(batches[name], label) != specs[f"batches/{name}.pt"]:
            raise ValueError(f"Batch size or hash differs from {label}")

    if "factors_sha256" in record:
        digest = catalogue.checked_sha256(record["factors_sha256"], f"{draw} transfer factors")
        if digest != factor.sha256:
            raise ValueError(f"Factors hash differs for {draw} transfer")


def _bind_observations(observations: Record, index: Record, specs: dict[str, _Member]) -> None:
    """Match every draw to the indexed state, corrections and original transfer bytes."""
    if observations.keys() != set(index["draws"]):
        raise ValueError("Observations do not match the indexed draws")
    capture = specs["state.pt"].sha256

    for draw, value in observations.items():
        entry = _object(value, f"draw {draw}")
        expected = {"a"} if draw == "M" else {"a", "b"}
        if entry.keys() - {"key"} != expected:
            raise ValueError(f"Invalid phases for draw {draw}")

        if "key" in entry:
            _record_key(entry["key"], catalogue.key_of(index), f"draw {draw}")

        a = _phase(entry["a"], index, "A", capture, f"{draw} construction receipt")
        for name in ("scales", "gates", "models", "geometry", "control"):
            _object(a.get(name), f"{draw} construction {name}")

        factor = specs[f"corrections/{draw}.pt"]
        if _receipt(a.get("factors"), f"{draw} factors receipt") != factor:
            raise ValueError(f"Factors size or hash differs for draw {draw}")

        if draw != "M":
            b = _phase(entry["b"], index, "B", capture, f"{draw} transfer receipt")
            _transfer(b, specs, draw, factor)


def _read_embedded_index(archive: ZipFile, info: ZipInfo) -> bytes:
    """Read the bounded, self-describing index and reject truncated content."""
    with archive.open(info) as source:
        data = source.read(info.file_size)

    if len(data) != info.file_size:
        raise ValueError("Size mismatch for index.json")
    return data


def _read_json(archive: ZipFile, name: str, spec: _Member) -> Record:
    """Verify metadata bytes before interpreting them as JSON."""
    buffer = BytesIO()
    with archive.open(name) as source:
        catalogue.copy_verified(source, spec.size, spec.sha256, name, sink=buffer)
    return _json(buffer.getvalue(), name)


def _check_member(archive: ZipFile, name: str, spec: _Member) -> ZipInfo:
    """Check the member header again on an archive reopened after inspection."""
    entries = [info for info in archive.infolist() if info.orig_filename == name]
    if len(entries) != 1 or entries[0].file_size != spec.size:
        raise ValueError(f"Missing, duplicate or resized ZIP member: {name}")

    _validate_info(entries[0])
    return entries[0]


@dataclass(frozen=True)
class Checkpoint:
    """A checked archive with metadata available independently of PyTorch."""

    path: Path
    index: Record
    observations: Record
    manifest: Record
    _files: Mapping[str, _Member] = field(repr=False)

    @classmethod
    def open(cls, path: Path, *, sha256: str | None = None) -> Checkpoint:
        """Check ZIP structure, metadata hashes and historical receipt bindings."""
        path = Path(path).absolute()
        digest = None if sha256 is None else catalogue.checked_sha256(sha256, "checkpoint ZIP")

        with _archive(path, digest) as archive:
            entries = _structure(archive)
            raw_index = _read_embedded_index(archive, entries["index.json"])

            index = _json(raw_index, "index.json")
            specs = _index_files(index, entries)
            manifest = _read_json(archive, "manifest.json", specs["manifest.json"])
            observations = _read_json(archive, "observations.json", specs["observations.json"])

            _bind_capture(manifest, index, specs["state.pt"].sha256)
            _bind_observations(observations, index, specs)

        specs["index.json"] = _Member(len(raw_index), hashlib.sha256(raw_index).hexdigest())
        return cls(path, index, observations, manifest, MappingProxyType(specs))

    def verify(self) -> None:
        """Check every member against the bytes and hashes pinned during inspection."""
        with _archive(self.path) as archive:
            entries = _structure(archive)
            if entries.keys() != self._files.keys():
                raise ValueError("Checkpoint ZIP membership changed")

            for name, spec in self._files.items():
                with archive.open(entries[name]) as source:
                    catalogue.copy_verified(source, spec.size, spec.sha256, name)

    def _tensor(self, name: str) -> Record:
        """Load exactly the verified bytes, isolated from changes to the archive path."""
        spec = self._files[name]
        with SpooledTemporaryFile(max_size=8 * 1024**2) as verified:

            with _archive(self.path) as archive:
                info = _check_member(archive, name, spec)
                with archive.open(info) as source:
                    catalogue.copy_verified(source, spec.size, spec.sha256, name, sink=verified)

            import torch

            verified.seek(0)
            value = torch.load(verified, weights_only=True, map_location="cpu")
        return _object(value, name)

    def state(self) -> Record:
        """Load the checked model, construction batch and reference update on CPU."""
        return self._tensor("state.pt")

    def batch(self, name: str) -> Record:
        """Load one original transfer batch (B1 to B4) on CPU."""
        if name not in _BATCHES:
            raise ValueError(f"Expected a batch from B1 to B4, got {name!r}")
        return self._tensor(f"batches/{name}.pt")

    def factors(self, draw: str) -> Record:
        """Load the checked correction factors for one available draw on CPU."""
        if draw not in ("P", "S", "M") or f"corrections/{draw}.pt" not in self._files:
            raise ValueError(f"Unavailable checkpoint draw: {draw!r}")
        return self._tensor(f"corrections/{draw}.pt")
