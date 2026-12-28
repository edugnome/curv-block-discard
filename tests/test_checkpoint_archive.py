"""Exercise checkpoint and catalogue access using only synthetic bytes."""

from __future__ import annotations

import builtins
import csv
import hashlib
import json
import stat

# isort: split

from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
import torch

from off_block_hessian.records import checkpoint_index
from off_block_hessian.records.checkpoints import Checkpoint, fetch, read_index

_CELL = "resnet18-cub"
_SEED = 23
_STEP = 6
_BATCHES = ("B1", "B2", "B3", "B4")
Record = dict[str, Any]


def _sha(data: bytes) -> str:
    """Digest the original fixture bytes."""
    return hashlib.sha256(data).hexdigest()


def _tensor(marker: int) -> bytes:
    """Serialise a small CPU tensor dictionary as an ordinary PyTorch file."""
    data = BytesIO()
    torch.save({"x": torch.tensor([marker])}, data)
    return data.getvalue()


def _json(data: Record) -> bytes:
    """Serialise fixture metadata to JSON bytes, preserving field types."""
    return json.dumps(data).encode()


def _receipt(data: bytes) -> Record:
    """Describe a byte sequence as a file, with an intentionally unusable name."""
    return dict(bytes=len(data), sha256=_sha(data), name="../historical.pt")


def _manifest(tensors: dict[str, bytes], cell: str) -> Record:
    """Describe the exact synthetic capture and its configuration."""
    model, abbreviation = cell.split("-")
    dataset = "cub_200_2011" if abbreviation == "cub" else "stanford_cars"

    manifest = dict(seed=_SEED, step=_STEP, sha256=_sha(tensors["state.pt"]))
    manifest.update(phase="after_provider_refresh_before_gradient_forward")
    return dict(manifest, config=dict(model=model, dataset=dataset))


def _observations(tensors: dict[str, bytes], cell: str, draws: str) -> Record:
    """Build paired phase receipts referencing the same state and B batches."""
    result: Record = {}
    capture = dict(seed=_SEED, step=_STEP, capture_sha256=_sha(tensors["state.pt"]))
    batches = {b: _receipt(tensors[f"batches/{b}.pt"]) for b in _BATCHES}

    for draw in draws:
        factors = _receipt(tensors[f"corrections/{draw}.pt"])

        a = dict(capture, phase="A", reads=[{}], factors=factors)
        a.update(scales={}, gates={}, models={}, geometry={}, control={})
        result[draw] = {"a": a}
        if draw == "M":
            continue

        reads: dict[str, list[Record]] = {batch: [{}] for batch in _BATCHES}
        b = dict(capture, phase="B", batches=batches, reads=reads)
        result[draw].update(key=[cell, _SEED, _STEP], b=b)

        if draw == "S":
            a["key"] = b["key"] = f"{cell}_{_SEED}_{_STEP}"
            b["factors_sha256"] = factors["sha256"]

    return result


def _payload(cell: str = _CELL, draws: str = "PSM") -> tuple[dict[str, bytes], Record]:
    """Return members and their derived ZIP index for a synthetic checkpoint."""
    entries = {"state.pt": _tensor(5)}
    entries.update({f"batches/{b}.pt": _tensor(i) for i, b in enumerate(_BATCHES)})
    entries.update({f"corrections/{d}.pt": _tensor(ord(d)) for d in draws})

    entries["manifest.json"] = _json(_manifest(entries, cell))
    entries["observations.json"] = _json(_observations(entries, cell, draws))
    files = {name: _receipt(data) for name, data in entries.items()}
    for spec in files.values():
        del spec["name"]

    index = dict(cell=cell, seed=_SEED, step=_STEP, draws=draws, files=files)
    return entries, dict(index, schema="off-block-hessian/checkpoint/1")


def _write_zip(path: Path, entries: dict[str, bytes], index: Record) -> Path:
    """Write a small archive containing both stored and deflated members."""
    with ZipFile(path, "w") as archive:
        archive.writestr("index.json", _json(index))

        for name, data in entries.items():
            method = ZIP_DEFLATED if name.endswith(".json") else None
            archive.writestr(name, data, compress_type=method)
    return path


@pytest.mark.parametrize(("cell", "draws"), [(_CELL, "PSM"), ("resnet50-cars", "PS")])
def test_read_checkpoint(tmp_path: Path, cell: str, draws: str) -> None:
    """Verify archive access, CPU round trips and the profile-specific draw roster."""
    path = _write_zip(tmp_path / "sample.zip", *_payload(cell, draws))
    archive = Checkpoint.open(path, sha256=_sha(path.read_bytes()))
    archive.verify()

    assert archive.index["cell"] == cell
    assert archive.state()["x"].device.type == "cpu"

    assert archive.state()["x"].item() == 5
    assert archive.batch("B3")["x"].item() == 2
    for draw in draws:
        assert archive.factors(draw)["x"].item() == ord(draw)

    with pytest.raises(ValueError):
        archive.batch("../state")
    if draws == "PS":
        with pytest.raises(ValueError):
            archive.factors("M")


def test_metadata_and_verification_need_no_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect the metadata and verify all ZIP members while PyTorch imports are blocked."""
    path = _write_zip(tmp_path / "sample.zip", *_payload())
    index = _catalogue(tmp_path, path.read_bytes())
    import_module = builtins.__import__

    def without_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        """Treat PyTorch as unavailable and delegate all other imports."""
        if name.split(".", 1)[0] == "torch":
            raise ModuleNotFoundError(name)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torch)
    archive = Checkpoint.open(path, sha256=read_index(index)[0]["sha256"])
    assert archive.manifest["step"] == _STEP
    archive.verify()


def test_needs_matching_archive_digest(tmp_path: Path) -> None:
    """Check the outer digest against the complete ZIP and reject a member digest."""
    entries, index = _payload()
    path = _write_zip(tmp_path / "sample.zip", entries, index)
    with pytest.raises(ValueError):
        Checkpoint.open(path, sha256=_sha(entries["state.pt"]))


@pytest.mark.parametrize("issue", ("path", "symlink", "compression", "duplicate", "directory"))
def test_rejects_unsafe_zip_members(tmp_path: Path, issue: str) -> None:
    """Reject unsafe paths, special files, unsupported compression and ambiguity."""
    entries, index = _payload()
    data = entries["state.pt"]
    member = ZipInfo("state.pt")

    if issue != "duplicate":
        del entries["state.pt"]

    if issue == "path":
        member = ZipInfo("batches/../state.pt")
    elif issue == "symlink":
        member.create_system = 3
        member.external_attr = (stat.S_IFLNK | 0o777) << 16

    elif issue == "compression":
        member.compress_type = ZIP_BZIP2
    elif issue == "directory":
        member.external_attr = 0x10

    path = _write_zip(tmp_path / "sample.zip", entries, index)
    with ZipFile(path, "a") as archive:
        if issue == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr(member, data)

        else:
            archive.writestr(member, data)

    with pytest.raises(ValueError):
        Checkpoint.open(path)


@pytest.mark.parametrize("issue", ("manifest", "seed", "factors", "batches", "envelope", "by_draw"))
def test_rejects_inconsistent_receipts(tmp_path: Path, issue: str) -> None:
    """Reject conflicting receipt bindings even when the JSON and updated index digests are valid."""
    entries, index = _payload()
    manifest = json.loads(entries["manifest.json"])
    observed = json.loads(entries["observations.json"])

    if issue == "manifest":
        manifest["sha256"] = _sha(b"other state")

    elif issue == "seed":
        observed["P"]["a"]["seed"] += 1
    elif issue == "factors":
        observed["M"]["a"]["factors"]["sha256"] = _sha(entries["corrections/P.pt"])

    elif issue == "batches":
        observed["S"]["b"]["batches"]["B2"]["sha256"] = _sha(entries["batches/B1.pt"])
    elif issue == "envelope":
        observed["P"]["key"][2] += 1

    elif issue == "by_draw":
        observed["S"]["b"]["factors_sha256"] = _sha(entries["corrections/P.pt"])

    for name, value in (("manifest.json", manifest), ("observations.json", observed)):
        entries[name] = _json(value)
        index["files"][name] = dict(bytes=len(entries[name]), sha256=_sha(entries[name]))

    path = _write_zip(tmp_path / "sample.zip", entries, index)
    with pytest.raises(ValueError):
        Checkpoint.open(path)


def test_checks_metadata_hash_before_use(tmp_path: Path) -> None:
    """Reject altered metadata bytes that conflict with the digest in the ZIP index."""
    entries, index = _payload()
    name = "observations.json"
    entries[name] = entries[name].replace(b'"phase": "A"', b'"phase": "B"', 1)

    path = _write_zip(tmp_path / "sample.zip", entries, index)
    with pytest.raises(ValueError):
        Checkpoint.open(path)


def test_checks_only_requested_tensor_until_verify(tmp_path: Path) -> None:
    """Read intact metadata and batches; reject the damaged correction on access or verification."""
    entries, index = _payload()
    member = "corrections/S.pt"
    entries[member] = b"?" * len(entries[member])

    path = _write_zip(tmp_path / "sample.zip", entries, index)
    archive = Checkpoint.open(path)

    assert archive.batch("B2")["x"].item() == 1
    with pytest.raises(ValueError):
        archive.factors("S")
    with pytest.raises(ValueError):
        archive.verify()


def test_decodes_same_bytes_even_if_path_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decoder sees the verified bytes even if the ZIP changes before decoding."""

    entries, index = _payload()
    path = _write_zip(tmp_path / "sample.zip", entries, index)
    archive = Checkpoint.open(path)

    load = torch.load

    def replace_before_load(*args: Any, **kwargs: Any) -> Any:
        """Replace the ZIP path immediately before deserialisation."""
        entries["state.pt"] = _tensor(8)
        _write_zip(tmp_path / "new.zip", entries, index).replace(path)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", replace_before_load)
    assert archive.state()["x"].item() == 5
    with pytest.raises(ValueError):
        archive.state()


def _catalogue(tmp_path: Path, data: bytes, **replacements: str) -> Path:
    """Create a local CSV covering one selected archive and one other entry."""
    path = tmp_path / "checkpoints.csv"
    row = dict(cell=_CELL, seed=str(_SEED), step=str(_STEP), draws="PSM")
    fields = "cell seed step filename bytes sha256 draws".split()

    row.update(filename=f"{_CELL}_{_SEED}_{_STEP}.zip", bytes=str(len(data)), sha256=_sha(data))
    row.update(replacements)

    other = dict(row, step="9", filename=f"{_CELL}_{_SEED}_9.zip")

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([row, other])
    return path


def test_read_index_without_any_archives(tmp_path: Path) -> None:
    """Read seed, step and byte count as integers from the catalogue alone."""
    data = b"synthetic information"
    rows = read_index(_catalogue(tmp_path, data))

    assert [(row["seed"], row["step"], row["bytes"]) for row in rows] == [
        (_SEED, _STEP, len(data)), (_SEED, 9, len(data))
    ]


_BAD_ROWS = [
    {"filename": "../other.zip"}, {"step": "06"}, {"bytes": "0"},
    {"bytes": "6000000001"}, {"draws": "PS"}, {"sha256": "0"},
    {"step": "9", "filename": f"{_CELL}_{_SEED}_9.zip"},
]


@pytest.mark.parametrize("replacement", _BAD_ROWS)
def test_rejects_invalid_catalogue(tmp_path: Path, replacement: dict[str, str]) -> None:
    """Reject ambiguous keys and invalid filenames, digests, sizes and draws."""
    index = _catalogue(tmp_path, b"fixture", **replacement)
    with pytest.raises(ValueError):
        read_index(index)


def _stub_http(monkeypatch: pytest.MonkeyPatch, body: bytes) -> list[str]:
    """Supply the remote bytes entirely in memory and collect requested URLs."""
    urls: list[str] = []

    class Opener:
        """Serve fixture bytes from an in-memory HTTP stub."""

        def open(self, url: str, *, timeout: float) -> BytesIO:
            """Record the request and expose its fixture body as a stream."""
            urls.append(url)
            return BytesIO(body)

    monkeypatch.setattr(checkpoint_index, "build_opener", lambda *_: Opener())
    return urls


def test_fetch_requests_only_selected_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetch one archive and leave an existing destination unchanged on retry."""
    path = _write_zip(tmp_path / "source.zip", *_payload())
    body = path.read_bytes()

    index = _catalogue(tmp_path, body)
    urls = _stub_http(monkeypatch, body)
    output = tmp_path / "downloads"

    base = "https://zenodo.org/records/123/files/"
    result = fetch(index, _CELL, _SEED, _STEP, base_url=base, output=output)
    assert result.read_bytes() == body
    assert urls == [base + result.name]

    with pytest.raises(FileExistsError):
        fetch(index, _CELL, _SEED, _STEP, base_url=base, output=output)
    assert result.read_bytes() == body
    assert len(urls) == 1


@pytest.mark.parametrize("body", (b"to", b"sixx", b"bad"))
def test_failed_fetch_publishes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    """Publish nothing and clean up partial files on short, long or corrupt responses."""
    index = _catalogue(tmp_path, b"zip")
    _stub_http(monkeypatch, body)

    output = tmp_path / "downloads"
    with pytest.raises(ValueError):
        fetch(index, _CELL, _SEED, _STEP, base_url="https://zenodo.org/records/123", output=output)

    assert not list(output.iterdir())


_BAD_URLS = [
    "http://zenodo.org/records/123", "https://zenodo.org.example/records/123",
    "https://zenodo.org@other.org/records/123", "https://zenodo.org/records/123/../456",
    "https://zenodo.org/records/123?next=123", "https://zenodo.org/records/123/files/other.zip",
]


@pytest.mark.parametrize("base", _BAD_URLS)
def test_rejects_other_fetch_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base: str
) -> None:
    """Reject non-canonical URLs before sending a request or creating the destination."""

    index = _catalogue(tmp_path, b"zip")
    urls = _stub_http(monkeypatch, b"zip")

    output = tmp_path / "downloads"
    with pytest.raises(ValueError):
        fetch(index, _CELL, _SEED, _STEP, base_url=base, output=output)

    assert not urls
    assert not output.exists()


def test_pack_round_trip_and_changed_tensor(tmp_path):
    """Only the declared data enter a pack, and a substituted tensor is rejected."""
    from off_block_hessian.records.pack_checkpoint import pack

    entries, index = _payload()
    root = tmp_path / "state"
    for name, content in entries.items():
        target = root / name
        target.parent.mkdir(exist_ok=True, parents=True)

        target.write_bytes(content)
    (root / "notes.json").write_bytes(b"unrelated notes")
    output = tmp_path / "checkpoint.zip"
    pack(root, output)

    saved = Checkpoint.open(output)
    assert saved.index["cell"] == index["cell"]
    assert torch.equal(saved.state()["x"], torch.tensor([5]))
    with pytest.raises(FileExistsError):
        pack(root, output)

    (root / "batches/B2.pt").write_bytes(_tensor(42))
    other = tmp_path / "new.zip"
    with pytest.raises(ValueError):
        pack(root, other)
    assert not other.exists()
