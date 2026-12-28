"""Package the shared state and each construction of a regenerated checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# isort: split

from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .checkpoint_index import Record
from .checkpoints import _BATCHES, _SCHEMA, Checkpoint


def _index(folder: Path) -> Record:
    """Identify the study cell by its model and dataset."""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    cfg = manifest["config"]
    dataset = {"cub_200_2011": "cub", "stanford_cars": "cars"}[cfg["dataset"]]
    cell = f"{cfg['model']}-{dataset}"

    index = dict(schema=_SCHEMA, cell=cell, seed=manifest["seed"], step=manifest["step"])
    draws = "PS" if cell == "resnet50-cars" else "PSM"
    if draws == "PS" and (folder / "corrections/M.pt").exists():
        raise ValueError("The reference study accepts P and S only")
    return dict(index, draws=draws, files={})


def _info(name: str) -> ZipInfo:
    """Use a fixed timestamp and preserve uncompressed tensor bytes."""
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16

    if name == "observations.json":
        info.compress_type = ZIP_DEFLATED

    return info


def _write(archive: ZipFile, folder: Path, name: str) -> Record:
    """Stream a regular file from the selected directory, rejecting symbolic links."""
    path = folder / name
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected a regular checkpoint file: {path}")

    info = _info(name)
    info.file_size = path.stat().st_size
    digest = hashlib.sha256()

    with path.open("rb") as source, archive.open(info, "w") as target:
        while chunk := source.read(4 << 20):
            digest.update(chunk)
            target.write(chunk)

    return dict(bytes=info.file_size, sha256=digest.hexdigest())


def pack(folder: Path, output: Path) -> None:
    """Write a portable ZIP only if its tensor receipts match the original files."""
    folder = folder.resolve(strict=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    index = _index(folder)

    names = ["state.pt", "manifest.json"]
    names.extend(f"batches/{b}.pt" for b in _BATCHES)
    names.extend(f"corrections/{d}.pt" for d in index["draws"])
    names.append("observations.json")

    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "checkpoint.zip"
        with ZipFile(path, "x") as archive:
            index["files"] = {n: _write(archive, folder, n) for n in names}

            text = json.dumps(index, indent=2, allow_nan=False) + "\n"
            archive.writestr(_info("index.json"), text)
        Checkpoint.open(path)
        output.hardlink_to(path)


def main(argv: list[str] | None = None) -> None:
    """Package the directory for one generated checkpoint state as a ZIP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory of one generated state")
    parser.add_argument("output", type=Path, help="new ZIP file")

    args = parser.parse_args(argv)
    pack(args.folder, args.output)
    print(args.output)
