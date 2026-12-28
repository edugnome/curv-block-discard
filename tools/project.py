"""Build a reproducible source ZIP and manage the local build directory."""

import argparse
import re
import shutil
import tomllib

# isort: split

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SDK_NAME = "off-block-hessian"
MARKER = f".{SDK_NAME}-build"
GENERATED_PATHS = ("reporting", "tables", "release", "mypy", "pytest", "ruff")

DIRECTORIES = ("src", "tests", "tools", "data", "figures")
CODE_PATHS: tuple[str, ...] = DIRECTORIES
CODE_PATHS += ("README.md", "REPRODUCTION.md", "LICENSE", "CITATION.cff")

CODE_PATHS += (".zenodo.json", "pyproject.toml", "uv.lock", "Makefile")
CODE_PATHS += (".python-version", ".gitignore", "reproduce.py")


def _build_marker(build_dir: Path) -> Path:
    """Recognise build directories created under either distribution name."""
    current = build_dir / MARKER
    legacy = build_dir / ".curv-block-discard-build"

    if current.exists() or current.is_symlink():
        return current
    return legacy if legacy.exists() or legacy.is_symlink() else current


def _protected() -> Iterator[Path]:
    """Reserve input trees and the Python environment for read-only access."""
    names = DIRECTORIES + ("docs", "paper", ".venv", ".git")
    for name in names:
        yield (ROOT / name).resolve()


def _check_build_path(build_dir: Path) -> Path:
    """Keep generated outputs apart from project inputs, even via symlinks."""
    if build_dir.is_symlink():
        raise ValueError(f"Build directory is a symbolic link: {build_dir}")
    build_dir = build_dir.resolve()

    if ROOT.is_relative_to(build_dir):
        raise ValueError("Build directory must not contain the source project")

    working = ROOT / "working"
    if build_dir.is_relative_to(working) and not build_dir.is_relative_to(
        working / "build"
    ):
        raise ValueError("Private build outputs belong under working/build")

    if any(build_dir.is_relative_to(path) for path in _protected()):
        raise ValueError("Build directory overlaps a source or data directory")
    return build_dir


def prepare(build_dir: Path) -> None:
    """Claim an empty directory or recognise one belonging to this checkout."""
    build_dir = _check_build_path(build_dir)
    marker = _build_marker(build_dir)
    if marker.is_symlink():
        raise ValueError("Invalid build marker")

    if marker.is_file():
        if marker.read_text(encoding="utf-8").strip() != str(ROOT):
            raise ValueError("Build directory belongs to another checkout")
        return

    if build_dir.exists() and any(build_dir.iterdir()):
        raise ValueError("Refusing to adopt a non-empty, unmarked build directory")
    build_dir.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as handle:
        handle.write(f"{ROOT}\n")


def _include(path: Path, group: str) -> bool:
    """Keep source, figure templates and the public observation formats."""
    if path.is_symlink():
        raise ValueError(f"Symlink in release inputs: {path}")
    if not path.is_file():
        return False

    parts = path.relative_to(ROOT / group).parts
    if any(p.startswith(".") or p.endswith(".egg-info") for p in parts):
        return False
    if "__pycache__" in parts:
        return False

    if group == "data" and path.name in ("README.md", "LICENSE", "SHA256SUMS"):
        return True
    data = (".json", ".jsonl", ".csv", ".tsv", ".md")
    extensions = {"data": data, "figures": (".tex",)}.get(group, (".py",))

    if path.suffix not in extensions:
        raise ValueError(f"Unexpected release input: {path}")
    return True


def _data_members(inventory: dict[str, str]) -> set[Path]:
    """Limit release data to verified measurements and their documentation."""
    members = {ROOT / n for n in inventory if n.startswith("data/")}
    for name in ("LICENSE", "README.md", "SHA256SUMS"):
        members.add(ROOT / "data" / name)
    return members


def _inputs() -> Iterator[Path]:
    """Reject absent inputs before creating a release archive."""
    from off_block_hessian.records.integrity import checked_inputs

    inventory = checked_inputs(ROOT)
    for name in CODE_PATHS:
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f"Symlink in release inputs: {path}")

        if not path.exists():
            raise FileNotFoundError(f"Missing release input: {path}")

        if name == "data":
            members = _data_members(inventory)
            yield from (p for p in sorted(members) if _include(p, name))
            continue

        if path.is_dir():
            yield from (p for p in sorted(path.rglob("*")) if _include(p, name))
        else:
            yield path


def _version() -> str:
    """Read the version used by both the wheel and the source distribution."""
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]

    if not isinstance(version, str) or not re.fullmatch(
        r"[0-9][A-Za-z0-9.+!_-]*", version
    ):
        raise ValueError("Invalid archive version")
    return version


def _write(archive: ZipFile, name: str, data: bytes) -> None:
    """Give every member a stable timestamp and regular-file permissions."""
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16

    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def _package(path: Path, inputs: list[Path], version: str) -> None:
    """Write the installed sources, study inputs and documentation in stable order."""
    prefix = f"{SDK_NAME}-{version}/"

    with ZipFile(path, "x") as archive:
        for source in inputs:
            name = source.relative_to(ROOT).as_posix()
            _write(archive, prefix + name, source.read_bytes())

        _write(archive, prefix + "VERSION", (version + "\n").encode())


def release(output: Path) -> Path:
    """Build a single source distribution and preserve any previous release."""
    output = _check_build_path(output)
    version = _version()
    archive = output / f"{SDK_NAME}-{version}.zip"

    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"Refusing to replace {archive}")

    inputs = list(_inputs())
    if sum(f.stat().st_size for f in inputs) > 100_000_000:
        raise ValueError("Public release inputs exceed 100 MB")

    prepare(output.parent)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        built = Path(temp) / archive.name
        _package(built, inputs, version)

        archive.hardlink_to(built)
    return archive


def clean(build_dir: Path) -> None:
    """Remove named generated outputs only after checking every target."""
    build_dir = _check_build_path(build_dir)
    if not build_dir.exists():
        return
    marker = _build_marker(build_dir)

    if not marker.is_file() or marker.is_symlink():
        raise ValueError("Invalid build directory marker")
    if marker.read_text(encoding="utf-8").strip() != str(ROOT):
        raise ValueError("Build directory belongs to another checkout")

    for name in GENERATED_PATHS:
        target = _check_build_path(build_dir / name)
        if any(path.is_relative_to(target) for path in _protected()):
            raise ValueError(f"Protected source under {target}")

    for name in GENERATED_PATHS:
        target = build_dir / name
        if target.is_dir():
            shutil.rmtree(target)


def main() -> None:
    """Select a repository maintenance task from the Makefile."""
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("release", "clean", "prepare"))
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()

    if args.action == "release":
        print(release(args.build_dir / "release"))
        return

    if args.action == "clean":
        clean(args.build_dir)
    else:
        prepare(args.build_dir)


if __name__ == "__main__":
    main()
