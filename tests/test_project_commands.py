"""Exercise the source packager and protection of user-owned directories."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import project


@pytest.fixture
def release_dir(monkeypatch, tmp_path):
    """Prepare a miniature source tree with a self-contained study."""
    monkeypatch.setattr(project, "ROOT", tmp_path)
    files = {"data": "measurements.json", "figures": "axis.tex"}

    for name in project.CODE_PATHS:
        path = tmp_path / name
        if name in project.DIRECTORIES:
            path.mkdir()
            path /= files.get(name, "example.py")

        path.write_text("fixture\n")

    digest = sha256(b"fixture\n").hexdigest()
    contents = f"{digest}  data/measurements.json\n"
    (tmp_path / "data/SHA256SUMS").write_text(contents)

    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
    return tmp_path / "build" / "release"


def test_clean_requires_owned_build_directory(tmp_path):
    """Cleaning preserves an unrelated reporting directory."""
    output = tmp_path / "unowned"
    (output / "reporting").mkdir(parents=True)
    sentinel = output / "reporting" / "keep.bin"
    sentinel.write_bytes(b"data")

    with pytest.raises(ValueError):
        project.clean(output)
    assert sentinel.read_bytes() == b"data"


def test_clean_preserves_data_and_environment(monkeypatch, tmp_path):
    """Cleaning an owned build leaves scientific inputs untouched."""
    monkeypatch.setattr(project, "ROOT", tmp_path)
    build = tmp_path / "build"
    project.prepare(build)
    (build / "reporting").mkdir()

    (tmp_path / "data").mkdir()
    sentinel = tmp_path / "data" / "keep.bin"
    sentinel.write_bytes(b"data")
    project.clean(build)

    assert not (build / "reporting").exists()
    assert sentinel.read_bytes() == b"data"
    with pytest.raises(ValueError):
        project.clean(tmp_path / "data")


def test_release_uses_configured_version(release_dir, tmp_path):
    """A different version can coexist with the original archive."""
    first = project.release(release_dir)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.4"\n')
    second = project.release(release_dir)

    assert first != second and first.is_file() and second.is_file()
    with ZipFile(first) as package:
        for name in package.namelist():
            assert not Path(name).is_absolute() and ".." not in Path(name).parts


def test_release_rejects_path_in_version(release_dir, tmp_path):
    """Reject a version containing path components before creating the release directory."""
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "3/../other"\n')

    with pytest.raises(ValueError):
        project.release(release_dir)
    assert not release_dir.exists()


def test_release_refuses_existing_outputs(release_dir):
    """An existing release remains intact on a second invocation."""
    archive = project.release(release_dir)
    original = archive.read_bytes()

    with pytest.raises(FileExistsError):
        project.release(release_dir)
    assert archive.read_bytes() == original


def test_release_refuses_dangling_output_symlinks(release_dir, tmp_path):
    """A dangling link counts as an occupied output path."""
    archive = project.release(release_dir)
    archive.unlink()
    archive.symlink_to(tmp_path / "missing-output")

    with pytest.raises(FileExistsError):
        project.release(release_dir)


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".ckpt"])
def test_release_rejects_checkpoint_inputs(release_dir, tmp_path, suffix):
    """Reject local model checkpoint files in source release inputs."""
    (tmp_path / "data" / f"weights{suffix}").write_bytes(b"weights")

    with pytest.raises(ValueError):
        project.release(release_dir)


def test_clean_refuses_symlinked_generated_output(monkeypatch, tmp_path):
    """Cleaning the build directory must preserve links to input directories."""
    monkeypatch.setattr(project, "ROOT", tmp_path)
    build = tmp_path / "build"
    project.prepare(build)

    data = tmp_path / "data"
    data.mkdir()
    (build / "reporting").symlink_to(data, target_is_directory=True)

    with pytest.raises(ValueError):
        project.clean(build)
    assert data.is_dir()


def test_prepare_does_not_adopt_nonempty_foreign_directory(tmp_path):
    """A directory containing results must be marked by its owner first."""
    (tmp_path / "result.json").write_text("{}")
    with pytest.raises(ValueError):
        project.prepare(tmp_path)


def test_release_rejects_an_unregistered_measurement(release_dir, tmp_path):
    """Only registered observations may enter the public dataset."""
    private = tmp_path / "data" / "runs" / "private.json"
    private.parent.mkdir()
    private.write_bytes(b"{}")

    with pytest.raises(ValueError):
        project.release(release_dir)
    assert not release_dir.exists()
