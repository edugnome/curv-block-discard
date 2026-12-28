"""Exercise the installed commands and publication of results outside a checkout."""

import json
import subprocess
import sys

# isort: split

from hashlib import sha256
from pathlib import Path

import pytest

from off_block_hessian import cli
from off_block_hessian.records.article import Record, mass_states
from off_block_hessian.records.integrity import verify_inputs
from off_block_hessian.reporting import article


@pytest.mark.parametrize("report", [article.reproduce, article.export])
def test_missing_inputs_leave_no_partial_output(tmp_path, report):
    """Missing input data stops report generation before it creates the destination."""
    output = tmp_path / "generated"
    with pytest.raises((FileNotFoundError, ValueError)):
        report(tmp_path / "missing", output)

    assert not output.exists()


@pytest.fixture
def mass_study(tmp_path: Path) -> tuple[Path, Record]:
    """Write a small, checksummed measurement at a caller-selected location."""
    root = tmp_path / "study"
    data = root / "data"
    (data / "study").mkdir(parents=True)

    state: Record = dict(cell="synthetic", seed=7, step=20, phase="A")

    losses = dict(theta=3.0, base=2.75, rest=2.625, full=2.5)
    state.update(reads=[losses], scales=dict(full=0.75))
    mass = dict(key=["synthetic", 7, 20], a=state)
    (data / "directions").mkdir()

    index = b"table,filename,title\nmain.1,loss.tex,Loss\n"
    files = {"data/directions/M.jsonl": json.dumps(mass).encode(), "data/study/tables.csv": index}
    for name, payload in files.items():
        (root / name).write_bytes(payload)

    hashes = [f"{sha256(payload).hexdigest()}  {name}\n" for name, payload in files.items()]
    (data / "SHA256SUMS").write_text("".join(hashes), encoding="ascii")
    return root, state


def test_inspect_reads_a_caller_supplied_relative_data_directory(tmp_path, mass_study):
    """Read and verify a synthetic measurement through the command outside the checkout."""
    root, state = mass_study
    key = [state["cell"], state["seed"], state["step"]]
    command = [sys.executable, "-I", "-B", "-m", cli.__package__, "inspect"]
    command.extend([*map(str, key), "--draw", "M", "--root", root.name])

    run = subprocess.run(command, cwd=tmp_path, capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result["key"] == key
    assert result["A"] == state["reads"][0]
    assert result["scales"] == state["scales"]

    assert result["draw"] == "M"
    assert "B" not in result


def test_reproduce_rejects_an_index_mismatch_without_publishing(tmp_path, monkeypatch, mass_study):
    """Reject a discrepancy between the calculated tables and the caller's on-disk index."""
    root, _ = mass_study

    def calculate(data_root):
        """Stub the calculation with a single table derived from the mass observations."""
        (row,) = mass_states(data_root).values()
        return {"main.2": str(row["reads"][0]["base"])}, {}

    monkeypatch.setattr(article, "verify", verify_inputs)
    monkeypatch.setattr(article, "_calculate", calculate)
    output = tmp_path / "generated"
    children = set(tmp_path.iterdir())

    with pytest.raises(ValueError) as error:
        article.reproduce(root, output, tables_only=True)
    assert all(table in str(error.value) for table in ("main.1", "main.2"))
    assert set(tmp_path.iterdir()) == children


@pytest.mark.parametrize("cmd", ["inspect", "verify-data", "reproduce", "export"])
def test_installed_cli_help_is_offline_outside_project(tmp_path, cmd):
    """Reader help runs outside the project with PyTorch imports and socket connections blocked."""

    snippet = (
        "import runpy, sys\n"
        "def guard(event, args):\n"
        "    if event == 'socket.connect' or (event == 'import' and args[0] == 'torch'):\n"
        "        raise AssertionError(event)\n"

        "sys.addaudithook(guard)\n"
        "sys.argv.pop(0)\n"
        "runpy.run_module(sys.argv[0], run_name='__main__')\n"
    )

    command = [sys.executable, "-I", "-B", "-c", snippet, cli.__package__, cmd, "--help"]
    subprocess.run(command, cwd=tmp_path, capture_output=True, check=True)


@pytest.mark.parametrize("folder", [".git", ".venv", "data"])
def test_output_cannot_enter_protected_directories(tmp_path, folder):
    """Reject a destination whose symlink resolves inside a protected tree."""
    protected = tmp_path / folder
    protected.mkdir()

    alias = tmp_path / "alias"
    alias.symlink_to(protected, target_is_directory=True)

    with pytest.raises(ValueError), article.destination(tmp_path, alias / "results"):
        pytest.fail("A protected destination was opened")
    assert not list(protected.iterdir())
