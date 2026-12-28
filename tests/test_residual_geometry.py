"""Check saved residual maps against dense calculations on small bases."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from off_block_hessian.analysis.pilot_ablation import basis_extremes
from off_block_hessian.corrections.subspace import rebuild
from off_block_hessian.records import factors as diagnostic

Record = dict[str, Any]


def factors() -> Record:
    """Use a signed quadratic on two independent columns."""
    columns = [{"start": 0, "stop": 2, "values": torch.eye(2)}]
    data: Record = {"dim": 2, "columns": columns, "transform": torch.eye(2)}

    data["eigenvalues"] = torch.tensor([1.0, -2.0])
    data["eigenvectors"] = torch.eye(2)
    return data


def test_orthonormal_basis_preserves_the_map() -> None:
    """The Gram matrix is the identity and whitening preserves the map."""
    result = diagnostic.analyze_subspace(factors())
    assert result["status"] == "available"
    assert result["gram_eigen_min"] == pytest.approx(1)
    assert result["map_relative_difference"] == pytest.approx(0, abs=1e-14)


def _dense_maps(
    basis: Tensor, vectors: Tensor, values: Tensor
) -> tuple[Tensor, Tensor]:
    """Use QR for the coordinate change and an SVD for the absolute spectrum."""

    q, r = torch.linalg.qr(basis)
    saved_columns = basis @ vectors
    saved = saved_columns @ torch.diag(1 / (1 + values.abs())) @ saved_columns.T

    coordinates = torch.linalg.solve(r.T, vectors)
    signed = coordinates @ torch.diag(values) @ coordinates.T
    _, singular, vt = torch.linalg.svd(signed)
    absolute = vt.T @ torch.diag(singular) @ vt

    other = q @ torch.linalg.solve(absolute + torch.eye(len(values)), q.T)
    return saved, other


def test_overlapping_blocks_match_dense_geometry() -> None:
    """Rebuild the saved and whitened maps and compare both with dense references."""
    data = factors()

    data["dim"] = 3
    data["columns"] = [
        {"start": 0, "stop": 2, "values": torch.tensor([[1.0], [2.0]])},
        {"start": 1, "stop": 3, "values": torch.tensor([[3.0], [1.0]])},
    ]

    data["transform"] = torch.tensor([[1.01, 0.3], [0.0, 0.99]], dtype=torch.float64)
    data["eigenvectors"] = torch.tensor([[1.0, 0.02], [0.0, 1.0]], dtype=torch.float64)
    dense = torch.tensor([[1.0, 0.0], [2.0, 3.0], [0.0, 1.0]], dtype=torch.float64)
    basis = dense @ data["transform"]

    gram = basis.T @ basis
    spectrum = torch.linalg.eigvalsh(gram)
    result = diagnostic.analyze_subspace(data)
    assert result["gram_eigen_min"] == pytest.approx(spectrum[0].item())
    assert result["gram_eigen_max"] == pytest.approx(spectrum[-1].item())

    norm = torch.linalg.matrix_norm
    error = gram - torch.eye(len(gram))
    assert result["gram_max_entry_error"] == pytest.approx(error.abs().max().item())
    assert result["gram_spectral_error"] == pytest.approx(norm(error, ord=2).item())
    assert result["gram_condition"] == pytest.approx(torch.linalg.cond(gram).item())

    signed_values = data["eigenvalues"].double()
    saved, white = _dense_maps(basis, data["eigenvectors"], signed_values)
    expected = (norm(saved - white, ord=2) / norm(saved, ord=2)).item()
    assert result["map_relative_difference"] == pytest.approx(expected, abs=1e-12)

    native, whitened, info = rebuild(diagnostic.to_space(data))
    assert info["relative_map_difference"] == pytest.approx(expected, abs=1e-12)
    for operator, reference in ((native, saved), (whitened, white)):
        for vector in torch.eye(len(basis), dtype=torch.float64):
            action = operator.lift(operator.inverse @ operator.project(vector))

            torch.testing.assert_close(action, reference @ vector, rtol=0, atol=1e-12)


def test_dependent_columns_are_not_truncated() -> None:
    """Report the singular Gram matrix and reject the whitening control."""
    data = factors()
    column = {"start": 0, "stop": 2, "values": torch.tensor([[1.0], [0.0]])}
    data["columns"] = [column, column]

    result = diagnostic.analyze_subspace(data)
    assert result["status"] == "nonpositive_gram"
    assert result["map_relative_difference"] is None
    assert result["gram_condition"] is None

    with pytest.raises(ValueError):
        rebuild(diagnostic.to_space(data))


def test_zero_saved_map_is_explicitly_unavailable() -> None:
    """A zero denominator leaves the Gram condition number defined."""
    data = factors()
    data["eigenvectors"].zero_()

    result = diagnostic.analyze_subspace(data)
    assert result["status"] == "undefined_map_denominator"
    assert result["map_relative_difference"] is None
    assert result["gram_condition"] == pytest.approx(1)


@pytest.mark.parametrize(
    "field", ["transform", "eigenvectors", "eigenvalues", "values"]
)
def test_nonfinite_factors_are_rejected(field: str) -> None:
    """Reject non-finite entries before attempting a spectral decomposition."""

    data = factors()
    source = data["columns"][0] if field == "values" else data
    source[field].flatten()[0] = math.nan

    with pytest.raises(ValueError):
        diagnostic.analyze_subspace(data)


def test_invalid_shapes_are_rejected() -> None:
    """Block extents and retained rank must agree with the stored tensors."""
    data = factors()
    data["columns"][0]["stop"] = 1
    with pytest.raises(ValueError):
        diagnostic.analyze_subspace(data)

    data = factors()
    data["transform"] = torch.empty(2, 0)
    with pytest.raises(ValueError):
        diagnostic.analyze_subspace(data)


def _identity(seed: int, step: int) -> Record:
    """Identify a completed synthetic capture and its source."""
    identity = {"measurement_schema": 2, "seed": seed, "step": step}
    return {**identity, "capture_sha256": "capture", "current_source_sha256": "source"}


def _write_draw(state: Path, key: tuple[int, int, str]) -> Record:
    """Save one factor file with an independently recorded native rejection."""
    seed, step, draw = key
    metadata = _identity(seed, step)
    metadata.update(drawset=draw, seeds={"basis": seed}, registration_sha256="protocol")

    path = state / f"factored_{draw}.pt"
    torch.save({**metadata, "subspace": factors()}, path)
    artifact = dict(metadata, filename=path.name, sha256=diagnostic.sha256(path))

    coverage: Record = {"status": "nonorthogonal_basis", "eta_action": None}
    coverage["orthonormality_error"] = 0.01
    return dict(metadata, factored_geometry=artifact, coverage=coverage)


def test_one_file_checks_identity_and_hash_before_loading(tmp_path: Path) -> None:
    """Reject a misplaced record and a damaged tensor file before deserialisation."""
    key = (7, 5, "primary")
    record = _write_draw(tmp_path, key)
    artifact = record["factored_geometry"]
    path = tmp_path / artifact["filename"]

    factor = diagnostic.load_factor(path, artifact, key)
    digest = diagnostic.sha256(path)
    diagnostic.validate_identity(factor, artifact, *key, digest)

    with pytest.raises(ValueError):
        diagnostic.validate_identity(factor, artifact, key[0] + 1, *key[1:], digest)
    with pytest.raises(ValueError):
        diagnostic.validate_identity(factor, artifact, *key, "different")

    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        diagnostic.load_factor(path, artifact, key)


def test_incomplete_or_duplicate_cases_are_rejected() -> None:
    """Require every expected draw key exactly once."""
    cases = diagnostic.ROSTER
    with pytest.raises(ValueError):
        diagnostic.validate_roster(cases[:-1])

    with pytest.raises(ValueError):
        diagnostic.validate_roster([*cases[:-1], cases[0]])


@pytest.fixture(scope="module")
def pilot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write mutually consistent result, completion and tensor records."""
    tmp_path = tmp_path_factory.mktemp("pilot")
    measurements: dict[Path, Record] = {}

    for seed, step, draw in diagnostic.ROSTER:
        state = tmp_path / f"seed_{seed}_step_{step:06d}"
        state.mkdir(exist_ok=True)

        case = _write_draw(state, (seed, step, draw))
        measurements.setdefault(state, {})[draw] = case

    for state, draws in measurements.items():
        sample = next(iter(draws.values()))
        identity = _identity(sample["seed"], sample["step"])
        identity["registration"] = {"sha256": "protocol"}
        status = {"status": "complete", "measurement_identity": identity}

        result = dict(identity, status="complete", phase="final", drawsets=draws)
        (state / "status.json").write_text(json.dumps(status))
        (state / "results.json").write_text(json.dumps(result))
    return tmp_path


def test_diagnostic_preserves_native_screen(pilot: Path, tmp_path: Path) -> None:
    """The FP64 map can be available even when native projection was rejected."""
    output = tmp_path / "geometry.json"
    args = ["--run-root", str(pilot), "--output", str(output)]
    diagnostic.main(args)
    data = json.loads(output.read_text())

    for row in data["rows"]:
        assert row["native_screen"]["eta_action"] is None
        assert row["native_screen"]["status"] == "nonorthogonal_basis"
        assert row["represented_factor"]["map_relative_difference"] == pytest.approx(0)

    limits = basis_extremes(data)
    assert limits["gram_min"] <= limits["gram_max"]
    with pytest.raises(FileExistsError):
        diagnostic.main(args)


@pytest.mark.parametrize(
    "field", ["retained_columns", "gram_spectral_error", "gram_condition"]
)
def test_scalar_summary_rejects_invalid_geometry(pilot: Path, field: str) -> None:
    """A bad rank or non-finite diagnostic invalidates the summary."""

    data = diagnostic.build_results(pilot)
    geometry = data["rows"][0]["represented_factor"]
    geometry[field] = (
        geometry["raw_columns"] + 1 if field == "retained_columns" else math.nan
    )

    with pytest.raises(ValueError):
        basis_extremes(data)


def test_native_screen_uses_the_closed_error_band(pilot: Path) -> None:
    """The native test is independent of the represented identity Gram."""
    data = diagnostic.build_results(pilot)
    native = data["rows"][0]["native_screen"]
    limit = 1e-4
    native.update(status="resolved", max_entry_error=limit, eta_action=1 + limit)

    assert basis_extremes(data)["native_min"] == limit
    native["max_entry_error"] = math.nextafter(limit, math.inf)
    with pytest.raises(ValueError):
        basis_extremes(data)

    native.update(status="nonorthogonal_basis", max_entry_error=limit, eta_action=None)
    with pytest.raises(ValueError):
        basis_extremes(data)


@pytest.mark.parametrize("eta", [None, -0.1, 1.01])
def test_resolved_screen_requires_a_physical_fraction(pilot: Path, eta: float | None) -> None:
    """A passing screen must carry a resolved, unclipped action fraction."""
    data = diagnostic.build_results(pilot)
    native = data["rows"][0]["native_screen"]
    native.update(status="resolved", max_entry_error=0, eta_action=eta)

    with pytest.raises(ValueError):
        basis_extremes(data)


@pytest.mark.parametrize(("field", "value"), [
    ("gram_condition", 2.0), ("gram_spectral_error", 0.75),
    ("gram_max_entry_error", 0.1), ("gram_max_entry_error", 4.0),
])
def test_gram_metrics_must_agree_with_the_spectrum(pilot: Path, field: str, value: float) -> None:
    """Finite diagnostics can still contradict the extremal eigenvalues."""

    data = diagnostic.build_results(pilot)
    basis = factors()
    basis["transform"] = torch.diag(torch.tensor([0.5, 2.0]))
    gram = diagnostic.analyze_subspace(basis)

    data["rows"][0]["represented_factor"] = gram
    assert basis_extremes(data)["condition_max"] == pytest.approx((2 / 0.5) ** 2)
    gram[field] = value
    with pytest.raises(ValueError):
        basis_extremes(data)


def test_scalar_summary_rejects_missing_draw(pilot: Path) -> None:
    """Scalar summaries require both constructions at each state."""
    data = diagnostic.build_results(pilot)
    data["rows"].pop()
    with pytest.raises(ValueError):
        basis_extremes(data)
