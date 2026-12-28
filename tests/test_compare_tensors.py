"""Exercise numerical checkpoint comparisons using tiny synthetic CPU tensors."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from off_block_hessian.analysis import tensor_differences as diff
from off_block_hessian.analysis.directions import BATCHES, GATED, MEASURES
from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.experiments import compare_tensors
from off_block_hessian.experiments.capture import PHASE, TRAJECTORY

# isort: split

from off_block_hessian.records.checkpoints import Checkpoint
from off_block_hessian.records.integrity import checksum
from off_block_hessian.records.pack_checkpoint import pack


def _batch(index: int) -> dict:
    """Use distinct examples on each of the five batches."""
    ids = [2 * index, 2 * index + 1]
    sources = [f"{i:064x}" for i in ids]
    return dict(ids=ids, file_sha256=sources, x=torch.tensor([[1.0], [-1.0]]) + index, y=torch.tensor([1, 0]))


def _state(model: str) -> dict:
    """Place an integer buffer between two parameters in the model dictionary."""
    weights = dict(w=torch.tensor([3.0, 0.0]), counter=torch.tensor(5), b=torch.tensor([4.0]))
    params = [dict(name=k, shape=list(weights[k].shape), dtype="torch.float32") for k in ("w", "b")]
    layout = [dict(group="features", start=0, stop=3, parameters=params)]

    identity = dict(seed=18, step=42, phase=PHASE, trajectory=TRAJECTORY)
    identity.update(config=dict(model=model, dataset="stanford_cars"))
    state = dict(identity, layout=layout, modes={"": True}, state_dict=weights)
    return dict(state, g0=torch.zeros(3), d0=torch.ones(3), loss0=1.0, **_batch(0))


def _factors() -> dict:
    """Represent a two-dimensional signed form and residuals in three parameters."""
    columns = [dict(start=0, stop=2, values=torch.eye(2))]
    space = dict(dim=3, columns=columns, transform=torch.eye(2), pairs=[("a", "b")])
    space.update(eigenvalues=torch.tensor([-2.0, 1.0]), eigenvectors=torch.eye(2))

    full = torch.tensor([1.0, -2.0, 0.0])
    ds = dict(full=full, rest=full / 4, off=3 * full / 4, ctrl_U=-full)
    projections = {k: -ds[k][:2] * torch.tensor([3, 2]) for k in ("full", "rest", "off")}
    return dict(subspace=space, deltas=ds, projections=projections)


def _save(root: Path, name: str, data: dict) -> dict:
    """Record each file's own digest with a deliberately unusable historical name."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return dict(bytes=path.stat().st_size, sha256=checksum(path), name="../unused.pt")


def _save_state(root: Path, state: dict, batches: dict, factors: dict) -> None:
    """Write local receipts binding all constructions to this version of the state."""
    capture = _save(root, "state.pt", state)["sha256"]
    manifest = {k: state[k] for k in ("seed", "step", "phase", "config")}
    (root / "manifest.json").write_text(json.dumps(dict(manifest, sha256=capture)))

    entries = {k: _save(root, f"batches/{k}.pt", v) for k, v in batches.items()}
    identity = dict(seed=state["seed"], step=state["step"], capture_sha256=capture)
    observations = {}
    for i, (draw, values) in enumerate(factors.items()):
        stream = "sensitivity" if draw == "S" else "primary"

        rule = "mass" if draw == "M" else "coupling"
        data = dict(values, **identity, drawset=stream, pair_rule=rule)
        receipt = _save(root, f"corrections/{draw}.pt", data)
        sub = values["subspace"]
        geometry = dict(drawset=stream, pair_rule=rule, selected_pairs=sub["pairs"], seeds={"basis": i})

        geometry["coupling"] = [dict(pair=["a", k], value=v) for k, v in (("b", 0.75), ("c", 0.25))]
        geometry["correction_norms"] = {k: float(v.norm()) for k, v in data["deltas"].items()}

        reads = {k: [dict.fromkeys(MEASURES, 1.0 + i + j)] for j, k in enumerate(BATCHES)}
        a = dict(identity, phase="A", reads=reads.pop("A"), geometry=geometry, factors=receipt)
        a.update(spectrum=sub["eigenvalues"].tolist(), gates={}, control={})

        a["models"] = {k: {"norm": 2.0} for k in ("base", *GATED)}
        a["scales"] = dict(base_scaled=1.5, full_B=0.25, rest_F=4.0)

        observations[draw] = {"a": a}
        if draw != "M":
            observations[draw]["b"] = dict(identity, phase="B", reads=reads, batches=entries)
    (root / "observations.json").write_text(json.dumps(observations))


def _example(tmp_path: Path, model: str = "resnet18") -> tuple:
    """Keep a reference immutable while the numerical inputs are changed."""
    root, archive = tmp_path / "regenerated", tmp_path / "original.zip"
    state = _state(model)
    batches = {b: _batch(i) for i, b in enumerate(BATCHES[1:], 1)}

    draws = "PS" if model == "resnet50" else "PSM"
    factors = {draw: _factors() for draw in draws}
    _save_state(root, state, batches, factors)
    pack(root, archive)
    return Checkpoint.open(archive), root, state, batches, factors


def test_equal_values_in_different_serialisations(tmp_path):
    """Use each input's own hash and align the same tensors despite a new storage order."""
    ref, root, state, batches, factors = _example(tmp_path)
    state["state_dict"] = dict(reversed(list(state["state_dict"].items())))
    _save_state(root, state, batches, factors)
    assert checksum(root / "state.pt") != ref.manifest["sha256"]

    report = compare_tensors.compare(ref, root)
    for group in report["state"].values():
        assert group["values"] == group["exact_values"]
        assert group["max_absolute_error"] == 0


def test_group_errors_and_recorded_losses(tmp_path):
    """Measure value changes across files with independent serialisation and receipts."""
    ref, root, state, batches, factors = _example(tmp_path)
    state["state_dict"]["w"][1] = -12.0
    state["state_dict"]["counter"] += 2
    state["g0"][1] = 4.0

    state["d0"] *= -1
    state["x"][0] += 1
    batches["B3"]["x"][1] -= 3
    factors["M"]["deltas"]["ctrl_U"] *= 2
    _save_state(root, state, batches, factors)

    path = root / "observations.json"
    records = json.loads(path.read_text())
    pairs = records["P"]["a"]["geometry"]["coupling"]
    pairs.reverse()
    pairs[0]["value"] += 0.125

    records["P"]["b"]["reads"]["B4"][0]["off"] += 0.125
    records["S"]["a"]["models"]["full_B"]["norm"] += 1
    path.write_text(json.dumps(records))

    report = compare_tensors.compare(ref, root)
    measured = report["state"]
    weights = measured["weights"]
    assert weights["exact_values"] == weights["values"] - 1
    assert weights["reference_l2"] == 5 and weights["regenerated_l2"] == 13

    assert weights["relative_l2_error"] == pytest.approx(12 / 5)
    assert measured["buffers"]["max_absolute_error"] == 2
    assert measured["g0"]["relative_l2_error"] is None
    assert measured["g0"]["l2_error"] == 4
    assert measured["d0"]["relative_l2_error"] == pytest.approx(2)

    assert report["batches"]["A"]["x"]["max_absolute_error"] == 1
    assert report["batches"]["B3"]["x"]["l2_error"] == 3
    draws = report["draws"]
    assert draws["M"]["deltas"]["ctrl_U"]["relative_l2_error"] == pytest.approx(1)
    assert draws["S"]["displacement_norms"]["max_absolute_error"] == 1

    assert draws["M"]["correction_norms"]["max_absolute_error"] == pytest.approx(5**0.5)
    assert draws["P"]["coupling"]["max_absolute_error"] == 0.125

    ce = draws["P"]["cross_entropy"]["B4"]
    assert ce["max_absolute_error"] == 0.125
    assert ce["exact_values"] == len(MEASURES) - 1
    assert draws["S"]["cross_entropy"]["B4"]["max_absolute_error"] == 0


def _map_errors(a: OverlaySubspace, b: OverlaySubspace) -> dict:
    """Isolate the two represented maps by setting all residuals to zero."""
    base = a.transform.new_zeros(a.dim)
    names = ("full", "rest", "off")
    deltas = dict.fromkeys((*names, "ctrl_U"), base)

    def factors(space: OverlaySubspace) -> dict:
        """Use the retained dimension of each projection."""
        projections = dict.fromkeys(names, torch.zeros_like(space.eigenvalues))
        return dict(deltas=deltas, projections=projections)

    return diff.corrections(factors(a), factors(b), a, b, base)["frobenius_error"]


@pytest.mark.parametrize("small", (3e-5, 1e-4))
def test_small_signed_change_beside_large_curvature(small):
    """Swap two opposite curvatures to change the signed map while preserving its spectrum."""
    eye = torch.eye(3, dtype=torch.float64)
    spectrum = eye.new_tensor([-small, small, 1e4])
    a = OverlaySubspace((("a", "b"),), ((slice(0, 3), eye),), eye, 3, spectrum, eye)

    b = replace(a, eigenvectors=eye[:, [1, 0, 2]])
    errors = _map_errors(a, b)
    assert errors["basis_map"] == 0
    assert errors["signed_map"] == pytest.approx(2 * math.sqrt(2) * small, rel=1e-12)


@pytest.mark.parametrize("shift", (0.0, 1e-9))
def test_small_change_in_overlapping_sparse_columns(shift):
    """Retain a tiny transverse component far from the shared leading entry."""
    column = torch.zeros(300_001, 1, dtype=torch.float64)
    column[0] = 1
    rows = slice(5, len(column) + 5)

    transform = column.new_tensor([[0.5], [0.5]])
    columns = ((rows, column), (rows, column))
    spectrum = column.new_tensor([-1e4])
    a = OverlaySubspace((("a", "b"),), columns, transform, rows.stop, spectrum, column[:1])

    shifted = column.clone()
    shifted[-1] = 2 * shift
    b = replace(a, columns=((rows, column), (rows, shifted)))
    errors = _map_errors(a, b)

    distance = math.hypot(math.sqrt(2) * shift, shift**2)
    assert errors["basis_map"] == pytest.approx(distance, rel=1e-9, abs=0)
    assert errors["signed_map"] == pytest.approx(1e4 * distance, rel=1e-9, abs=0)


def test_ordered_probe_layout():
    """Check order and shape in the recorded probe requests even when their seeds match."""
    layout = [dict(pair=["a", k], device="cpu", width=8, count=4, batch=2) for k in ("b", "c")]
    models = {k: {"norm": 1.0} for k in ("base", *GATED)}
    scales = dict(base_scaled=1.0, full_B=1.0, rest_F=1.0)

    def record(requests: list[dict] | None = None) -> dict:
        """Include a request plan only for records that retained one."""
        geometry: dict = dict(seeds={"basis": 42})
        if requests is not None:
            geometry["probe_layout"] = requests

        return dict(geometry=geometry, models=models, scales=scales)

    a = record(layout)
    reshaped = [dict(layout[0], batch=1), layout[1]]
    assert diff.readings(a, record(list(layout)))["probe_layout"]["exact"] is True
    assert diff.readings(a, record(layout[::-1]))["probe_layout"]["exact"] is False
    assert diff.readings(a, record(reshaped))["probe_layout"]["exact"] is False

    assert diff.readings(a, record())["probe_layout"]["exact"] is None
    assert diff.readings(record(), a)["probe_layout"]["exact"] is None
    assert diff.readings(record(), record())["probe_layout"]["exact"] is None


def test_rotated_basis_and_signed_spectrum(tmp_path):
    """Check that a basis rotation preserves the lifted corrections and signed operator."""
    ref, root, state, batches, factors = _example(tmp_path)
    rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    p = factors["P"]
    p["subspace"].update(transform=rotation, eigenvectors=rotation.T)

    p["projections"] = {k: rotation.T @ v for k, v in p["projections"].items()}
    factors["S"]["subspace"]["eigenvalues"][0] = -3.0

    factors["M"]["subspace"]["pairs"] = [("a", "c")]
    factors["M"]["subspace"]["columns"][0].update(start=1, stop=3)
    _save_state(root, state, batches, factors)

    draws = compare_tensors.compare(ref, root)["draws"]
    assert draws["P"]["lifted_projections"]["full"]["l2_error"] == 0
    assert draws["P"]["frobenius_error"]["signed_map"] == 0
    assert draws["S"]["frobenius_error"]["signed_map"] == 1
    assert draws["S"]["spectrum"]["max_absolute_error"] == 1

    assert not draws["M"]["pairs"]["exact"]
    assert draws["M"]["pairs"]["shared"] == 0
    assert draws["M"]["frobenius_error"]["basis_map"] == pytest.approx(2**0.5)
    assert draws["M"]["frobenius_error"]["signed_map"] == pytest.approx(14**0.5)
    assert draws["M"]["lifted_projections"]["full"]["l2_error"] == pytest.approx(74**0.5)


def test_rank_change_does_not_truncate_spectrum(tmp_path):
    """Leave pointwise spectral errors undefined but compare ambient lifted maps."""
    ref, root, state, batches, factors = _example(tmp_path)
    s = factors["S"]
    s["subspace"].update(transform=torch.eye(2)[:, :1], eigenvectors=torch.eye(1))
    s["subspace"]["eigenvalues"] = torch.tensor([-2.0])

    s["projections"] = {k: v[:1] for k, v in s["projections"].items()}
    _save_state(root, state, batches, factors)
    result = compare_tensors.compare(ref, root)["draws"]["S"]
    assert not result["spectrum"]["comparable"]
    assert result["frobenius_error"]["basis_map"] == 1

    output = tmp_path / "partial.json"
    with pytest.raises(ValueError):
        compare_tensors.main([str(ref.path), str(root), "--output", str(output)])
    published = json.loads(output.read_text())
    assert not published["draws"]["S"]["spectrum"]["comparable"]


@pytest.mark.parametrize("issue", ("layout", "missing", "shape", "nan", "ids", "labels", "projection"))
def test_incompatible_inputs_are_not_numerical_matches(tmp_path, issue):
    """Reject non-comparable inputs even when the new receipts are internally bound."""
    ref, root, state, batches, factors = _example(tmp_path)
    if issue == "layout":
        state["layout"][0]["parameters"].reverse()

    elif issue == "missing":
        del state["state_dict"]["counter"]
    elif issue == "shape":
        state["g0"] = state["g0"].unsqueeze(0)

    elif issue == "nan":
        factors["P"]["deltas"]["off"][0] = float("nan")
    elif issue == "ids":
        batches["B2"]["ids"].reverse()

    elif issue == "labels":
        state["y"] = state["y"].flip(0)
    else:
        del factors["S"]["projections"]["rest"]

    _save_state(root, state, batches, factors)
    with pytest.raises(ValueError):
        compare_tensors.compare(ref, root)


def test_bad_receipts_and_missing_ce_do_not_publish(tmp_path):
    """Withhold the report if inputs are stale, misidentified or missing a trial."""
    ref, root, state, batches, factors = _example(tmp_path)
    output = tmp_path / "report.json"
    args = [str(ref.path), str(root), "--output", str(output)]

    path = root / "observations.json"
    records = json.loads(path.read_text())
    del records["S"]["b"]["reads"]["B2"][0]["rest_F"]
    path.write_text(json.dumps(records))

    with pytest.raises(ValueError):
        compare_tensors.main(args)

    _save_state(root, state, batches, factors)
    (root / "batches/B4.pt").write_bytes((root / "batches/B1.pt").read_bytes())
    with pytest.raises(ValueError):
        compare_tensors.main(args)

    state["step"] += 1
    _save_state(root, state, batches, factors)
    with pytest.raises(ValueError):
        compare_tensors.main(args)
    assert not output.exists()


def test_cli_two_draws_and_exclusive_output(tmp_path, capsys):
    """Produce the same numerical report on stdout and disk for a two-draw state."""
    ref, root, *_ = _example(tmp_path, model="resnet50")
    args = [str(ref.path), str(root)]
    compare_tensors.main(args)
    stdout = json.loads(capsys.readouterr().out)

    output = tmp_path / "report.json"
    compare_tensors.main([*args, "--output", str(output)])
    assert json.loads(output.read_text()) == stdout
    assert stdout["draws"]["S"]["deltas"]["off"]["l2_error"] == 0

    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        compare_tensors.main([*args, "--output", str(output)])
    assert output.read_bytes() == original
