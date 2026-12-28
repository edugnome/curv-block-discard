"""Rebuild eigenbasis corrections and compare them with direct model readings."""

from unittest.mock import Mock

import pytest
import torch

from off_block_hessian.corrections.subspace import build_control
from off_block_hessian.experiments import reduce_checkpoint
from off_block_hessian.experiments.direction import measure
from off_block_hessian.records.checkpoints import Checkpoint


def test_signed_modes_and_transverse_control():
    """Use a negative mode, a positive mode and different transverse signs."""
    vals = torch.tensor([-3.0, 1.0])
    column = dict(start=0, stop=2, values=torch.eye(2))
    space = dict(eigenvalues=vals, eigenvectors=torch.eye(2), columns=[column])
    space.update(dim=2, pairs=[["u", "v"]], transform=torch.eye(2))

    projections = dict(full=torch.tensor([4.0, -6.0]), rest=torch.tensor([-4.0, 2.0]))
    projections["off"] = projections["full"] - projections["rest"]
    d0 = torch.tensor([2.0, 0.0])
    corrections = reduce_checkpoint.solve_projections(space, projections, d0)

    for name, value in projections.items():
        expected = -value / (vals.abs() + 1)
        torch.testing.assert_close(corrections[name], expected)
    torch.testing.assert_close(corrections["ctrl_U"], torch.tensor([-1.0, -3.0]))


def test_missing_residual_is_not_silently_substituted():
    """Require the full set of residual projections to solve the individual components."""
    with pytest.raises(ValueError):
        reduce_checkpoint.solve_projections({}, {"full": torch.ones(3)}, torch.ones(3))


def _space() -> dict:
    """Use a Hadamard eigenbasis with a unit absolute spectrum."""
    block = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    vectors = torch.kron(block, block) / 2
    values = torch.tensor([-1.0, -1.0, 1.0, 1.0])
    column = dict(start=0, stop=4, values=torch.eye(4))

    space = dict(eigenvalues=values, eigenvectors=vectors, columns=[column])
    return dict(space, dim=4, pairs=[["u", "v"]], transform=torch.eye(4))


def _reading(w: torch.Tensor, m: float) -> dict:
    """Give each direct reading the penalty of its own displacement."""
    return dict(model=m, undamped=m - float(w @ w) / 2, norm=float(w.norm()))


def _checkpoint(draw: str, *, singleton: bool = False) -> Mock:
    """Supply one set of factors and distinct control readings on the paired graph."""
    d, e2, e3, _ = torch.eye(4)
    full = d.clone() if singleton else d + e2
    rest = d - 0.5 * e3
    ds = dict(full=full, rest=rest, off=full - rest)

    projections = {arm: -2 * v for arm, v in ds.items()}
    space = _space()
    basis = measure.to_space(space, torch.device("cpu"))
    ds["ctrl_U"], control = build_control(basis, d, full, rest)

    key = dict(seed=7, step=3, capture_sha256="a" * 64)
    rule = "mass" if draw == "M" else "coupling"
    streams = "sensitivity" if draw == "S" else "primary"
    factors = dict(key, subspace=space, projections=projections, deltas=ds)
    factors.update(pair_rule=rule, drawset=streams)

    coverage = dict(denominator=float(projections["off"].square().sum()), resolution_norm=0.0)
    models = dict(base=_reading(d, 1.5), full=_reading(d + full, -1.5))
    a = dict(key, geometry=dict(pair_rule=rule, coverage=coverage), models=models)
    a.update(scales=measure.scales(d, ds), control=control)
    observations = {draw: {"a": a}}

    if draw != "M":
        s = observations.setdefault("S", {"a": {"models": {"base": _reading(d, 2.5)}}})["a"]
        w = d + ds["ctrl_U"]
        s["control_model"] = _reading(w, 3.5)
        s["P_direct"] = dict(ctrl_U=_reading(w, -0.5), full=_reading(d + full, 4.0))

    checkpoint = Mock(spec=Checkpoint, observations=observations)
    checkpoint.state.return_value = {"d0": d}
    checkpoint.factors.side_effect = {draw: factors}.__getitem__
    return checkpoint


def _control_reading(checkpoint: Mock, draw: str) -> dict:
    """Select the measured control from the paired observations."""
    s = checkpoint.observations["S"]["a"]
    return s["P_direct"]["ctrl_U"] if draw == "P" else s["control_model"]


@pytest.mark.parametrize("draw", ["P", "S"])
def test_control_errors_use_the_paired_reading_and_own_base(draw):
    """Compare the control with its direct product and use the original gated reading for full."""
    checkpoint = _checkpoint(draw)
    models = checkpoint.observations[draw]["a"]["models"]
    direct = _control_reading(checkpoint, draw)

    result = reduce_checkpoint.reconstruct(checkpoint, draw)
    for arm, ref in (("ctrl_U", direct), ("full", models["full"])):
        m, q = result["scores"][arm]
        dm = ref["model"] - models["base"]["model"]
        dq = ref["undamped"] - models["base"]["undamped"]

        assert result["errors"][arm] == pytest.approx((m - dm, q - dq))

    source = checkpoint.observations
    for field in result["control_model_source"].split("."):
        source = source[field]
    assert source == direct
    assert "ctrl_U" not in models


@pytest.mark.parametrize("draw", ["P", "S"])
def test_control_reading_must_measure_the_actual_displacement(draw):
    """Reject a consistent penalty if it describes the wrong displacement length."""
    checkpoint = _checkpoint(draw)
    direct = _control_reading(checkpoint, draw)
    direct.update(_reading(checkpoint.state()["d0"], 1.0))

    with pytest.raises(ValueError):
        reduce_checkpoint.reconstruct(checkpoint, draw)


@pytest.mark.parametrize("singleton", [False, True])
def test_mass_scores_without_a_direct_control_reading(singleton):
    """Report the mass control score and omit its error even when it ties full."""
    result = reduce_checkpoint.reconstruct(_checkpoint("M", singleton=singleton), "M")
    assert "ctrl_U" in result["scores"] and "ctrl_U" not in result["errors"]
    assert result["control_model_source"] is None

    if singleton:
        assert result["scores"]["ctrl_U"] == result["scores"]["full"]
        assert result["system"]["checks"]["control"] == 0.0


@pytest.mark.parametrize("draw", ["P", "S"])
def test_registered_draws_reject_singleton_controls(draw):
    """Only mass ranking permits a singleton feasible set."""
    with pytest.raises(ValueError):
        reduce_checkpoint.reconstruct(_checkpoint(draw, singleton=True), draw)


@pytest.mark.parametrize("singleton", [False, True])
def test_recorded_status_must_describe_the_recomputed_control(singleton):
    """A different recorded status invalidates either type of mass control."""
    checkpoint = _checkpoint("M", singleton=singleton)
    control = checkpoint.observations["M"]["a"]["control"]
    control["status"] = "ok" if singleton else "single_feasible_vector"

    with pytest.raises(ValueError):
        reduce_checkpoint.reconstruct(checkpoint, "M")


def test_singleton_requires_exact_equality_in_parameter_space():
    """Even a transverse perturbation below the usual lift tolerance breaks a tie."""
    checkpoint = _checkpoint("M", singleton=True)
    checkpoint.factors("M")["deltas"]["ctrl_U"][3] += 1e-7
    with pytest.raises(ValueError):
        reduce_checkpoint.reconstruct(checkpoint, "M")
