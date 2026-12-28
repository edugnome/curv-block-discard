"""Compare paired model readings with dense calculations on CPU."""

import numpy as np
import pytest
import torch

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import build_control
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments.direction import measure
from off_block_hessian.experiments.direction import sensitivity_factors as factors


def example() -> tuple:
    """Use overlapping columns and an indefinite ambient Hessian."""
    cols = torch.tensor([[1.0, 0.25, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    d = torch.tensor([1.0, 2.0, -3.0, 1.0])
    h = torch.diag(torch.tensor([-3.0, 2.0, 4.0, 1.0]))
    values, v = torch.linalg.eigh(cols.T @ h @ cols)

    blocks = ((slice(0, 2), cols[:2, :1]), (slice(0, 4), cols[:, 1:]))
    space = OverlaySubspace((), blocks, torch.eye(3), 4, values, v)
    s = torch.tensor([0.1, 0.3, 1.0])
    projections = dict(full=s, rest=s.flip(0), off=s - s.flip(0))

    inverse = (v * (1 + values.abs()).reciprocal()) @ v.T
    vectors = {k: -cols @ (inverse @ p) for k, p in projections.items()}
    vectors["ctrl_U"], info = build_control(space, d, vectors["full"], vectors["rest"])

    base = dict(model=float(d @ h @ d / 2), norm=float(d.norm()))
    a = dict(scales=measure.scales(d, vectors), control=info, models={"base": base})
    obj = dict(subspace=cd._subspace_payload(space), projections=projections)
    return d, h, cols, a, dict(obj, deltas=vectors)


def test_sparse_reconstruction_preserves_the_signed_form() -> None:
    """Verify that control whitening preserves the native quadratic and its penalty."""
    d, h, u, a, obj = example()
    reduced = factors.extract(obj, a, d)
    scores, _ = factors.model_changes(reduced, a["models"])

    gram = u.double().T @ u.double()
    np.testing.assert_allclose(reduced["G"], gram.numpy())
    np.testing.assert_allclose(reduced["H"], (u.T @ h @ u).numpy(), atol=1e-6)

    for arm, x in reduced["x"].items():
        c = obj["deltas"][arm].double()
        coords = torch.tensor(x, dtype=torch.float64)
        torch.testing.assert_close(u.double() @ coords, c)

        linear = obj["projections"]["full"].double() @ coords
        m = linear + 0.5 * c @ (h.double() @ c + c)
        q = m - (d.double() @ c + 0.5 * c @ c)
        assert scores[arm] == pytest.approx((float(m), float(q)), abs=1e-6)


def test_projection_and_stored_control_are_checked() -> None:
    """Changing a projected residual or the recorded control invalidates the solve."""
    d, _, _, a, obj = example()
    obj["projections"]["full"].neg_()
    with pytest.raises(ValueError):
        factors.extract(obj, a, d)

    obj["projections"]["full"].neg_()
    a["control"]["control_coeff"][0] += 1
    with pytest.raises(ValueError):
        factors.extract(obj, a, d)


def test_extra_products_share_the_graph_and_both_scores() -> None:
    """Each of the four additional displacements needs just one Hessian product."""
    from off_block_hessian.hessian.param_space import ParamCurvature

    d, h, _, a, obj = example()
    g = torch.arange(len(d)).float()
    calls = []

    def hvp(w: torch.Tensor) -> torch.Tensor:
        """Retain the actual arguments to distinguish the two draws."""
        calls.append(w)
        return h @ w

    cur = ParamCurvature(loss=0.0, hvp=hvp, flat_grad=g, coupling=dict)
    old = obj["deltas"]
    paired = measure.PairedDraw(old, a["scales"])
    own = {"ctrl_U": -old["ctrl_U"]}
    extra = measure.extra_forms(cur, d, own, paired)

    endpoints = [d + own["ctrl_U"], d + old["ctrl_U"], d + old["full"]]
    endpoints.append(d + old["rest"] * a["scales"]["rest_F"])
    torch.testing.assert_close(calls, endpoints)
    readings = [extra["control_model"], *extra["P_direct"].values()]

    for w, row in zip(endpoints, readings, strict=True):
        q = float(g @ w + 0.5 * w @ h @ w)
        assert row["undamped"] == pytest.approx(q)
        assert row["model"] == pytest.approx(q + 0.5 * float(w @ w))


def test_mass_and_sensitivity_cannot_be_combined() -> None:
    """Require the primary probe streams for mass ranking and reject a sensitivity draw."""
    paired = measure.PairedDraw({}, {})
    with pytest.raises(ValueError):
        measure.construct({}, torch.device("cpu"), 1, pair_rule="mass", paired=paired)
