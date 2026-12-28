"""Check fixed-radius trials against dense signed quadratics and QR whitening."""

import pytest
import torch

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import Reduced
from off_block_hessian.experiments import basis_replay as replay
from off_block_hessian.hessian.param_space import ParamCurvature


def test_unequal_norms_use_their_own_reference_scale():
    """The native length pair stays fixed when the comparison map changes."""
    norms = dict(full=1.5, rest=3.0, off=0.5)
    reference = dict(full=4.0, rest=2.0, off=1.0)
    trials = list(replay.schedule(norms, reference))

    for arm, name, scale, target in trials:
        if name == "unit":
            assert scale == 1 and target == norms[arm]
            continue

        lengths = reference if name.startswith("original_") else norms
        lo, hi = sorted((lengths["full"], lengths["rest"]))
        expected = (lo / 2, lo, (lo + hi) / 2, hi)
        assert target in expected and target == scale * norms[arm]


def test_nonsquare_basis_preserves_projection_sign():
    """The reduced inverse acts on projected residuals with a minus sign."""
    raw = torch.arange(8, dtype=torch.float64).reshape(4, 2)
    transform = torch.tensor([[2.0], [-1.0]], dtype=torch.float64)
    inverse = torch.tensor([[0.5]], dtype=torch.float64)
    residual = torch.arange(4, dtype=torch.float64)

    mapping = Reduced(((slice(0, 4), raw),), 4, transform, inverse)
    basis = raw @ transform
    expected = -basis @ inverse @ basis.T @ residual
    torch.testing.assert_close(replay.correction(mapping, residual), expected.float())


def _problem():
    """Construct an indefinite loss, its exact block split and a skewed basis."""
    generator = torch.Generator().manual_seed(7)
    matrix = torch.randn(6, 6, generator=generator)
    h = (matrix + matrix.T) / 2
    step, grad = torch.randn(2, 6, generator=generator)

    u = torch.randn(6, 3, generator=generator) / 2
    values, vectors = torch.linalg.eigh(u.T @ h @ u)
    assert values.min() < 0 < values.max()
    columns = ((slice(0, len(step)), u),)
    space = OverlaySubspace((), columns, torch.eye(3), len(step), values, vectors)

    rest = grad + h.diagonal() * step + step
    off = (h - h.diag().diag()) @ step
    split = dict(full=grad + h @ step + step, rest=rest, off=off)
    split["hvp_residual_resolution"] = 0.0

    def objective(x):
        """Evaluate the undamped loss independently of the model score."""
        return float(grad @ x + 0.5 * (x @ h @ x))

    cur = ParamCurvature(objective(torch.zeros_like(step)), grad, h.__matmul__, dict)
    base = dict(norm=float(step.norm()), loss=objective(step))
    base["model"] = base["loss"] + float(step @ step) / 2
    return replay.Evaluation(cur, objective, base, step, _protocol()), space, split


def _protocol():
    """Resolve FP32 rounding while checking the FP64 maps more tightly."""
    tol = dict(loss_band=1e-4, near_zero_ratio=1e-3, length_rel=1e-5)
    tol.update(grad_rel=1e-4, hvp_rel=1e-3, abs=1e-6, native_screen=1e-4)
    tol.update(orthogonal_gram=1e-9, map_match=1e-8)
    return dict(repeats=3, tolerances=tol)


def _dense_vectors(space, split):
    """Apply native factors, their dense FP64 operator and a QR change of basis."""
    u = space.columns[0][1]
    v, lam = space.eigenvectors, space.eigenvalues
    native = {}

    for arm in ("full", "rest", "off"):
        projection = v.T @ (u.T @ split[arm])
        native[arm] = -u @ (v @ ((lam.abs() + 1).reciprocal() * projection))

    u, v, lam = u.double(), v.double(), lam.double()
    stored = u @ v @ torch.diag(1 / (lam.abs() + 1)) @ v.T @ u.T
    q, r = torch.linalg.qr(u)
    factors = torch.linalg.solve(r.T, v)
    vals, vecs = torch.linalg.eigh(factors @ torch.diag(lam) @ factors.T)

    white = q @ vecs @ torch.diag(1 / (vals.abs() + 1)) @ vecs.T @ q.T
    norm = torch.linalg.matrix_norm
    relative = float(norm(white - stored, ord=2) / norm(stored, ord=2))

    maps = {"F32": native}
    for name, op in (("S64", stored), ("Q64", white)):
        maps[name] = {k: -(op @ split[k].double()).float() for k in native}
    return maps, relative


def _reference(context, vectors):
    """Derive pilot anchors directly from the objective and damped quadratic."""
    base = context.base
    norms = {arm: float(v.norm()) for arm, v in vectors.items()}
    lower = min(norms["full"], norms["rest"])
    arms: dict[str, dict] = {}

    for arm, v in vectors.items():
        scales = {"alpha_6": 1.0}
        if arm != "off":
            scales["matched_full__rest"] = lower / norms[arm]
        arms[arm] = {}

        for label, alpha in scales.items():
            x = context.step + alpha * v
            loss = context.loss_at(x)
            model = loss + float(x @ x) / 2
            tests = dict(ratio=float(x.norm()) <= 2 * base["norm"])

            tests.update(model=model <= base["model"], loss=loss <= base["loss"])
            reason = next((k for k, ok in tests.items() if not ok), None)
            tests.update(accepted=reason is None, rejected_by=reason)
            row = dict(loss=loss, model=dict(damped=model), gates=tests)
            arms[arm][label] = dict(row, raw_delta_loss=loss - base["loss"])

    baseline = dict(d0=[base["loss"]], model_d0=base["model"], norm_d0=base["norm"])
    measurements = dict(arms=arms, baselines=baseline)
    return dict(correction_norms=norms, measurements=measurements)


def test_signed_trials_against_dense_qr():
    """Check all three solves, native casts and consecutive vector changes."""
    context, space, split = _problem()
    vectors, difference = _dense_vectors(space, split)
    source = _reference(context, vectors["F32"])
    u = space.columns[0][1]

    error = float((u.T @ u - torch.eye(u.shape[1])).abs().max())
    screen = dict(status="nonorthogonal_basis", max_entry_error=error)
    source["coverage"] = dict(status=screen["status"])
    factor = dict(retained_columns=u.shape[1], map_relative_difference=difference)
    geometry = dict(native_screen=screen, represented_factor=factor)

    hd = context.curvature.hvp(context.step)
    draw = replay.Draw(space, source, geometry)
    result = replay._representations(context, draw, split, hd)
    assert result["geometry"]["relative_map_difference"] == pytest.approx(difference)

    previous = vectors["F32"]
    for name, arms in vectors.items():
        recorded = result["maps"][name]
        _check_trials(context, recorded, arms, vectors["F32"])

        if name == "F32":
            continue
        changes = recorded["relative_change_from_prior"]

        for arm, value in arms.items():
            change = (value - previous[arm]).double().norm()
            relative = float(change / previous[arm].double().norm())
            assert changes[arm] == pytest.approx(relative)

        residual = arms["full"] - arms["rest"] - arms["off"]
        total = sum(float(v.double().norm()) for v in arms.values())
        expected = float(residual.double().norm()) / total
        assert recorded["additivity"] == pytest.approx(expected)
        previous = arms


def _check_trials(context, recorded, vectors, native):
    """Reconstruct all common radii and both arms' endpoints from dense vectors."""
    rows = recorded["data"]
    labels = ("half_lower", "lower", "middle", "upper")
    for arm, v in vectors.items():
        assert rows["unit"][arm]["loss"] == context.loss_at(context.step + v)

    for prefix, ref in (("", vectors), ("original_", native)):
        lo, hi = sorted(float(ref[k].norm()) for k in ("full", "rest"))
        radii = (lo / 2, lo, (lo + hi) / 2, hi)

        for label, radius in zip(labels, radii, strict=True):
            for k in ("full", "rest"):
                row = rows[prefix + label][k]
                scale = radius / float(vectors[k].norm())

                step = context.step + vectors[k] * scale
                assert row["target"] == radius and row["scale"] == scale
                assert row["loss"] == context.loss_at(step)
                assert row["norm"] == float(step.norm())
                assert row["correction_norm"] == float((step - context.step).norm())


def _native_trials():
    """Generate pilot measurements and the distinct, ordered native anchor steps."""
    context, space, split = _problem()
    vectors = _dense_vectors(space, split)[0]["F32"]
    source = _reference(context, vectors)
    norms = source["correction_norms"]

    shorter, longer = sorted(("full", "rest"), key=norms.get)
    anchors = [context.step + v for v in vectors.values()]
    anchors.append(context.step + vectors[longer] * (norms[shorter] / norms[longer]))
    return context, vectors, norms, source["measurements"], anchors


def test_native_anchors_precede_new_radii():
    """Smoke repeats distinct anchors in reverse, then starts a fresh trial cache."""
    context, vectors, norms, original, anchors = _native_trials()
    context.smoke = True
    objective = context.loss_at
    seen = []

    def observe(x):
        """Log each actual loss evaluation, counting shared endpoints by evaluation."""
        seen.append(x)
        return objective(x)

    context.loss_at = observe
    trials = context.trials(vectors, norms, original)
    repeated = [v for v in anchors for _ in range(context.protocol["repeats"])]
    first = repeated + anchors[::-1]
    torch.testing.assert_close(seen[: len(first)], first)

    shorter = min(("full", "rest"), key=norms.get)
    reused = context.step + vectors[shorter]
    assert any(torch.equal(v, reused) for v in seen[len(first) :])
    reads = trials["evaluations"] * context.protocol["repeats"]
    assert len(seen) == reads + len(anchors)


@pytest.mark.parametrize("smoke", [False, True])
def test_repeated_anchor_rejects_an_order_dependent_loss(smoke):
    """Both reverse reads and independent radius trials must agree with the anchor."""
    context, vectors, norms, original, anchors = _native_trials()
    context.smoke = smoke
    objective = context.loss_at

    repeats = context.protocol["repeats"]

    def drift(x):
        """Change only the last anchor when it is revisited in a later pass."""
        nonlocal repeats
        if not torch.equal(x, anchors[-1]):
            return objective(x)

        repeats -= 1
        return objective(x) + float(repeats < 0)

    context.loss_at = drift
    with pytest.raises(ValueError):
        context.trials(vectors, norms, original)


def test_anchor_mismatch_prevents_new_trials():
    """A different pilot decision must stop the run before the half-radius trial."""
    context, vectors, norms, original, anchors = _native_trials()
    gates = original["arms"]["rest"]["matched_full__rest"]["gates"]
    gates["accepted"] = not gates["accepted"]
    objective = context.loss_at

    def check_anchor(x):
        """Check that every requested trial equals a recorded anchor."""
        assert any(torch.equal(x, v) for v in anchors)
        return objective(x)

    context.loss_at = check_anchor
    with pytest.raises(ValueError):
        context.trials(vectors, norms, original)


@pytest.mark.parametrize("sign", [-1, 1])
def test_rejected_endpoint_retains_the_original_loss(sign):
    """Both gains and losses survive rejection outside the norm limit."""
    context, _, _ = _problem()
    step = context.step
    change = sign * float(step.norm())

    context.loss_at = lambda x: context.base["loss"] + change
    trial = context.score(step, 2.0)
    assert not trial["gate"]["ratio"] and not trial["gate"]["accepted"]
    assert trial["delta"] == pytest.approx(change)
    assert trial["applied"] == 0


@pytest.mark.parametrize("length", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_lengths_cannot_define_a_matched_direction(length):
    """Reject non-positive or non-finite lengths before scaling a direction."""
    valid = dict(full=1.0, rest=1.0, off=1.0)
    invalid = dict(valid, full=length)

    with pytest.raises(ValueError):
        list(replay.schedule(valid, invalid))

    with pytest.raises(ValueError):
        list(replay.schedule(invalid, valid))


def test_redacted_pilot_binds_original_and_distributed_records(tmp_path):
    """Require the pilot index to bind the original digest to the exact redacted measurement."""
    from hashlib import sha256

    from off_block_hessian.experiments.basis_replay import _checked_result

    old = sha256(b"original path in provenance").hexdigest()
    record = b'{"loss": 2.5}'
    path = tmp_path / "results.json"
    path.write_bytes(record)

    index = tmp_path / "pilot.csv"
    current = sha256(record).hexdigest()
    header = "seed,step,results_sha256,original_results_sha256\n"
    index.write_text(header + f"7,5,{current},{old}\n")

    with pytest.raises(ValueError):
        _checked_result(path, old, (7, 5, None), None)
    assert _checked_result(path, old, (7, 5, None), index) == record
    path.write_bytes(b'{"loss": 1.0}')

    with pytest.raises(ValueError):
        _checked_result(path, old, (7, 5, None), index)
    assert _checked_result(path, sha256(path.read_bytes()).hexdigest(), (7, 5, None), None)
