"""Check residual solves, trial decisions and batch isolation on small CPU examples."""

import hashlib
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import build_control
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import residual_ablation as ra
from off_block_hessian.experiments.direction import batches, measure, records


def toy():
    """Build a small subspace with an oblique basis and unused coordinates."""
    rng = torch.Generator().manual_seed(7)
    u = torch.randn(10, 4, generator=rng)
    mat = torch.randn(4, 4, generator=rng) + 2 * torch.eye(4)

    sp = OverlaySubspace(
        (), ((slice(3, 13), u),), mat, 13, torch.arange(4).float(), torch.eye(4)
    )
    d = torch.randn(13, generator=rng)
    f, b = [sp.lift(torch.randn(4, generator=rng)) for _ in range(2)]

    return sp, d, f, b


def test_qr_oracle_for_nonorthogonal_basis_and_zero_rows():
    """Compare the matched control with a construction from an explicit QR factorisation."""

    sp, d, f, b = toy()
    c, qc = build_control(sp, d, f, b)
    q, _ = torch.linalg.qr(sp.basis.double())
    z = q @ (q.T @ d.double())
    e = z / z.norm()

    p = e * (e @ f.double())
    v = b.double() - e * (e @ b.double())
    reference = p + (f.double() - p).norm() * v / v.norm()
    torch.testing.assert_close(c.double(), reference, rtol=1e-5, atol=2e-6)
    assert c[:3].count_nonzero() == 0 and qc["gram_after"] < 1e-9

    torch.testing.assert_close(c.norm(), f.norm())
    torch.testing.assert_close((d + c).norm(), (d + f).norm())

    saved = measure.to_space(cd._subspace_payload(sp), d.device)
    assert torch.equal(saved.basis, sp.basis)
    ds = {"full": f, "rest": b, "off": f - b, "ctrl_U": c}
    out = dict(measure.rays(d, ds))

    assert tuple(out) == measure.ARMS and torch.equal(out["full"], d + f)
    torch.testing.assert_close((out["rest_F"] - d).norm(), f.norm())
    torch.testing.assert_close((out["full_B"] - d).norm(), b.norm())
    torch.testing.assert_close(out["base_scaled"].norm(), out["full"].norm())
    assert not out["theta"].any()


def test_explicit_hessian_and_additivity():
    """Compare each native correction with a dense linear solve and check additivity."""
    torch.manual_seed(17)
    x = torch.randn(11, 6)
    y = torch.arange(11) % 2

    def obj(w):
        """Return two-class mean cross-entropy for the dense reference."""
        logits = x @ w
        return nn.functional.cross_entropy(torch.stack((logits, logits * 0), dim=1), y)

    w = torch.randn(6, requires_grad=True)
    h = torch.autograd.functional.hessian(obj, w)
    g = torch.autograd.grad(obj(w), w)[0]
    d = torch.randn(6)

    def hvp(v):
        """Evaluate a Hessian-vector product of the reference objective."""
        return torch.autograd.functional.hvp(obj, w, v)[1]

    torch.testing.assert_close(hvp(d), h @ d)
    r = ra.split_residual(
        g, d, hvp(d), hvp, {n: slice(i, i + 1) for i, n in enumerate(ra.GROUPS)}, 1.0
    )
    vals, vecs = torch.linalg.eigh(h)

    sp = OverlaySubspace(
        (), ((slice(0, 6), torch.eye(6)),), torch.eye(6), 6, vals, vecs
    )
    ds = measure.checked_solve(sp, r, d, hvp(d), g)

    for key, mat in [("full", h), ("rest", torch.diag(h.diag()))]:
        expected = -torch.linalg.solve(h + torch.eye(6), g + (mat + torch.eye(6)) @ d)
        torch.testing.assert_close(ds[key], expected)

    torch.testing.assert_close(ds["full"], ds["rest"] + ds["off"])
    c, _ = build_control(sp, d, ds["full"], ds["rest"])
    torch.testing.assert_close((d + c).norm(), (d + ds["full"]).norm())


def test_degenerate_cases_are_not_alternate_directions():
    """Keep unique controls and reject cases with an unresolved transverse direction."""
    eye = torch.eye(2)
    sp = OverlaySubspace((), ((slice(0, 2), eye),), eye, 3, torch.ones(2), eye)

    x, y, z = torch.eye(3)
    c, info = build_control(sp, z, x, y)
    assert torch.equal(c, y) and info["status"] == "zero_axis"
    c, info = build_control(sp, x, x, y)
    assert torch.equal(c, x) and info["status"] == "single_feasible_vector"

    unresolved = [(x, y, x), (z + 1e-10 * x, x, y), (x, y * 1e-5, y)]
    invalid = [(0 * x, y, x), (x, x * float("nan"), y)]
    for d, f, b in unresolved + invalid:
        with pytest.raises(ValueError):
            build_control(sp, d, f, b)

    with pytest.raises(ValueError):
        build_control(replace(sp, transform=eye * 0), x, y, x)


def test_strict_gate_and_no_selection_on_b():
    """Check the strict thresholds on A and the unchanged fallback on B."""

    accepted = measure.gate(2.0, 1.0, -1.0, -1.0, 1.0, 1.0)

    rejected = {
        "rest": measure.gate(2.0, 1.0, -1.0, -1.0, 1.000000001, 1.0),
        "full_B": measure.gate(2.00000001, 1.0, -1.0, -1.0, 1.0, 1.0),
        "rest_F": measure.gate(2.0, 1.0, -0.999999999, -1.0, 1.0, 1.0),
    }

    assert accepted["accepted"] and not any(g["accepted"] for g in rejected.values())
    b = dict(base=3.0, full=9.0, rest=1.0, full_B=1.0, rest_F=1.0)
    applied = measure.applied(b, dict(full=accepted, **rejected))
    assert applied["full"] == b["full"] > b["base"]
    assert all(applied[k] == b["base"] > b[k] for k in rejected)

    with pytest.raises(ValueError):
        measure.gate(2.0, 1.0, 0.0, 0.0, float("nan"), 1.0)


class ToyBN(nn.Sequential):
    """Expose one logical parameter block and mutable forward state."""

    def get_param_groups(self):
        """Return all parameters as one block."""
        return {"model": list(self.parameters())}


def test_trial_reversal_preserves_state_and_rng():
    """Trials in either order leave BatchNorm, weights and random streams unchanged."""
    model = ToyBN(
        nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.3), nn.Linear(4, 2)
    ).train()

    x, y = torch.randn(7, 4), torch.arange(7) % 2
    params = {k: v.clone() for k, v in model.state_dict().items()}
    d = torch.randn(sum(p.numel() for p in model.parameters()))

    ds = dict(
        zip(("full", "rest", "off", "ctrl_U"), torch.randn(4, len(d)), strict=True)
    )
    rng = cd.execution_state(d.device)
    losses, repeat = measure.evaluate(model, rng, x, y, d, ds, 3)

    assert tuple(losses) == measure.ARMS and len(repeat) == 3
    assert list(repeat[1]) == list(reversed(repeat[0]))

    assert losses == repeat[1] == repeat[2]
    assert measure.same_runtime(rng, cd.execution_state(d.device))
    assert all(torch.equal(params[k], v) for k, v in model.state_dict().items())


def test_batches_in_original_ids_and_rng_isolation():
    """Draw annotation IDs with a separate NumPy generator and preserve the training RNG."""
    a = list(range(100, 164))
    pool = list(range(7, 780))
    hashes = {i: str(i) for i in pool}

    rng = cd.execution_state(torch.device("cpu"))
    b = batches.choose(101, 20, pool, a, hashes)
    assert len(b) == 256 and b == batches.choose(101, 20, pool[::-1], a, hashes)
    assert b != batches.choose(101, 60, pool, a, hashes) and not set(b) & set(a)

    seed = int.from_bytes(hashlib.sha256(b"cars|101|20|B|indices").digest()[:8], "big")
    draw = np.random.Generator(np.random.PCG64(seed))
    population = sorted(set(pool) - set(a))
    assert b == draw.choice(population, 256, replace=False).tolist()

    with pytest.raises(ValueError):
        batches.check_ids(a + b[:-1] + a[:1], hashes, len(a + b))
    with pytest.raises(ValueError):
        batches.check_ids(a + b, {**hashes, b[0]: hashes[a[0]]}, len(a + b))

    samples = []
    for _ in range(2):
        with batches.augmentation(101, 20, 7):
            samples.append((torch.rand(1).item(), random.random(), np.random.random()))

    assert samples[0] == samples[1] and measure.same_runtime(
        rng, cd.execution_state(torch.device("cpu"))
    )


def test_roster_fallback_and_hash_precheck(tmp_path, monkeypatch):
    """Reject unregistered seeds and corrupted tensors before deserialisation."""
    assert measure.roster(9001) == measure.STEPS[:2]
    assert all(measure.roster(seed) == measure.STEPS for seed in measure.SEEDS)

    for seed in (min(measure.SEEDS) - 1, max(measure.SEEDS) + 1, 9002):
        with pytest.raises(ValueError):
            measure.roster(seed)

    f = tmp_path / "data.pt"
    f.write_bytes(b"wrong tensor")

    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("must not deserialise")
    )
    with pytest.raises(ValueError):
        measure.safe_load(f, "0" * 64)


def test_transfer_rejects_replaced_capture_before_loading_data(tmp_path):
    """Require the capture record to match the one committed by phase A before transfer."""
    from off_block_hessian.experiments.direction.series import measure_phase

    seed = measure.SEEDS[0]
    job = records.Run(None, tmp_path, torch.device("cpu"))
    folder = records.seed_dir(job, seed)
    capture = folder / "capture.json"
    records.atomic_json(capture, dict(qc="PASS", seed=seed))

    files = {}
    for step in measure.roster(seed):
        path = folder / f"{step}-A.json"
        records.atomic_json(path, dict(seed=seed, step=step))
        files[path.name] = records.sha(path)

    receipt = dict(seed=seed, phase="A", qc="PASS", files=files)
    records.atomic_json(
        folder / "A.json", dict(receipt, capture_record=records.sha(capture))
    )

    capture.write_bytes(capture.read_bytes() + b" ")
    with pytest.raises(ValueError):
        measure_phase(job, seed, "B")

    assert not (folder / "B.json").exists()


def test_exact_duplicates_are_not_evaluated_twice():
    """Skip duplicate image contents and fill their slots from the same transfer draw."""
    pool = list(range(600))
    hashes = {i: str(i) for i in pool}

    a = pool[:64]
    sample = batches.choose(101, 20, pool, a, hashes)
    hashes[sample[0]] = hashes[a[0]]
    hashes[sample[2]] = hashes[sample[1]]
    filtered = batches.choose(101, 20, pool, a, hashes)

    assert filtered[:-2] == [sample[1], *sample[3:]]
    batches.check_ids(a + filtered, hashes, len(a + sample))
    hashes[a[0]] = hashes[a[2]]
    with pytest.raises(ValueError):
        batches.choose(101, 20, pool, a, hashes)


def test_inversion_failure_is_fatal_only_in_strict_profile(monkeypatch):
    """Fail closed when strict inversion is requested and fall back only otherwise."""
    from off_block_hessian.corrections.kfac_adapter import CurvlinopsKFACProvider

    class Broken:
        """Represent an inverse that fails when applied."""

        def __matmul__(self, vector):
            """Raise the same exception as an invalid matrix factorisation."""
            raise torch.linalg.LinAlgError("bad factor")

    model = ToyBN(nn.Linear(2, 1))
    for strict in (False, True):
        provider = CurvlinopsKFACProvider(model, nn.MSELoss(), fail_on_fallback=strict)
        monkeypatch.setattr(provider, "_ready", True)
        monkeypatch.setattr(provider, "_inverse", Broken())

        if strict:
            with pytest.raises(torch.linalg.LinAlgError):
                provider.base_direction(torch.ones(3))
        else:
            assert torch.equal(provider.base_direction(torch.ones(3)), -torch.ones(3))


def test_standard_cars_loader_can_emit_original_annotation_ids(monkeypatch, tmp_path):
    """IDs accompany the same images and labels after shuffling."""
    from PIL import Image

    from off_block_hessian.experiments import data

    samples = []
    for idx in range(10):
        path = tmp_path / f"{idx}.png"

        Image.new("RGB", (16, 16), color=(idx, 0, 0)).save(path)
        samples.append((str(path), idx % 2))
    monkeypatch.setattr(data, "_cars_root", lambda: str(tmp_path))
    monkeypatch.setattr(data, "_load_cars_train_samples", lambda root: samples)

    def draw(emit):
        """Read the first training batch from a fixed seed with annotation IDs toggled."""
        torch.manual_seed(23)
        loader, _ = data.get_stanford_cars_loaders(
            4, image_size=8, num_workers=0, with_train_ids=emit
        )

        return next(iter(loader))

    x, y = draw(False)

    a, b, ids = draw(True)
    assert torch.equal(x, a) and torch.equal(y, b)
    assert torch.equal(ids % 2, y) and set(ids.tolist()) <= set(
        data._stratified_split([s[1] for s in samples], 0.2, 0)[0]
    )
