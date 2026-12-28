"""Compare pair rankings on the same Hessian and resume interrupted readbacks."""

from dataclasses import asdict
from itertools import combinations
from math import sqrt

import pytest
import torch
from torch import nn

from off_block_hessian.analysis.direction_pairs import GROUPS, keys, label
from off_block_hessian.corrections.overlay import CoupleFacOverlay
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments.config import DIRECTION_PROFILES, Exp7Config
from off_block_hessian.experiments.direction import measure, records, selection, verify


class _Quadratic(nn.Module):
    """Provide an exact block Hessian with one coordinate per block."""

    def __init__(self):
        """Set one trainable scalar per block."""
        super().__init__()
        self.parts = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(4)])

    def get_param_groups(self):
        """Map each coordinate to its own block."""
        return {k: [v] for k, v in zip("abcd", self.parts, strict=True)}

    def forward(self, x):
        """Evaluate a quadratic with the supplied Hessian."""
        p = torch.cat(list(self.parts))
        return (p @ x @ p) / 2


def _scores(h):
    """Compute the two scores directly from the entries of a scalar-block Hessian."""
    coords = dict(zip("abcd", range(len(h)), strict=True))
    diag = {k: abs(float(h[i, i])) for k, i in coords.items()}
    masses = {}
    coupling = {}

    for a, b in combinations(coords, 2):
        value = float(h[coords[a], coords[b]])
        masses[a, b] = value**2
        coupling[a, b] = abs(value) / sqrt(diag[a] * diag[b])
    return diag, masses, coupling


def test_raw_and_normalised_scores_share_probes(monkeypatch):
    """Check both rankings and the shared block probes against the dense Hessian."""
    from off_block_hessian.hessian.param_space import ParamBlockEstimator

    h = torch.diag(torch.tensor([100.0, 1.0, 1.0, 1.0]))
    i, j = torch.triu_indices(len(h), len(h), offset=1)
    h[i, j] = h[j, i] = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.5, 0.25])

    est = ParamBlockEstimator(_Quadratic(), lambda x, y: x, n_probes=2)
    calls = []
    original = est._block_frob_sq

    def log(graph, v, w):
        """Log the block arguments and return the original estimator’s result."""
        calls.append((v, w))
        return original(graph, v, w)

    monkeypatch.setattr(est, "_block_frob_sq", log)
    cur = est.curvature(h, torch.zeros(()))
    assert not calls
    assert cur.block_report is not None
    profile = cur.block_report()

    diag, masses, coupling = _scores(h)
    assert profile.diag_frob == diag
    assert profile.offdiag_sq == masses
    assert profile.coupling == pytest.approx(coupling)

    diagonal = float(h.diag().square().sum())
    assert profile.phi == pytest.approx(1 - diagonal / float(h.square().sum()))

    overlay = CoupleFacOverlay(max_pairs=3)
    raw = sorted(masses, key=masses.__getitem__, reverse=True)
    ranked = sorted(coupling, key=coupling.__getitem__, reverse=True)
    eligible = [pair for pair in ranked if coupling[pair] > 0.1]

    assert overlay.select_mass(profile.offdiag_sq) == raw[:3]
    assert overlay.select(profile.coupling, 0.1) == eligible[:3]
    assert sorted(calls) == sorted([(v, v) for v in diag] + list(masses))
    assert cur.coupling() == profile.coupling


def test_mass_is_not_thresholded_and_ties_are_stable():
    """Check that mass ranking admits weak scores and breaks exact ties stably."""
    pairs = list(combinations("abcd", 2))
    overlay = CoupleFacOverlay(max_pairs=3)
    assert overlay.select_mass(dict.fromkeys(pairs, 0.00001)) == pairs[:3]
    assert overlay.select(dict.fromkeys(pairs, 0.00001), 0.1) == []

    for value in (float("nan"), -1.0, float("inf")):
        with pytest.raises(ValueError):
            overlay.select_mass({pairs[0]: value})


class _GroupedNet(nn.Module):
    """Combine independent linear maps, one per feature group."""

    def __init__(self):
        """Allocate one weight matrix per group."""
        super().__init__()
        self.parts = nn.ModuleDict({k: nn.Linear(3, 3, bias=False) for k in GROUPS})

    def get_param_groups(self):
        """Return the blocks in their recorded order."""
        return {k: [v.weight] for k, v in self.parts.items()}

    def forward(self, x):
        """Sum the group logits before computing cross-entropy."""
        return sum(mod(x[:, i]) for i, mod in enumerate(self.parts.values()))


def _capture(seed, step, device):
    """Give one group a larger input scale so the two rankings can differ."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        net = _GroupedNet().train()
        x = torch.randn(18, len(GROUPS), 3)

        x[:, 0] *= 4
        y = torch.arange(len(x)) % 3
        loss = nn.functional.cross_entropy(net(x), y)
        grads = torch.autograd.grad(loss, list(net.parameters()))
        g = torch.cat([v.flatten() for v in grads])

    cfg = asdict(Exp7Config.b1_cars())
    p = dict(seed=seed, step=step, config=cfg, runtime=cd.execution_state(device))
    p["modes"] = {n: m.training for n, m in net.named_modules()}
    p.update(layout=cd.parameter_layout(net), state_dict=net.state_dict())
    return dict(p, x=x, y=y, g0=g, d0=-0.05 * g, loss0=loss.item())


@pytest.fixture
def paired(tmp_path, monkeypatch):
    """Register a synthetic A batch and measure its coupling-ranked partner."""
    from off_block_hessian.experiments.direction.capture import capture_dir

    cell, seed, step = keys()[0]
    job = records.Run(None, tmp_path, torch.device("cpu"), DIRECTION_PROFILES[cell])
    p = _capture(seed, step, job.device)

    monkeypatch.setattr(measure, "build_model", lambda cfg: _GroupedNet())
    monkeypatch.setattr(selection, "load_input", lambda *args: p)
    prior, factors = measure.construct(p, job.device, 1)
    prior.update(seed=seed, step=step, phase="A", qc="PASS")

    capture = records.digest(p["layout"])
    factors.update(capture_sha256=capture, seed=seed, step=step, drawset="primary")
    prior["factors"] = records.tensor_file(capture_dir(job, seed, step), "basis", factors)
    prior.update(capture_sha256=capture, state_and_rng_unchanged=True)
    ref = dict(A=prior, capture_sha256=capture, A_sha256=records.digest(prior))

    hashes = {k: cd.tensor_sha256(p[k]) for k in ("x", "y")}
    name = label(cell, seed, step)
    inputs = tmp_path / "inputs.json"
    records.atomic_json(inputs, {name: dict(hashes, capture_sha256=capture)})

    path = tmp_path / "freeze.json"
    freeze = dict(schema=records.REGISTRATION_SCHEMA, inputs_sha256=records.sha(inputs))
    records.atomic_json(path, freeze)
    return (job, tmp_path, seed, step, ref, records.sha(path)), p


@pytest.mark.parametrize("field", ["x", "y"])
def test_mass_read_rejects_changed_preflight_tensors(paired, field, monkeypatch):
    """Detect a changed image or target before constructing any mass proposal."""
    args, p = paired
    p[field].view(-1)[0] += 1

    monkeypatch.setattr(
        measure, "construct", lambda *a, **kw: pytest.fail("changed input")
    )
    with pytest.raises(ValueError):
        selection.measure_one(*args)

    assert not (args[1] / "data").exists()


def test_frozen_two_rule_construction_and_resume(paired, monkeypatch):
    """Resume by checking the saved factors and reusing the committed proposal."""
    args, _ = paired
    job, out, seed, step, ref, _ = args
    path = out / "data" / f"{label(job.profile.name, seed, step)}.json"
    prior = ref["A"]

    def interrupt(*args, **kwargs):
        """Interrupt the first readback after the scalar result has been committed."""
        raise OSError("lost readback")

    with monkeypatch.context() as patch:
        patch.setattr(verify, "_check_factors", interrupt)
        with pytest.raises(OSError):
            selection.measure_one(*args)

    before = records.sha(path)
    monkeypatch.setattr(
        measure, "construct", lambda *a, **kw: pytest.fail("repeated measurement")
    )
    selection.measure_one(*args)

    assert records.sha(path) == before
    fresh = records.read(path)
    assert fresh["geometry"]["coupling"] == prior["geometry"]["coupling"]
    assert fresh["geometry"]["selected_pairs"] != prior["geometry"]["selected_pairs"]
    assert fresh["reads"][0]["base"] == prior["reads"][0]["base"]

    assert set(fresh["gates"]) == set(measure.GATED)
    verify.validate_readings([*fresh["reads"], fresh["reverse_qc"]], 2)
    monkeypatch.setattr(
        verify, "_check_factors", lambda *a, **kw: pytest.fail("repeated readback")
    )

    selection.measure_one(*args)
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        selection.measure_one(*args)


def test_mass_registration_binds_reference_and_saved_sources(tmp_path, monkeypatch):
    """Changing the partner records invalidates their existing M registration."""
    from off_block_hessian.experiments.direction import snapshot

    source = tmp_path / "source"
    source.mkdir()
    calculation = source / "calculation.py"
    calculation.write_text("value = 1\n")
    spec = snapshot.manifest(source, [calculation])

    monkeypatch.setattr(selection, "sources", lambda: spec)
    monkeypatch.setattr(records, "versions", lambda: {})
    design = tmp_path / "reference"
    partner = design / "reference.json"
    records.atomic_json(partner, {"state": "original"})

    records.atomic_json(tmp_path / "inputs.json", {"state": "capture"})
    freeze = selection.registration(design)
    freeze["inputs_sha256"] = records.sha(tmp_path / "inputs.json")
    records.atomic_json(tmp_path / "freeze.json", freeze)
    selection.frozen(design, tmp_path)

    original = partner.read_bytes()
    partner.write_text('{"state":"different"}')
    with pytest.raises(ValueError):
        selection.frozen(design, tmp_path)

    partner.write_bytes(original)
    calculation.write_text("value = 2\n")
    with pytest.raises(ValueError):
        selection.frozen(design, tmp_path)


def _shift_score(record, arm):
    """Change both scores equally, preserving the penalty and every gate."""
    point = record["models"][arm]
    shift = -1.0 if record["gates"][arm]["model"] else 1.0
    point["model"] += shift
    point["undamped"] += shift

    assert measure.decide(record["models"], record["reads"][0]) == record["gates"]


@pytest.mark.parametrize("field", ["model", "loss"])
def test_resume_rejects_substituted_observation_before_ready(paired, monkeypatch, field):
    """Reject a substituted measurement when verification resumes after an interruption."""
    import json

    args, _ = paired
    job, out, seed, step, ref, frozen = args
    name = label(job.profile.name, seed, step)
    path = out / "data" / f"{name}.json"

    def interrupt(*args, **kwargs):
        """Leave the result available for a second readback."""
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(verify, "_check_factors", interrupt)
        with pytest.raises(OSError):
            selection.measure_one(*args)

    record = records.read(path)

    if field == "model":
        _shift_score(record, "rest_F")
    else:
        for reading in (record["reads"][0], record["reverse_qc"]):
            reading["ctrl_U"] += 0.1

    selection.validate_record(name, ref, record, frozen)
    path.write_text(json.dumps(record, indent=2) + "\n")
    with pytest.raises(ValueError):
        selection.measure_one(*args)

    assert not (out / "ready" / path.name).exists()


def test_mass_factors_check_both_signed_changes_at_each_radius(paired):
    """Reject altered signed scores even with a consistent penalty and gate."""
    from copy import deepcopy

    args, p = paired
    job, out, seed, step, _, _ = args
    selection.measure_one(*args)
    name = label(job.profile.name, seed, step)
    record = records.read(out / "data" / f"{name}.json")

    obj = records.read_tensor(out / "private" / name, record["factors"])
    for arm in measure.GATED:
        changed = deepcopy(record)
        _shift_score(changed, arm)

        with pytest.raises(ValueError):
            verify._check_factors(job, obj, p, changed, pair_rule="mass")


def test_mass_common_score_offset_disagrees_with_frozen_base(paired):
    """The primary base anchors absolute scores when all within-map gaps agree."""
    args, _ = paired
    job, out, seed, step, ref, frozen = args
    selection.measure_one(*args)
    name = label(job.profile.name, seed, step)

    record = records.read(out / "data" / f"{name}.json")
    for point in record["models"].values():
        point["model"] += 1
        point["undamped"] += 1

    assert measure.decide(record["models"], record["reads"][0]) == record["gates"]
    with pytest.raises(ValueError):
        selection.validate_record(name, ref, record, frozen)


def test_mass_resumes_publication_without_reconstructing(paired, monkeypatch):
    """Publish the same private proposal after an interruption before the data write."""
    args, p = paired
    job, out, seed, step, ref, frozen = args
    name = label(job.profile.name, seed, step)
    path = out / "data" / f"{name}.json"

    publish = records.exclusive
    pending = []

    def interrupt(target, data):
        """Stop once the public observation bytes are ready for publication."""
        if target == path:
            pending.append(data)
            raise OSError
        publish(target, data)

    with monkeypatch.context() as patch:
        patch.setattr(records, "exclusive", interrupt)
        with pytest.raises(OSError):
            selection.measure_one(*args)

    assert not path.exists()
    monkeypatch.setattr(measure, "construct", lambda *a, **kw: pytest.fail("repeated proposal"))
    selection.measure_one(*args)
    assert pending == [path.read_bytes()]

    digest = selection._readback(out, name, ref, frozen, records.read(path)["started"], p)
    assert digest == records.sha(out / "ready" / path.name)


def _signed_system():
    """Specify a non-isometric basis and a dense Hessian with both curvature signs."""
    basis = torch.tensor([[1.0, 0.5], [0.0, 1.0], [1.0, -0.5]], dtype=torch.float64)
    hessian = torch.diag(torch.tensor([-3.0, 2.0, 1.0], dtype=torch.float64))
    d = basis.new_tensor([0.25, 0.125, -0.5])
    grad = basis.new_tensor([0.125, -0.25, 1.0])

    values, vectors = torch.linalg.eigh(basis.T @ hessian @ basis)
    assert values[0] < 0 < values[1]
    full = basis @ basis.new_tensor([0.25, -0.125])
    rest = basis @ basis.new_tensor([-0.5, 0.25])
    deltas = dict(full=full, rest=rest, off=full - rest)

    pairs = list(combinations("abc", 2))
    column = dict(start=0, stop=len(d), values=basis)
    space = dict(columns=[column], dim=len(d), pairs=pairs, transform=torch.eye(2))
    space.update(eigenvalues=values, eigenvectors=vectors)
    z = basis.T @ (grad + hessian @ d + d)

    p = dict(seed=2, step=4, d0=d)
    obj = dict(seed=2, step=4, drawset="primary", pair_rule="mass", capture_sha256="state")
    obj.update(subspace=space, projections=dict(full=z), deltas=deltas)
    scales = dict(shorter="full", full_B=2.0, rest_F=0.5)

    geometry = dict(selected_pairs=pairs, pair_rule="mass")
    gram = basis.T @ basis
    control = dict(gram_before=float((gram - torch.eye(2)).abs().max()))
    a: dict = dict(scales=scales, geometry=geometry, control=control, capture_sha256="state")
    a.update(models={}, spectrum=values.tolist())

    steps = dict(base=d, full=d + full, rest=d + rest)
    steps.update(rest_F=d + rest / 2, full_B=d + full * 2)
    for key, w in steps.items():
        q = float(grad @ w + w @ hessian @ w / 2)
        a["models"][key] = dict(undamped=q, model=q + float(w @ w) / 2)

    return obj, p, a


def test_mass_score_replay_uses_signed_curvature_and_actual_gram():
    """Replay the score with signed curvature, even though the solve uses absolute curvature."""
    from off_block_hessian.experiments.direction.mass_factors import check_scores

    obj, p, a = _signed_system()
    check_scores(obj, p, a, "mass")

    obj["subspace"]["eigenvalues"].abs_()
    a["spectrum"] = obj["subspace"]["eigenvalues"].tolist()
    with pytest.raises(ValueError):
        check_scores(obj, p, a, "mass")


def test_mass_preflight_reconstructs_primary_scores(paired, monkeypatch):
    """Reject an inconsistent primary partner before making any alternative proposal."""
    from off_block_hessian.experiments import training_comparison

    args, p = paired
    job, _, seed, step, ref, _ = args
    monkeypatch.setattr(training_comparison, "build_model", lambda cfg: _GroupedNet())
    hashes = selection._inspect(job, seed, step, ref)
    assert hashes["x"] == cd.tensor_sha256(p["x"])

    _shift_score(ref["A"], "rest")
    with pytest.raises(ValueError):
        selection._inspect(job, seed, step, ref)
