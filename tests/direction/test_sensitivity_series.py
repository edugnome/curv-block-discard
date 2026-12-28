"""Exercise the full paired construction and frozen transfer on a small CPU network."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from off_block_hessian.analysis import quadratic_pairs
from off_block_hessian.experiments import residual_ablation as ra
from off_block_hessian.experiments.direction import measure, records
from off_block_hessian.experiments.direction import sensitivity_preflight as preflight
from off_block_hessian.experiments.direction import sensitivity_series as series

# isort: split

from off_block_hessian.experiments.direction import snapshot, verify
from off_block_hessian.records import sensitivity as ledger
from off_block_hessian.records.sensitivity_inputs import PrimaryState, TrainingIndex
from off_block_hessian.reporting import sensitivity_inputs


class Network(nn.Module):
    """Six independently parameterised groups with coupled cross-entropy curvature."""

    def __init__(self) -> None:
        """Use small blocks so the actual autograd graph fits on CPU."""
        super().__init__()
        self.parts = nn.ModuleList(nn.Linear(4, 3, bias=False) for _ in ra.GROUPS)

    def get_param_groups(self) -> dict:
        """Match the order of the stored flat gradient and base step."""
        return {k: [m.weight] for k, m in zip(ra.GROUPS, self.parts, strict=True)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum logits before the loss so different groups interact."""
        return torch.stack([layer(x[:, i]) for i, layer in enumerate(self.parts)]).sum(0)


def _capture() -> tuple[dict, dict]:
    """Build a synthetic pre-update state and separate fixed transfer batches."""
    from off_block_hessian.experiments import causal_diagnostics as cd
    from off_block_hessian.experiments.config import Exp7Config

    _, seed, step = ledger.KEYS[0]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = Network().train()

        x = torch.randn(24, len(ra.GROUPS), 4)
        y = torch.arange(len(x)) % 3

        loss = nn.functional.cross_entropy(net(x), y)
        gradients = torch.autograd.grad(loss, list(net.parameters()))
        flat = torch.cat([g.flatten() for g in gradients])
        batches = {k: dict(x=torch.randn_like(x), y=y) for k in series.checks.B_NAMES}

    p = dict(seed=seed, step=step, config=asdict(Exp7Config.b1_cars()))
    p.update(x=x, y=y, g0=flat, d0=-0.05 * flat, loss0=float(loss.detach()))
    p.update(layout=cd.parameter_layout(net), runtime=cd.execution_state(x.device))
    p.update(modes={k: m.training for k, m in net.named_modules()}, state_dict=net.state_dict())
    return p, batches


def _primary(tmp_path: Path, p: dict, batches: dict) -> tuple[PrimaryState, dict]:
    """Measure primary endpoints using real gradients, Hessian products and cross-entropy."""
    from off_block_hessian.experiments import causal_diagnostics as cd

    device = p["d0"].device
    job = records.Run(None, tmp_path, device)
    a, obj = measure.construct(p, device, 1)
    meta = dict(capture_sha256=cd.tensor_sha256(p["d0"]))

    phase = dict(meta, seed=p["seed"], step=p["step"], state_and_rng_unchanged=True, qc="PASS")
    a.update(phase, phase="A")

    reads = {}
    with measure.restored(p, device) as model:
        for name, batch in batches.items():
            args = model, p["runtime"], batch["x"], batch["y"]
            _, reads[name] = measure.evaluate(*args, p["d0"], obj["deltas"])

    index = TrainingIndex([], {}, {}, "")
    hashes = {k: cd.tensor_sha256(v["x"]) for k, v in batches.items()}
    b = dict(phase, phase="B", batches=hashes, reads=reads)
    return PrimaryState(job, index, meta, a, b), obj


def test_readback_restart_and_frozen_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse committed A vectors on readback retry and for transfer."""
    monkeypatch.setattr(measure, "build_model", lambda cfg: Network())

    p, batches = _capture()
    state, primary = _primary(tmp_path, p, batches)

    cell, seed, step = ledger.KEYS[0]
    run = ledger.Trajectory(tmp_path, cell, seed, "freeze")

    monkeypatch.setattr(PrimaryState, "payload", lambda self: dict(p, step=self.a["step"]))
    monkeypatch.setattr(PrimaryState, "factors", lambda self: primary)
    monkeypatch.setattr(PrimaryState, "batch", lambda self, k: batches[k])

    def interrupt(*args, **kwargs):
        """Simulate a readback failure after committing the original construction."""
        raise OSError("readback interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(series.checks, "readback", interrupt)
        with pytest.raises(OSError):
            series.construct(run, state)

    def forbidden(*args, **kwargs):
        """Forbid another draw, product or decision once the corresponding phase has finished."""
        pytest.fail("repeated construction or decision")

    with monkeypatch.context() as patch:
        patch.setattr(ra, "_geometry", forbidden)
        patch.setattr(measure, "direct", forbidden)
        series.construct(run, state)

    a = run.ready(step)
    assert a["geometry"]["seeds"] != state.a["geometry"]["seeds"]

    assert len(a["reads"]) == 1
    assert a["repeat"]["losses"] == pytest.approx(a["reads"][0], abs=1e-5)
    assert set(a["gates"]) == set(measure.GATED)
    with pytest.raises((ValueError, FileNotFoundError)):
        series.transfer(run, state)

    for other in measure.STEPS[1:]:
        later = replace(state, a=dict(state.a, step=other))
        series.construct(run, later)
        assert run.ready(other)["geometry"]["seeds"] == a["geometry"]["seeds"]
    run.barrier(create=True)

    monkeypatch.setattr(ra, "_geometry", forbidden)
    monkeypatch.setattr(measure, "direct", forbidden)

    monkeypatch.setattr(measure, "decide", forbidden)
    monkeypatch.setattr(measure, "build_control", forbidden)
    series.transfer(run, state)
    b = run.load(step, "B")
    assert b["batches"] == state.b["batches"]

    for name in batches:
        for endpoint in ("theta", "base"):
            actual = b["reads"][name][0][endpoint]
            assert actual == pytest.approx(state.b["reads"][name][0][endpoint])

    monkeypatch.setattr(measure, "evaluate", forbidden)
    series.transfer(run, state)
    assert run.load(step, "B") == b


def _reference_pair(root: Path, patch: pytest.MonkeyPatch) -> tuple[dict, dict, dict]:
    """Construct direct primary and same-graph products for the same saved vectors."""
    patch.setattr(measure, "build_model", lambda cfg: Network())
    p, batches = _capture()
    state, obj = _primary(root, p, batches)
    paired = measure.PairedDraw(obj["deltas"], state.a["scales"])

    repeat, _ = measure.construct(p, state.job.device, 1, paired=paired)
    repeat.update(state.meta)
    reduced = series.extract(obj, state.a, p["d0"])
    return dict(a=state.a, b=state.b), reduced, repeat


def test_reference_uses_direct_q_when_recorded(tmp_path, monkeypatch):
    """Compute the primary q contrast directly from the measured undamped scores."""
    key = ledger.KEYS[0]
    record, reduced, repeat = _reference_pair(tmp_path, monkeypatch)
    models = record["a"]["models"]

    primary = quadratic_pairs._checkpoint(key, "P", record, reduced, repeat)
    contrast = primary.contrasts["q", "F"]
    assert contrast.delta == models["full"]["undamped"] - models["rest_F"]["undamped"]
    assert contrast.source == primary.contrasts["m", "F"].source

    del models["full"]["undamped"]
    with pytest.raises(ValueError):
        quadratic_pairs._checkpoint(key, "P", record, reduced, repeat)


def test_penalty_subtraction_only_for_the_original_reference(tmp_path, monkeypatch):
    """Infer q by penalty subtraction only on the legacy reference; use direct same-graph scores."""
    reference, seed, step = ledger.KEYS[0]
    record, reduced, repeat = _reference_pair(tmp_path, monkeypatch)
    models = record["a"]["models"]

    inferred = {}
    for name, point in models.items():
        del point["undamped"]
        inferred[name] = point["model"] - point["norm"] ** 2 / 2
    reduced["q0"] = inferred["base"]

    key = reference, seed, step
    primary = quadratic_pairs._checkpoint(key, "P", record, reduced, repeat)
    assert primary.contrasts["q", "F"].delta == inferred["full"] - inferred["rest_F"]
    direct = repeat["P_direct"]
    expected = direct["full"]["undamped"] - direct["rest_F"]["undamped"]

    assert primary.contrasts["q", "F_same_graph"].delta == expected
    assert primary.contrasts["q", "F"].source != primary.contrasts["m", "F"].source

    extension = ledger.CELLS[1], seed, step
    with pytest.raises(ValueError):
        quadratic_pairs._checkpoint(extension, "P", record, reduced, repeat)


def _save_primary(state: PrimaryState, p: dict, batches: dict, factors: dict) -> PrimaryState:
    """Keep the primary tensors on disk for an independent recheck at verification."""
    from off_block_hessian.experiments import causal_diagnostics as cd
    from off_block_hessian.experiments.direction.capture import capture_dir

    step = p["step"]
    root = capture_dir(state.job, p["seed"], step)
    records.atomic_json(root / "manifest.json", p["layout"])
    cd.save_tensors(root / "state.pt", p)

    capture = records.sha(root / "state.pt")
    meta = dict(backend=p["runtime"]["backend"], capture_sha256=capture)
    meta["manifest_sha256"] = records.sha(root / "manifest.json")
    key = dict(capture_sha256=capture, step=step, seed=p["seed"])

    obj = dict(factors, drawset="primary", **key)
    a = dict(state.a, **key, factors=records.tensor_file(root, "primary", obj))
    inputs = {k: records.tensor_file(root, k, v) for k, v in batches.items()}
    b = dict(state.b, **key, batches=inputs)
    return replace(state, a=a, b=b, meta=meta)


def _primary_trajectory(root: Path, patch: pytest.MonkeyPatch) -> list[PrimaryState]:
    """Keep the weights and inputs fixed across steps of a tiny primary trajectory."""
    patch.setattr(measure, "build_model", lambda cfg: Network())
    p, batches = _capture()
    state, factors = _primary(root, p, batches)

    for i, batch in enumerate((p, *batches.values())):
        size = len(batch["x"])
        batch["ids"] = list(range(i * size, (i + 1) * size))
        batch["file_sha256"] = [records.digest(k) for k in batch["ids"]]

    def payload(self: PrimaryState) -> dict:
        """Verify the digest and load the synthetic CPU snapshot from disk."""
        return measure.safe_load(self.root / "state.pt", self.meta["capture_sha256"])

    patch.setattr(PrimaryState, "payload", payload)
    patch.setattr(PrimaryState, "batch", lambda s, k: records.read_tensor(s.root, s.b["batches"][k]))
    states, rows, trials = [], [], []

    for step in measure.STEPS:
        saved = _save_primary(state, dict(p, step=step), batches, factors)
        states.append(saved)
        losses, observations = verify.rows_for_state(p["seed"], step, saved.a, saved.b)

        rows.extend(losses)
        trials.extend(observations)
    verify._save_exports(root / "E4", rows, trials)
    return states


def _register(root: Path, out: Path, states: list[PrimaryState], patch: pytest.MonkeyPatch) -> str:
    """Run preflight and freeze with a CPU catalogue and one complete trajectory."""
    cell, seed, _ = ledger.KEYS[0]
    keys = tuple((cell, seed, t) for t in measure.STEPS)
    lookup = {(s.a["seed"], s.a["step"]): s for s in states}

    def check_model(state: PrimaryState, payload: dict) -> None:
        """Check the restored synthetic classifier’s output size against the captured labels."""
        with measure.restored(payload, state.job.device) as model:
            assert model.parts[-1].out_features == len(payload["y"].unique())

    def fingerprint(folder: Path) -> str:
        """Pin the two synthetic exports used by the preflight replay."""
        files = [folder / "E4" / name for name in ("primary.csv", "trials.jsonl")]
        return records.digest([records.sha(path) for path in files])

    identity = fingerprint(root)
    cat = SimpleNamespace(job=states[0].job, identity=identity, state=lambda s, t: lookup[s, t])
    patch.setattr(preflight, "catalogue", lambda *args: cat)
    patch.setattr(preflight, "_model", check_model)

    for module in (preflight, ledger):
        patch.setattr(module, "primary_identity", fingerprint)
        patch.setattr(module, "CELLS", (cell,))
        patch.setattr(module, "KEYS", keys)

    patch.setattr(sensitivity_inputs.study, "KEYS", keys)
    patch.setattr(preflight, "SEEDS", (seed,))
    patch.setattr(series, "SEEDS", (seed,))

    patch.setattr(snapshot, "scientific_files", lambda: [Path(measure.__file__).resolve()])
    patch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=2**40))
    patch.setattr(records, "hardware", lambda: ["cpu"])
    patch.setattr(torch, "get_num_threads", lambda: 1)
    patch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    preflight.preflight(root, out, identity)
    preflight.freeze(root, out, identity)
    return identity


def test_registration_round_trip_and_changed_batch(tmp_path, monkeypatch):
    """Both restart and offline analysis must bind the entire preflight manifest."""
    root, out = tmp_path / "primary", tmp_path / "paired"
    states = _primary_trajectory(root, monkeypatch)
    identity = _register(root, out, states, monkeypatch)
    freeze = preflight.frozen(out, identity, live=True)

    cell, seed, _ = ledger.KEYS[0]
    run = ledger.Trajectory(out, cell, seed, freeze)
    for state in states:
        series.construct(run, state)
    run.barrier(create=True)

    for state in states:
        series.transfer(run, state)
    series.execute("verify", root, out, identity, lease=None)
    assert preflight.frozen(out, identity, live=False) == freeze

    draws, systems, _ = sensitivity_inputs.read(out)
    for key, state in zip(ledger.KEYS, states, strict=True):
        assert draws["P"][key]["b"]["reads"] == state.b["reads"]
        assert draws["S"][key]["b"] == run.load(key[2], "B")
        assert systems["P"][key]["q0"] == state.a["models"]["base"]["undamped"]

    manifest = out / "manifest/inputs.json"
    inputs = records.read(manifest)
    inputs["records"][0]["batches"]["A"]["x"] = records.digest("changed batch")
    manifest.write_text(json.dumps(inputs, indent=2) + "\n")

    with pytest.raises(ValueError):
        preflight.frozen(out, identity, live=False)
    with pytest.raises(ValueError):
        sensitivity_inputs.read(out)
