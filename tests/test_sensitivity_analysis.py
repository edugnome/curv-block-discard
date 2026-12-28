"""Check paired loss contrasts and signed scores on small constructed examples."""

import json
from math import nextafter
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

from off_block_hessian.analysis import directions
from off_block_hessian.analysis import sensitivity as study
from off_block_hessian.analysis import sensitivity_audit as audit
from off_block_hessian.analysis import sensitivity_summary as summary
from off_block_hessian.analysis.sensitivity_models import reconstruct

# isort: split

from off_block_hessian.records.article import Record, write_rows
from off_block_hessian.records.integrity import digest, sha
from off_block_hessian.reporting import sensitivity_inputs
from off_block_hessian.reporting.sensitivity import export


def _system() -> dict:
    """Construct an oblique basis with one negative mode and a non-zero base."""
    basis = np.array([[2.0, 1.0], [0.0, 1.0]])
    gram = basis.T @ basis
    values, vectors = np.linalg.eigh(gram)
    white = (vectors / np.sqrt(values)) @ vectors.T

    mu = np.array([-3.0, 2.0])
    full, rest = np.array([1.0, 1.0]), np.array([1.0, -1.0])
    corrections = dict(full=full, rest=rest, off=full - rest)
    projections = {k: -(abs(mu) + 1) * x for k, x in corrections.items()}

    # Reflect the transverse component about the first physical coordinate.
    corrections["ctrl_U"] = np.linalg.solve(basis, [3.0, -1.0])
    dots = {k: (gram @ x).tolist() for k, x in corrections.items()}
    y = {k: (white @ v).tolist() for k, v in dots.items()}
    lengths = [np.linalg.norm(basis @ x) for x in (full, rest)]

    scale = lengths[0] / lengths[1]
    result = dict(G=gram.tolist(), W=white.tolist(), H=np.diag(mu).tolist())
    result.update(mu=mu.tolist(), V=np.eye(2).tolist(), damping=1.0, h=[2.0, 1.0])
    result.update(projections={k: x.tolist() for k, x in projections.items()})

    result.update(s=result["projections"]["full"], dots=dots, y=y)
    result.update(x={k: v.tolist() for k, v in corrections.items()})
    result.update(scales=dict(full_B=1 / scale, rest_F=scale, shorter="rest"))
    return result


def test_score_uses_signed_curvature_and_total_displacement_penalty():
    """Compare against the quadratic expressed in physical coordinates."""
    data = _system()
    scores = reconstruct(data)
    basis = np.linalg.cholesky(data["G"]).T
    inverse = np.linalg.inv(basis)

    hessian = inverse.T @ data["H"] @ inverse
    residual = inverse.T @ data["s"]
    base = inverse.T @ data["h"]
    vectors = {name: basis @ x for name, x in data["x"].items()}
    vectors["rest_F"] = vectors["rest"] * data["scales"]["rest_F"]

    for name, x in vectors.items():
        damped = residual @ x + x @ (hessian + np.eye(len(x))) @ x / 2
        penalty = (np.linalg.norm(base + x) ** 2 - np.linalg.norm(base) ** 2) / 2
        assert scores[name] == pytest.approx((damped, damped - penalty))


@pytest.mark.parametrize("field", ["G", "H", "W"])
def test_inconsistent_reduction_is_rejected(field):
    """Changing the metric, a signed mode or the whitening must break replay."""
    data = _system()
    data[field][0][0] *= 2

    with pytest.raises(ValueError):
        reconstruct(data)


def test_scalar_cannot_stand_in_for_repeated_coordinates():
    """Reject a truncated vector before broadcasting can conceal the error."""
    data = _system()
    data["x"]["full"] = data["x"]["full"][:1]
    with pytest.raises(ValueError):
        reconstruct(data)


def test_transfer_uses_paired_mean_and_frozen_fallback():
    """On B, one large reversal can dominate the paired mean; all gates come from A."""
    batches = [dict(full=1.0, rest=2.0, base=v) for v in (1.5, 2.5, 3.5)]
    batches.append(dict(full=6.0, rest=2.0, base=4.5))
    pairs = {"native": ("full", "rest")}

    rows = [study.contrasts(loss, {"rest"}, pairs) for loss in batches]
    pooled = study.transfer_mean(rows)
    assert pooled["native"] > 0
    assert pooled["native_applied"] == mean(r["base"] - r["rest"] for r in batches)

    with pytest.raises(ValueError):
        study.transfer_mean(rows[:-1])


def test_uncertainty_band_is_closed_and_does_not_change_gate():
    """Test the loss tolerance and transfer eligibility independently."""
    band = 0.125
    outside = nextafter(band, 1.0)
    assert study.sign(-band, band) == study.sign(band, band) == 0
    assert study.sign(-outside, band) < 0 < study.sign(outside, band)

    base = dict(norm=1.0, model=0.0)
    candidate = dict(norm=2.0, model=0.0)
    passed = dict(ratio=True, model=True, loss=True, accepted=True, rejected_by=None)
    assert audit.verify_gate(passed, candidate, base, 1.0, 1.0)

    with pytest.raises(ValueError):
        audit.verify_gate(passed, candidate, base, nextafter(1.0, 2.0), 1.0)


def test_matched_totals_need_not_mean_retention():
    """Switch two disjoint sets while keeping the marginal frequencies fixed."""
    events = [(1, 0), (0, 1)] * 3
    changed = summary.transitions(events, [0, 1])
    assert changed["P"] == changed["S"]
    assert changed["retention"] == 0 < changed["incidence"]

    empty = summary.transitions([], [0, 1])
    assert empty["retention"] is None and empty["incidence"] is None
    with pytest.raises(ValueError):
        summary.transitions(events, [0])


def test_conservative_shift_requires_all_three_resolved_contrasts():
    """A correct shift can coexist with an incorrect strict order."""
    band = 0.125
    row = dict(A_T=0.5, A_D=-0.25, A_F=0.25, A_O=True)
    for score in ("m", "q"):
        row.update({f"{score}_{k}_safe": True for k in ("T", "D", "F_same_graph")})

        row[f"{score}_T"] = 1.0
        row[f"{score}_cross"] = False
    tied = dict(row, A_D=-band, A_T=row["A_F"] + band, A_O=False)
    disputed = dict(row, m_D_safe=False, q_D_safe=False)

    rows = [row, tied, disputed]
    results = summary.model_shifts("all", "P", rows, band)
    pooled = {
        r["screen"]: r for r in results if r["scope"] == "all" and r["model"] == "m"
    }

    assert pooled["all"]["n"] == len(rows)
    assert pooled["conservative"]["n"] == 1

    for result in pooled.values():
        assert result["direction_correct"] == result["n"]
        assert result["both_predicted"] == 0


def _observation() -> dict:
    """Build a matched reversal on A followed by the opposite order on B."""
    raw = dict(cell="example", seed=1, C=True, pass_full=True, pass_rest_F=True)

    raw.update(
        J=0.25, J_relative=0.1, J_recorded=0.25, A_native=-0.5, A_native_applied=-0.5
    )
    raw.update(A_r=0.25, A_R=0.5, A_F=0.25, A_D=-0.5, A_T=0.75)

    raw.update(B_r=-0.5, B_R=-0.25, B_F=-0.5, B_D=0.25, B_T=-0.75)
    raw.update(B_f0=-0.25, B_bF0=0.25, B_f0_applied=-0.25, B_bF0_applied=0.25)
    for model in ("m", "q"):
        for k in ("r", "R", "F", "D", "T", "F_same_graph"):
            raw[f"{model}_{k}"] = raw["A_F" if k == "F_same_graph" else f"A_{k}"]

    return raw


def test_fixed_primary_branch_retains_gate_failures_and_raw_transfer():
    """A failed gate changes the common sample and preserves the raw order on A and B."""
    band = 0.125
    raw = _observation()

    rejected = dict(
        raw, C=False, pass_full=False, A_native_applied=0.0, B_f0_applied=0.0
    )
    p, s = (study.threshold(r, band) for r in (raw, rejected))

    assert p["joint"] and s["joint"] and p["T_flip"] and s["T_flip"]
    assert p["regain"] and not s["regain"]

    counts = summary.subsets("all", [(p, s)], band)

    selected = {
        r["selection"]: r
        for r in counts
        if r["draw"] == "S" and r["branch"] == "regain"
    }

    assert selected["common_fixed_P"]["n"] == selected["own"]["n"] == 0
    fixed = selected["fixed_P"]

    assert fixed["n"] == fixed["excluded"] == 1
    assert fixed["B_f0_win"] == fixed["B_f0_applied_tie"] == fixed["n"]


def test_export_does_not_replace_a_directory_or_write_into_git(tmp_path):
    """Refuse unsafe destinations before opening any records."""
    with pytest.raises(FileExistsError):
        export(tmp_path, tmp_path)

    with pytest.raises(ValueError):
        export(tmp_path, tmp_path / ".git" / "results")


def test_missing_comparison_is_not_a_zero_error():
    """Exclude unavailable diagnostics while retaining the worst checkpoint and arm."""
    from off_block_hessian.analysis.sensitivity_models import _stats

    base = dict(cell="model", seed=7, step=10, arm="full")
    missing = dict(base, error=None)
    empty = _stats([missing], "error")
    assert empty["n"] == 0 and empty["median"] is None and empty["argmax"] is None

    worst = dict(base, step=30, error=0.5)
    sample = [dict(base, step=20, error=0.125), missing, worst]
    result = _stats(sample, "error")
    assert result["n"] == 2 and result["median"] == mean([0.125, 0.5])

    assert result["argmax"] == [worst[k] for k in ("cell", "seed", "step")]
    assert result["arm"] == worst["arm"] and result["max"] == worst["error"]


def test_joint_on_a_and_transfer_reversal_can_disagree() -> None:
    """The native gain belongs to the first event, the reversal on B to the second."""
    from off_block_hessian.analysis import comparisons as cmp

    band = 0.125
    for native, b_f in ((0.25, -0.5), (-0.25, 0.5)):
        raw = dict(_observation(), A_native=native, A_native_applied=native)
        raw.update(B_F=b_f, B_r=b_f, B_T=b_f - 0.25)
        classified = study.threshold(raw, band)

        a = cmp.Contrasts(native, raw["A_F"], raw["A_R"], raw["A_D"], 0, 0, native)
        assert a.joint(band) == (native < -band)
        assert classified["joint"] == (b_f < -band)
        assert classified["joint"] != a.joint(band)


def test_quartiles_interpolate_between_ordered_observations() -> None:
    """Check inclusive ranks for singletons and missing quartiles for empty samples."""
    values = [8.0, -3.0, 5.0, 12.0, 1.0, -2.0]
    for size in range(1, len(values) + 1):
        expected = np.quantile(values[:size], (0.25, 0.5, 0.75))
        assert summary.quartiles(values[:size]) == pytest.approx(expected)

    assert summary.quartiles([]) == [None, None, None]


def test_length_winner_separates_equal_steps_from_unresolved_loss() -> None:
    """The length comparison is exact; only the loss carries a closed band."""
    band = 0.125
    for sign in (-1, 1):
        length = sign * band / 2

        for loss in (-1.0, -band, 0.0, band, 1.0):
            assert study._length_winner(0.0, loss, band) == "equal"

        for loss in (-band, 0.0, band):
            assert study._length_winner(length, loss, band) == "tie"
        assert study._length_winner(length, -sign, band) == "longer"
        assert study._length_winner(length, sign, band) == "shorter"


def _encoded(row: Record) -> bytes:
    """Use the indentation and final newline of the measurement writer."""
    return (json.dumps(row, indent=2, allow_nan=False) + "\n").encode()


def _box(row: Record) -> Record:
    """Enclose a phase record with its canonical digest."""
    return dict(sha256=digest(row), record=row)


def _save(path: Path, row: Record) -> None:
    """Write one synthetic record in the format indicated by its suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix == ".jsonl":
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    else:
        path.write_bytes(_encoded(row))


def _inventory(root: Path) -> None:
    """Refresh the file inventory to isolate checks on the measurement receipts."""
    data = root / "data"
    inventory = data / "SHA256SUMS"
    files = [p for p in data.rglob("*") if p.is_file() and p != inventory]

    lines = [f"{sha(p.read_bytes())}  {p.relative_to(root)}\n" for p in files]
    inventory.write_text("".join(lines), encoding="ascii")


@pytest.fixture
def paired_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Express one matched checkpoint as a fresh run and as article tables."""
    local, paper = tmp_path / "run", tmp_path / "paper"
    folder = paper / "data/directions"
    job = local / "jobs/example/7"

    key = ("example", 7, 20)
    monkeypatch.setattr(study, "KEYS", (key,))
    monkeypatch.setattr(directions, "STEPS", (20,))
    name = "example_7_20"
    loss = {arm: 1.0 + i / 8 for i, arm in enumerate(study.ARMS)}

    common = dict(seed=7, step=20, capture_sha256="weights")
    common["state_and_rng_unchanged"] = True
    batches = {b: [loss] for b in directions.BATCHES[1:]}
    gates = {arm: dict(accepted=True) for arm in directions.GATED}

    a = dict(common, reads=[loss], gates=gates)
    b = dict(common, reads=batches, batches=list(batches))

    geo = dict(seeds=dict(coupling=100010, basis=200010))
    p: Record = dict(key=list(key), a=dict(a, geometry=geo), b=b)
    small = {draw: dict(G=[[i]]) for i, draw in enumerate(study.DRAWS, 1)}
    reduced = {d: sha(_encoded(row)) for d, row in small.items()}

    first = dict(key=name, capture="weights", measurements=digest([p["a"], p["b"]]))
    first.update(primary_sha=sha(_encoded(p)), reduced_sha=reduced["P"])
    inputs = dict(records=[first])
    freeze = dict(inputs_sha256=sha(_encoded(inputs)), utc="01")
    frozen = sha(_encoded(freeze))

    costs = dict(peak_cuda_allocated=2)
    receipt = dict(key=name, freeze=frozen, cost=costs)
    direct = dict.fromkeys(("ctrl_U", "full", "rest_F"), 1.0)
    seconds = {"P_" + arm: 0.125 for arm in direct}
    repeat = dict(losses={k: loss[k] for k in reversed(loss)}, spread=0.0)

    geo = dict(seeds=dict(coupling=300010, basis=400010), hvp=dict(extra=4))
    a.update(receipt, utc="02", geometry=geo, factors=dict(sha256="factors", bytes=8))
    a.update(P_direct=direct, extra_seconds=dict(seconds, S_ctrl_U=0.125), repeat=repeat)
    proposal = sha(_encoded(_box(a)))

    link = dict(step=20, A=proposal, small=reduced["S"], factors="factors")
    lock = _box(dict(files=[link], freeze=frozen, utc="03"))
    token = sha(_encoded(lock))
    b = dict(b, **receipt, utc="04", frozen_a_sha256=token, factors_sha256="factors")
    s = dict(key=list(key), a=a, b=b)

    parity = {batch: dict(theta=0.0, base=0.0) for batch in directions.BATCHES}
    final = dict(key=name, data=sha(_encoded(s)), reduced=reduced["S"], parity=parity)
    complete = dict(A=token, complete=True, entries=[final])

    counts = dict(pairs=1, physical_batches=5, CE=90, decisions=8)
    report = dict(freeze=frozen, input_sha_unchanged=True, records=[final])
    report.update(counts=counts, private_bytes=8)

    readback = dict(peak_cuda_allocated=5)
    ready = _box(dict(A=proposal, small=reduced["S"], cost_with_readback=readback))
    phases = dict(A=digest(a), B=digest(b), ready=ready)
    phases.update(P_A=sha(_encoded(p["a"])), P_B=sha(_encoded(p["b"])))

    run = dict(cell="example", seed=7, lock=lock, complete=complete)
    _save(folder / "paired/trajectories.jsonl", dict(run, steps={"20": phases}))
    _save(job / "trajectory.json", complete)
    _save(job / "A.json", lock)

    for phase, row in (("A", _box(a)), ("B", _box(b)), ("ready", ready)):
        _save(job / f"20-{phase}.json", row)

    for part, row in (("inputs", inputs), ("freeze", freeze), ("verified", report)):
        _save(folder / f"paired/{part}.json", row)
        target = "qc" if part == "verified" else "manifest"
        _save(local / target / f"{part}.json", row)

    trials: list[Record] = []
    for draw, state in (("P", p), ("S", s)):
        _save(folder / f"{draw}.jsonl", state)
        _save(folder / f"reduced/{draw}.jsonl", dict(key=list(key), system=small[draw]))

        _save(local / f"data/{draw}/{name}.json", state)
        _save(local / f"reduced/{draw}/{name}.json", small[draw])
        row = dict(loss, cell="example", seed=7, step=20, draw=draw)
        row.update({arm + "_applied": loss[arm] for arm in gates})
        trials.extend(dict(row, batch=batch) for batch in directions.BATCHES)

    write_rows(folder / "trials.csv", trials)
    _inventory(paper)
    return local, paper


def test_local_and_published_pairs_agree(paired_roots):
    """Compare measurements, reduced systems and the separate readback memory peak."""
    local, paper = paired_roots
    observed = sensitivity_inputs.read(local)
    assert observed == sensitivity_inputs.read(paper)

    assert observed[2]["peak_bytes"] == 5
    assert observed[2]["theta_base_checks"] == 10


@pytest.mark.parametrize("field", ["P_A", "P_B", "A", "B"])
def test_published_phase_must_match_source(paired_roots, field):
    """Reject a substituted source digest even with an updated outer inventory."""
    _, paper = paired_roots
    path = paper / "data/directions/paired/trajectories.jsonl"
    run = json.loads(path.read_bytes())

    run["steps"]["20"][field] = digest("changed")
    _save(path, run)
    _inventory(paper)
    with pytest.raises(ValueError):
        sensitivity_inputs.read(paper)


@pytest.mark.parametrize(
    "name", ["jobs/example/7/20-A.json", "reduced/P/example_7_20.json"]
)
def test_local_receipts_bind_file_bytes(paired_roots, name):
    """Reformatting a committed file preserves its values but changes its digest."""

    local, _ = paired_roots
    path = local / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        sensitivity_inputs.read(local)


def test_local_transfer_must_match_the_observation(paired_roots):
    """An internally consistent transfer still has to match the joint measurement."""
    local, _ = paired_roots
    path = local / "jobs/example/7/20-B.json"
    b = json.loads(path.read_bytes())["record"]
    b["reads"]["B1"][0]["full"] += 1

    _save(path, _box(b))
    with pytest.raises(ValueError):
        sensitivity_inputs.read(local)


def test_local_reduction_must_be_a_regular_input(paired_roots):
    """Reject a link to the original bytes even when the file digest still agrees."""
    local, _ = paired_roots
    path = local / "reduced/S/example_7_20.json"
    moved = path.rename(local / "system.json")
    path.symlink_to(moved)

    with pytest.raises(ValueError):
        sensitivity_inputs.read(local)


def test_local_size_limit_covers_the_whole_run(tmp_path):
    """Account for earlier records when checking the size of a later file."""
    source = sensitivity_inputs._Directory(tmp_path, remaining=5)
    for name in ("first", "second"):
        (tmp_path / name).write_bytes(b"{}\n")

    assert source.read("first") == b"{}\n"
    with pytest.raises(ValueError):
        source.read("second")


def test_published_losses_must_match_the_phase_records(paired_roots):
    """Reject a changed applied loss after refreshing the outer inventory."""
    import csv

    _, paper = paired_roots
    path = paper / "data/directions/trials.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    rows[-1]["full_applied"] = "0.0"
    path.unlink()
    write_rows(path, rows)
    _inventory(paper)

    with pytest.raises(ValueError):
        sensitivity_inputs.read(paper)
