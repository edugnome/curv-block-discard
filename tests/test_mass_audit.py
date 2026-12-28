"""Check mass-ranked receipts and the continuity of synthetic block probes."""

import json
from copy import deepcopy
from itertools import combinations

import pytest

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.records import mass_audit, mass_recovery, mass_tables
from off_block_hessian.records.integrity import digest, sha
from off_block_hessian.records.mass_recovery import verify_trace
from tests.direction.test_pair_analysis import synthetic_pair


def _trace(widths, chunks):
    """Record one counter increment per sign, continuing across block boundaries."""
    offset = 0
    blocks = []
    pairs = [(g, g) for g in widths] + list(combinations(widths, 2))

    for left, right in pairs:
        requests = []

        for count in chunks:
            request = dict(begin=offset, dim=widths[right], chunk=count, oom=0)
            offset += count * widths[right]
            requests.append(dict(request, end=offset))

        block = dict(pair=[left, right], requests=requests, chunk=chunks[1])
        value = widths[left] * widths[right]
        blocks.append(dict(block, drawn=sum(chunks), value=value, post_oom=0))

    raw = [
        dict(pair=[v, w], value=widths[v] * widths[w]) for v, w in combinations(widths, 2)
    ]
    return dict(attempts=blocks, geometry=dict(diag_frob=widths, offdiag_sq=raw))


@pytest.mark.parametrize("chunks", [(1, 4, 2), (1, 3, 3), (1, 6)])
def test_calibration_counts_towards_each_block_budget(chunks):
    """Each block draws the full budget in the source space, including calibration."""
    widths = dict(v=2, w=5)
    trace = _trace(widths, chunks)
    signs = sum(chunks) * (widths["v"] + 2 * widths["w"])

    assert verify_trace(trace, widths, sum(chunks)) == signs


@pytest.mark.parametrize("field", ["begin", "end", "dim", "oom"])
def test_corrupt_request_breaks_the_stream(field):
    """A gap, overlap, wrong source width or failed draw invalidates a block."""
    widths = dict(v=2, w=5)
    trace = _trace(widths, (1, 4, 2))
    trace["attempts"][1]["requests"][0][field] += 1

    with pytest.raises(ValueError):
        verify_trace(trace, widths, 7)


def test_missing_last_draw_invalidates_an_otherwise_contiguous_stream():
    """The request log must account for every probe in the reported total."""
    widths = dict(v=2, w=5)
    chunks = (1, 4, 2)
    trace = _trace(widths, chunks)
    trace["attempts"][-1]["requests"].pop()

    with pytest.raises(ValueError):
        verify_trace(trace, widths, sum(chunks))


def test_equal_width_blocks_cannot_exchange_draws():
    """Block order matters even when dimensions and estimated norms coincide."""
    widths = dict(v=2, w=2)
    trace = _trace(widths, (1, 4, 2))
    first, second = trace["attempts"][:2]
    first["pair"], second["pair"] = second["pair"], first["pair"]

    with pytest.raises(ValueError):
        verify_trace(trace, widths, 7)


def test_same_probe_count_does_not_permit_rechunking():
    """A shorter second batch may change signs even when offsets still join."""
    widths = dict(v=3, w=2)
    trace = _trace(widths, (1, 3, 3))
    trace["attempts"][0]["chunk"] = 4

    with pytest.raises(ValueError):
        verify_trace(trace, widths, 7)


@pytest.mark.parametrize("index", [0, -1])
def test_trace_must_reconstruct_the_recorded_block_norms(index):
    """Compare a squared estimate to a diagonal norm or an off-diagonal mass."""
    widths = dict(v=3, w=2)
    trace = _trace(widths, (1, 3, 3))
    trace["attempts"][index]["value"] += 1

    with pytest.raises(ValueError):
        verify_trace(trace, widths, 7)


def _time(second):
    """Place all stages on a common UTC clock."""
    return f"2023-01-01T00:00:{second:02d}+00:00"


def _probe_log(geometry):
    """Record the same scores and continuous probe stream before and during retry."""
    widths = mass_recovery._WIDTHS
    trace = _trace(widths, (1, mass_recovery._PROBES - 1))
    scores = ("offdiag_sq", "diag_frob", "coupling", "selected_pairs", "residual_norms")
    fields = (*scores, "phi", "phi_sep", "margin")

    trace["geometry"] = {key: geometry[key] for key in fields}
    masses = {tuple(r["pair"]): r["value"] for r in geometry["offdiag_sq"]}
    for block in trace["attempts"]:
        left, right = block["pair"]

        if left == right:
            block["value"] = geometry["diag_frob"][left] ** 2
        else:
            block["value"] = masses[left, right]
    return trace


def _attempts():
    """Construct an unchanged prefix, a drift rejection and a fresh accepted retry."""
    key = "example", 2, 3
    name = pairs.label(*key)
    ref, m = synthetic_pair(key)
    m.update(freeze_sha256="protocol", started=_time(7), finished=_time(9))

    m["factors"] = dict(name="accepted", sha256="new")
    rejected = deepcopy(m)
    rejected.update(started=_time(2), finished=_time(3), cost=dict(seconds=1))
    rejected["factors"] = dict(name="discarded", sha256="old")

    geometry = rejected["geometry"]
    geometry["coupling"][0]["value"] += 0.25
    geometry["offdiag_sq"][0]["value"] = 0.75**2
    mass = 2 * sum(r["value"] for r in geometry["offdiag_sq"])
    diagonal = sum(v**2 for v in geometry["diag_frob"].values())

    geometry["phi"] = mass / (diagonal + mass)
    geometry["margin"] = geometry["phi_sep"] - geometry["phi"]
    prefix = dict(name="earlier", hashes={"data": "unchanged"}, ready_utc=_time(1))
    row = dict(name=name, cell=key[0], seed=key[1], step=key[2])
    return [prefix, dict(row, P=ref["A"], M=m, reference=ref)], rejected


def _recovery_files(rows, rejected):
    """Build the diagnostic, retry trace and independent recovery totals."""
    prefix, row = rows
    name, m = row["name"], row["M"]
    trace = _probe_log(m["geometry"])
    valid = dict(passed=True)

    diagnostic = dict(trace, key=name, reference=m["P_sha256"], oom=0)
    diagnostic.update(start=_time(5), finish=_time(6), cost=dict(seconds=1))
    diagnostic["gradient"] = dict(loss=valid, gradient=valid)
    diagnostic["failed"] = sha((json.dumps(rejected) + "\n").encode())

    logged = dict(trace, name=name, P_sha256=m["P_sha256"], utc=_time(8))
    logged["geometry"] = dict(trace["geometry"])
    del logged["geometry"]["residual_norms"]
    failure = dict(key=name, utc=_time(4), error="ValueError", reason="probe drift")

    last = trace["attempts"][-1]["requests"][-1]["end"]
    table = dict(status="PASS", unchanged_prefix=1, rejected=1, recovered_key=name)
    table.update(untouched_completed=0, traced_states=1, verified_offsets=[last])
    table.update(probe_blocks=2 * len(trace["attempts"]), ranking_changed_from_rejected=False)

    table.update(diagnostic_max_abs_vs_P=0, max_abs_retry_vs_diagnostic=0)
    table.update(rejected_attempt_seconds=1, probe_only_seconds=1)
    drift = dict(n=1, over_band=1, max_score_error=0.25)
    files: dict[str, object] = {"checks/prefix.json": {prefix["name"]: dict(prefix["hashes"])}}
    files["checks/summary.json"] = dict(unverified=drift)

    files["checks/failure.json"] = failure
    files["checks/rejected.json"] = rejected
    files["series/score-only.json"] = diagnostic
    files["traces.jsonl"] = [logged]
    return {**files, "tables/recovery.json": table}


def _store(root, member, payload):
    """Write synthetic observations in the corresponding tabular or object format."""
    path = root / "data" / "directions" / member
    path.parent.mkdir(parents=True, exist_ok=True)

    records = payload if path.suffix == ".jsonl" else [payload]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _recover(root, rows, files):
    """Check the complete synthetic recovery log against its independent totals."""
    for member, payload in files.items():
        _store(root, f"mass/{member}", payload)
    return mass_recovery.verify_recovery(root, rows)


def test_recovery_keeps_prefix_failure_and_retry_distinct(tmp_path):
    """Preserve earlier successes and distinguish failed attempts from retries."""
    rows, rejected = _attempts()
    files = _recovery_files(rows, rejected)
    assert _recover(tmp_path, rows, files)["mass_prefix"] == 1

    changed = deepcopy(rows)
    changed[0]["hashes"]["data"] = "replacement"
    with pytest.raises(ValueError):
        _recover(tmp_path, changed, files)

    changed = deepcopy(rows)
    changed[1]["M"] = rejected
    with pytest.raises(ValueError):
        _recover(tmp_path, changed, files)

    rows[1]["M"]["factors"]["sha256"] = rejected["factors"]["sha256"]
    with pytest.raises(ValueError):
        _recover(tmp_path, rows, files)


def test_recovery_requires_matching_diagnosis_before_retry(tmp_path):
    """The probe-only diagnosis must refer to the failure and precede the retry."""
    rows, rejected = _attempts()
    files = _recovery_files(rows, rejected)
    diagnostic = files["series/score-only.json"]

    diagnostic["failed"] = "unrelated"
    with pytest.raises(ValueError):
        _recover(tmp_path, rows, files)

    files = _recovery_files(rows, rejected)
    files["series/score-only.json"]["finish"] = _time(8)
    with pytest.raises(ValueError):
        _recover(tmp_path, rows, files)


@pytest.mark.parametrize("names", [(), ("retry", "retry"), ("other",), ("retry", "extra")])
def test_exactly_one_trace_per_continuation(tmp_path, names):
    """Reject omissions, repeated traces and traces from another checkpoint."""
    rows, rejected = _attempts()
    files = _recovery_files(rows, rejected)
    (trace,) = files["traces.jsonl"]

    files["traces.jsonl"] = [trace if n == "retry" else dict(trace, name=n) for n in names]
    with pytest.raises(ValueError):
        _recover(tmp_path, rows, files)


def _receipt_sha(record):
    """Compute the expected digest before packing a receipt into a JSON table."""
    return sha((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())


def test_readbacks_bind_the_registered_mass_proposal(tmp_path, monkeypatch):
    """Both the readback and the proposal must reproduce the registered bytes."""
    key = "example", 2, 3
    name = pairs.label(*key)
    ref, proposal = synthetic_pair(key)

    proposal.update(freeze_sha256="design", started=_time(1), finished=_time(2))
    proposal["factors"] = dict(sha256="factors")
    proposal["reverse_qc"] = dict(reversed(proposal["reads"][0].items()))
    ready = dict(sha256=_receipt_sha(proposal), utc=_time(3), readback={})
    verified = dict(freeze_sha256="design", readbacks={name: _receipt_sha(ready)})

    monkeypatch.setattr(pairs, "keys", lambda: [key])
    _store(tmp_path, "M.jsonl", [dict(key=key, a=proposal)])
    _store(tmp_path, "mass/readbacks.json", {name: ready})
    records = mass_audit._records(tmp_path, {name: ref}, verified, _time(0))
    assert records[0]["hashes"]["data"] == ready["sha256"]

    _store(tmp_path, "M.jsonl", [dict(key=key, a=dict(proposal, finished=_time(3)))])
    with pytest.raises(ValueError):
        mass_audit._records(tmp_path, {name: ref}, verified, _time(0))

    _store(tmp_path, "M.jsonl", [dict(key=key, a=proposal)])
    _store(tmp_path, "mass/readbacks.json", {name: dict(ready, utc=_time(4))})
    with pytest.raises(ValueError):
        mass_audit._records(tmp_path, {name: ref}, verified, _time(0))


def test_primary_input_joins_capture_and_inventory(tmp_path, monkeypatch):
    """Bind P to its capture, inventory and construction minibatch by checkpoint."""
    key = "example", 2, 3
    name = pairs.label(*key)
    a = dict(source_sha256="code", capture_sha256="state")

    inventory = dict(split="train", classes=["α", "β"])
    source = dict(code_sha256="code", input_sha256=_receipt_sha(inventory))
    state = dict(manifest_sha256="manifest", step_sha256="step")
    state.update(gradient_sha256="gradient", capture_sha256="state")
    capture = dict(states={"3": state}, provenance=source)

    row = dict(cell=key[0], seed=key[1], capture=capture)
    _store(tmp_path, "primary/captures.jsonl", [row])
    _store(tmp_path, "primary/inventories.json", {key[0]: inventory})
    ref = dict(state, A=dict(a), A_sha256=_receipt_sha(a), inventory_sha256=source["input_sha256"])

    batch = dict(x="images", y="labels")
    entry = dict(key=name, capture="state", batches={"A": batch})
    _store(tmp_path, "paired/inputs.json", dict(records=[entry]))
    inputs = {name: dict(batch, capture_sha256="state")}

    monkeypatch.setattr(pairs, "keys", lambda: [key])
    _store(tmp_path, "P.jsonl", [dict(key=key, a=a, b={})])
    mass_audit._references(tmp_path, {name: ref}, inputs)

    _store(tmp_path, "primary/captures.jsonl", [row, row])
    with pytest.raises(ValueError):
        mass_audit._references(tmp_path, {name: ref}, inputs)

    _store(tmp_path, "primary/captures.jsonl", [row])
    changed = dict(inventory, classes=["β", "α"])
    _store(tmp_path, "primary/inventories.json", {key[0]: changed})
    with pytest.raises(ValueError):
        mass_audit._references(tmp_path, {name: ref}, inputs)


def test_original_snapshot_binds_source_manifest_and_count(monkeypatch):
    """A reissued digest for a different source list fails the original comparison."""
    files = {"measurement.py": dict(bytes=5, sha256=sha(b"trial"))}
    snapshot = dict(files=files, n_files=1, sha256=digest(files))
    monkeypatch.setattr(mass_audit, "_SOURCES_SHA256", snapshot["sha256"])

    mass_audit._sources(snapshot)
    with pytest.raises(ValueError):
        mass_audit._sources(dict(snapshot, n_files=2))

    files["measurement.py"]["sha256"] = sha(b"other")
    with pytest.raises(ValueError):
        mass_audit._sources(dict(snapshot, sha256=digest(files)))


def test_factor_checks_bind_auditor_and_continuation(tmp_path, monkeypatch):
    """Verify the auditor identity separately from its continuation transcript."""
    source = sha(b"auditor")
    monkeypatch.setattr(mass_tables, "_AUDIT_SHA256", source)
    records = [dict(key="first"), dict(key="retry")]

    tail = sha((json.dumps(records[1]) + "\n").encode())
    checks = dict(records=records, source_sha256=source, tail_output_sha256=tail)
    member = "mass/checks/factor-checks.json"
    _store(tmp_path, member, checks)
    assert mass_tables._factor_rows(tmp_path, 1) == records

    for field in ("source_sha256", "tail_output_sha256"):
        _store(tmp_path, member, {**checks, field: sha(b"changed")})
        with pytest.raises(ValueError):
            mass_tables._factor_rows(tmp_path, 1)


def test_mass_design_checks_the_protocol_identity(tmp_path, monkeypatch):
    """The registered design and the independent protocol inventory must agree."""
    monkeypatch.setattr(mass_audit, "_sources", lambda _: None)
    files = {"design/reference.json": {"a": 1}, "series/inputs.json": {"b": 2}}
    for member, content in files.items():
        _store(tmp_path, f"mass/{member}", content)

    frozen = dict(rule="mass", phase="A", drawset="primary", band=mass_audit.study.BAND)
    protocol = sha(b"prospective design")
    frozen.update(sources={}, protocol_sha256=protocol)

    mass = tmp_path / "data/directions/mass"
    frozen["reference_sha256"] = sha((mass / "design/reference.json").read_bytes())
    frozen["inputs_sha256"] = sha((mass / "series/inputs.json").read_bytes())

    _store(tmp_path, "mass/series/freeze.json", frozen)
    receipt = dict(qc="PASS", freeze_sha256=sha((mass / "series/freeze.json").read_bytes()))
    folder = tmp_path / "data/provenance"
    folder.mkdir()
    source = folder / "provenance.json"

    for value in (protocol, sha(b"a different design")):
        identities = {"protocols/M-mass.md": value}
        source.write_text(json.dumps({"originals": {"staged_protocols": identities}}))

        if value == protocol:
            assert mass_audit._freeze(tmp_path, receipt)[0] == frozen
        else:
            with pytest.raises(ValueError, match="protocol"):
                mass_audit._freeze(tmp_path, receipt)
