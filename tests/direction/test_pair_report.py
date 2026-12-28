"""Check paired geometry, admission denominators and receipt validation."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from off_block_hessian.analysis import direction_pair_report as report
from off_block_hessian.analysis.direction_pairs import GROUPS, PAIRS, check_geometry
from off_block_hessian.analysis.directions import BAND, Row
from off_block_hessian.records.integrity import checksum, digest


def geometry() -> tuple[Row, Row]:
    """Use a large first diagonal block so raw mass and coupling rank different pairs."""
    diag = {key: 100.0 if i == 0 else 1.0 for i, key in enumerate(GROUPS)}
    raw = [
        dict(pair=list(pair), value=4.0 if "stem" in pair else 1.0) for pair in PAIRS
    ]

    coupling = [
        dict(pair=list(pair), value=0.2 if "stem" in pair else 1.0) for pair in PAIRS
    ]
    diagonal = sum(v * v for v in diag.values())
    mass = 2 * (5 * 4.0 + 10 * 1.0)

    phi, sep = mass / (diagonal + mass), 1 - diagonal / sum(diag.values()) ** 2
    p = dict(coupling=coupling, selected_pairs=[list(pair) for pair in PAIRS[5:8]])
    p["residual_norms"] = dict(full=2.0, off=1.0, rest=1.0)
    m = dict(deepcopy(p), diag_frob=diag, offdiag_sq=raw)
    m["selected_pairs"] = [list(pair) for pair in PAIRS[:3]]

    m.update(phi=phi, phi_sep=sep, margin=sep - phi)

    return p, m


def test_reconstruction_detects_changes_to_either_map() -> None:
    """Reject incorrect fractions, rankings and scores in either construction."""
    check_geometry(*geometry())
    for key in ("phi", "phi_sep", "margin"):
        p, m = geometry()
        m[key] += 0.01

        with pytest.raises(ValueError):
            check_geometry(p, m)

    for which in (0, 1):
        pair = geometry()
        pair[which]["selected_pairs"].reverse()
        with pytest.raises(ValueError):
            check_geometry(*pair)

    p, m = geometry()
    m["offdiag_sq"][2]["value"] *= 2
    with pytest.raises(ValueError):
        check_geometry(p, m)

    p, m = geometry()
    p["coupling"][4]["value"] += 0.02
    with pytest.raises(ValueError):
        check_geometry(p, m)


def _outcome(admitted: bool, hit: bool) -> Row:
    """Make one endpoint outcome with independent admission and loss preference."""
    row: Row = dict(event=hit, AA_r=admitted, reverse=False, unresolved=False)
    row.update(model_r=-1.0, A_r=1.0 if hit else -1.0, q_event=hit, q_opposite=hit)
    row.update(head_pairs=0, rank=7, order=False, all_four=False)

    row.update(
        rest_both=False, full_both=False, native=1.0, signed=True, undamped_r=-0.3
    )
    return row


def test_admitted_denominators_are_distinct_from_common_support() -> None:
    """Keep outcomes on each rule's admitted subset distinct from their intersection."""
    both_admitted = True, True, True, False
    p_admitted = True, False, True, True
    m_admitted = False, True, False, True
    examples = both_admitted, p_admitted, m_admitted

    rows = []
    for step, (ap, am, xp, xm) in enumerate(examples):
        row = dict(cell="example", seed=1, step=step, overlap=1, same_order=False)
        for tag, outcome in [("P_", _outcome(ap, xp)), ("M_", _outcome(am, xm))]:
            row.update({tag + name: v for name, v in outcome.items()})

        rows.append(row)

    summary = report.describe(rows)
    assert summary["primary"] == dict(
        n=3, P=2, M=2, both=1, lost=1, new=1, neither=0, agree=1
    )
    assert summary["P"]["AA_event"] == 2 and summary["M"]["AA_event"] == 1

    assert (
        summary["common_admitted"]["n"] == 1 and summary["common_admitted"]["lost"] == 1
    )
    assert summary["P"]["trajectories"] == summary["M"]["trajectories"] == 1

    rows[0]["M_AA_r"] = False
    assert report.describe(rows)["common_admitted"]["n"] == 0


def test_missing_or_unverified_series_is_not_a_zero_result(tmp_path: Path) -> None:
    """Require a passing verification receipt before summarising a series."""
    with pytest.raises((ValueError, FileNotFoundError)):
        report.load_records(tmp_path, tmp_path)

    (tmp_path / "verified.json").write_text(
        json.dumps({"qc": "FAIL"}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        report.load_records(tmp_path, tmp_path)


def test_frozen_sources_are_read_from_the_external_snapshot(tmp_path: Path) -> None:
    """Verify sources as data and reject a same-size alteration to the frozen file."""
    series = tmp_path / "series"
    series.mkdir()
    source = tmp_path / "src" / "saved.py"
    source.parent.mkdir()

    source.write_bytes(b"not Python\n")

    files = {source.name: dict(bytes=source.stat().st_size, sha256=checksum(source))}
    freeze = dict(rule="mass", phase="A", drawset="primary", band=BAND)
    freeze["sources"] = dict(files=files, n_files=len(files), sha256=digest(files))

    inputs = {
        "reference": tmp_path / "reference.json",
        "protocol": tmp_path / "PROTOCOL.md",
    }
    inputs["inputs"] = series / "inputs.json"

    for name, path in inputs.items():
        path.write_bytes(b"{}\n")
        freeze[name + "_sha256"] = checksum(path)

    path = series / "freeze.json"
    path.write_text(json.dumps(freeze), encoding="utf-8")
    verified = dict(freeze_sha256=checksum(path))
    report._check_freeze(tmp_path, series, verified)

    source.write_bytes(b"not python\n")
    with pytest.raises(ValueError):
        report._check_freeze(tmp_path, series, verified)
