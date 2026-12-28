"""Verify mass-ranked proposals against their coupling-ranked partners on batch A."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from off_block_hessian.analysis import direction_pair_report as report
from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.analysis import directions as study

from . import article
from .article import Record, State
from .integrity import digest, require, sha
from .mass_recovery import chronology, verify_recovery
from .mass_tables import verify_tables

# The original measurement snapshot binds each source name, size and digest.
_SOURCES_SHA256 = "b69dc32530ab079a1e50b075e322e35842b65bb46405f0dc246f685acb6d6176"


def _unique(fields: list[tuple[str, Any]]) -> Record:
    """Reject repeated labels before indexing the consolidated receipts."""
    record = dict(fields)
    require(len(record) == len(fields), "Duplicate field in mass audit records")
    return record


def _sources(sources: Record) -> None:
    """Match the complete source manifest to the original measurement snapshot."""
    files = sources["files"]
    require(bool(files) and len(files) == sources["n_files"], "Incomplete source list")
    valid = digest(files) == sources["sha256"] == _SOURCES_SHA256
    require(valid, "Changed measurement source manifest")


def _freeze(root: Path, verified: Record) -> tuple[Record, Record, Record]:
    """Authenticate the study design, reference measurements and input receipts."""
    data = article.read_data(root, "directions/mass/series/freeze.json")
    require(verified["qc"] == "PASS", "Unverified mass-ranked series")
    require(sha(data) == verified["freeze_sha256"], "Changed measurement design")

    freeze = json.loads(data)
    design = freeze["rule"], freeze["phase"], freeze["drawset"], freeze["band"]
    require(design == ("mass", "A", "primary", study.BAND), "Wrong selection protocol")
    _sources(freeze["sources"])

    inventory = json.loads(article.read_data(root, "provenance/provenance.json"))
    protocols = inventory["originals"]["staged_protocols"]
    refs = article.read_data(root, "directions/mass/design/reference.json")
    inputs = article.read_data(root, "directions/mass/series/inputs.json")

    require(protocols["protocols/M-mass.md"] == freeze["protocol_sha256"], "Changed mass protocol")
    require(sha(refs) == freeze["reference_sha256"], "Changed mass reference")
    require(sha(inputs) == freeze["inputs_sha256"], "Changed mass inputs")
    return freeze, json.loads(refs), json.loads(inputs)


def _roster(freeze: Record, verified: Record, refs: Record, inputs: Record) -> None:
    """Check the registered order of checkpoints in each independent receipt."""
    expected = [pairs.label(*key) for key in pairs.keys()]
    for roster in (freeze["roster"], refs, inputs, verified["readbacks"]):
        require(list(roster) == expected, "Unpaired mass-ranked checkpoints")


def _primary(
    key: State, ref: Record, proposal: Record, capture: Record, inventory: str
) -> None:
    """Match the saved proposal, state and inventory to the original trial on A."""
    checksum = sha(article.record_bytes(proposal))
    same = checksum == ref["A_sha256"] and proposal == ref["A"]

    require(same, f"Changed original A measurement: {key}")
    info = capture["states"][str(key[2])]
    fields = "manifest_sha256", "gradient_sha256", "step_sha256", "capture_sha256"
    for field in fields:
        require(info[field] == ref[field], f"Changed {field}: {key}")

    source = capture["provenance"]
    require(source["code_sha256"] == proposal["source_sha256"], f"Wrong source: {key}")
    valid = inventory == source["input_sha256"] == ref["inventory_sha256"]
    require(valid, f"Wrong inventory: {key}")


def _batch(name: str, ref: Record, recorded: Record, inputs: Record) -> None:
    """Check that both selection rules used the same saved state and ordered batch."""
    capture = ref["capture_sha256"]
    require(capture == recorded["capture"], f"Changed state: {name}")

    batch = recorded["batches"]["A"]
    expected = dict(capture_sha256=capture, x=batch["x"], y=batch["y"])
    require(inputs == expected, f"Different construction batch: {name}")


def _references(root: Path, refs: Record, inputs: Record) -> None:
    """Join primary measurements to their captures, inventories and batch digests."""
    primary = article.paired_states(root, "P")
    raw = article.read_data(root, "directions/paired/inputs.json")
    entries = json.loads(raw)["records"]

    ledger = {row["key"]: row for row in entries}
    require(len(ledger) == len(entries), "Duplicate primary inputs")
    rows = article.json_rows(root, "directions/primary/captures.jsonl")
    captures = {(r["cell"], r["seed"]): r["capture"] for r in rows}
    require(len(captures) == len(rows), "Duplicate primary captures")

    raw = article.read_data(root, "directions/primary/inventories.json")
    inventories = json.loads(raw, object_pairs_hook=_unique)
    hashes = {k: sha(article.record_bytes(v)) for k, v in inventories.items()}

    for key in pairs.keys():
        cell, seed, _ = key
        name = pairs.label(*key)
        require(key in primary and name in ledger, f"Missing primary input: {name}")

        saved = (cell, seed) in captures and cell in hashes
        require(saved, f"Missing capture or inventory: {name}")
        _primary(key, refs[name], primary[key]["a"], captures[cell, seed], hashes[cell])
        _batch(name, refs[name], ledger[name], inputs[name])


def _readback(
    key: State, ref: Record, verified: Record, proposal: Record, ready: Record
) -> Record:
    """Follow the verification receipt through the readback to the saved proposal."""
    name = pairs.label(*key)
    readback = sha(article.record_bytes(ready))

    require(readback == verified["readbacks"][name], f"Changed readback: {name}")
    measurement = sha(article.record_bytes(proposal))
    require(measurement == ready["sha256"], f"Changed measurement: {name}")

    frozen = proposal["freeze_sha256"] == verified["freeze_sha256"]
    require(frozen, f"Wrong design: {name}")
    pairs.validate_pair(*key, ref, proposal)

    factors = proposal["factors"]["sha256"]
    hashes = dict(data=measurement, readback=readback, factors=factors)
    row = dict(cell=key[0], seed=key[1], step=key[2], name=name, hashes=hashes)
    row.update(P=ref["A"], M=proposal, reference=ref)
    return dict(row, readback=ready["readback"], ready_utc=ready["utc"])


def _records(root: Path, refs: Record, verified: Record, start: str) -> list[Record]:
    """Verify each readback in sequence and isolate the extra reverse reading."""
    proposals = article.mass_states(root)
    raw = article.read_data(root, "directions/mass/readbacks.json")
    readbacks = json.loads(raw, object_pairs_hook=_unique)

    require(proposals.keys() == set(pairs.keys()), "Unexpected mass-ranked proposals")
    require(readbacks.keys() == refs.keys(), "Unexpected mass-ranked readbacks")
    records: list[Record] = []

    for key in pairs.keys():
        name = pairs.label(*key)
        proposal = proposals[key]
        row = _readback(key, refs[name], verified, proposal, readbacks[name])

        chronology(start, proposal["started"], proposal["finished"], row["ready_utc"])
        report._check_reverse(proposal, not records)
        records.append(row)
        start = row["ready_utc"]

    return records


def verify_mass(root: Path) -> dict[str, int]:
    """Verify the mass rule on batch A and count its separate audit records."""
    verified = json.loads(article.read_data(root, "directions/mass/series/verified.json"))
    freeze, refs, inputs = _freeze(root, verified)
    _roster(freeze, verified, refs, inputs)

    _references(root, refs, inputs)
    records = _records(root, refs, verified, freeze["utc"])
    counts = verify_recovery(root, records)
    verify_tables(root, records, counts["mass_prefix"], verified["freeze_sha256"])

    counts.update(
        mass_readbacks=len(records), mass_sources=freeze["sources"]["n_files"]
    )
    return counts
