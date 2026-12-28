"""Reconcile the interrupted mass-ranked series with the probe log and the retry."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from itertools import combinations
from math import isfinite, sqrt
from pathlib import Path

from off_block_hessian.analysis import direction_pairs as pairs

from .article import Record, json_rows, read_data
from .integrity import require, sha

# Only the ResNet-50/CUB continuation recorded individual probe requests.
_PARAMETERS = (9_536, 215_808, 1_219_584, 7_098_368, 14_964_736, 409_800)
_WIDTHS = dict(zip(pairs.GROUPS, _PARAMETERS, strict=True))
_PROBES = 10


def chronology(*events: str) -> None:
    """Require ordered UTC instants, including across a readback and the next start."""
    times = [datetime.fromisoformat(event) for event in events]
    require(all(t.tzinfo == UTC for t in times), "Expected UTC measurement times")
    require(times == sorted(times), f"Out-of-order measurement times: {events}")


def _advance(block: Record, width: int, budget: int, offset: int) -> int:
    """Count the calibration draw once, then require full chunks until the last."""
    chunk = block["chunk"]
    require(type(chunk) is int and 0 < chunk <= budget, "Invalid probe chunk")
    require(block["post_oom"] == 0, "Allocation failure during block estimation")

    remaining = budget
    for i, request in enumerate(block["requests"]):
        count = 1 if i == 0 else min(remaining, chunk)
        size = request["chunk"], request["dim"]
        require(count > 0 and size == (count, width), "Incorrect probe shape")

        end = request["end"]
        valid = request["begin"] == offset and type(end) is int and end > offset
        require(valid and request["oom"] == 0, "Interrupted probe stream")
        offset = end
        remaining -= count

    require(remaining == 0 and block["drawn"] == budget, "Incorrect probe budget")
    return offset


def verify_trace(trace: Record, widths: dict[str, int], probes: int) -> int:
    """Check the ordered block draws and recover the final generator offset."""
    valid = all(type(w) is int and w > 0 for w in widths.values())
    require(bool(widths) and valid, "Expected non-empty parameter groups")
    require(type(probes) is int and probes > 0, "Invalid probe budget")

    blocks = trace["attempts"]
    order = [(g, g) for g in widths] + list(combinations(widths, 2))
    require([tuple(b["pair"]) for b in blocks] == order, "Unexpected probe order")
    geometry = trace["geometry"]
    require(geometry["diag_frob"].keys() == widths.keys(), "Wrong diagonal groups")

    offset = 0
    raw = []
    for block in blocks:
        left, right = block["pair"]

        offset = _advance(block, widths[right], probes, offset)
        value = block["value"]
        require(isfinite(value) and value >= 0, "Invalid squared block norm")

        if left != right:
            raw.append(dict(pair=block["pair"], value=value))
            continue

        norm = geometry["diag_frob"][left]
        require(isfinite(norm) and norm > 0, "Invalid diagonal norm")
        error = abs(sqrt(value) - norm)
        require(error <= 1e-12 * max(1, norm), "Incorrect diagonal block norm")

    require(raw == geometry["offdiag_sq"], "Off-diagonal estimates changed")
    return offset


def _rejection(root: Path, retry: Record, diagnostic: Record) -> Record:
    """Identify the failed attempt and reproduce its rejection by the paired check."""
    raw = read_data(root, "directions/mass/checks/rejected.json")
    require(sha(raw) == diagnostic["failed"], "Diagnostic refers to another attempt")
    rejected = json.loads(raw)
    accepted = retry["M"]

    for field in ("freeze_sha256", "capture_sha256", "P_sha256"):
        require(rejected[field] == accepted[field], f"Changed retry input: {field}")
    for field in ("name", "sha256"):
        fresh = rejected["factors"][field] != accepted["factors"][field]
        require(fresh, "Rejected factors reused on retry")

    key = retry["cell"], retry["seed"], retry["step"]
    summary = json.loads(read_data(root, "directions/mass/checks/summary.json"))
    _drift(summary["unverified"], retry["P"], rejected)

    try:
        pairs.validate_pair(*key, retry["reference"], rejected)
    except ValueError as exc:
        require(str(exc) == "Coupling probe drift", "Unrelated rejection reason")
        return rejected

    raise ValueError("The rejected measurement passed the paired check")


def _drift(summary: Record, original: Record, rejected: Record) -> None:
    """Count failed coupling comparisons independently of the first validation error."""
    expected = original["geometry"]["coupling"]
    measured = rejected["geometry"]["coupling"]
    outside = 0

    for p, m in zip(expected, measured, strict=True):
        require(p["pair"] == m["pair"], "Unpaired rejected scores")
        difference = abs(p["value"] - m["value"])
        outside += difference > 1e-6 + 1e-4 * p["value"]

    require(summary["n"] == 1 and outside > 0, "No rejected probe comparison")
    require(outside == summary["over_band"], "Wrong number of rejected probes")
    change = _change(original, rejected)
    require(change == summary["max_score_error"], "Wrong rejected probe discrepancy")


def _diagnosis(
    root: Path, previous: Record, retry: Record
) -> tuple[Record, Record]:
    """Bind the score-only check to the failure and to the fresh construction."""
    failure = json.loads(read_data(root, "directions/mass/checks/failure.json"))
    diagnostic = json.loads(read_data(root, "directions/mass/series/score-only.json"))

    identity = failure["key"] == diagnostic["key"] == retry["name"]
    require(identity, "Unexpected restart checkpoint")

    reason = failure["error"], failure["reason"]
    require(reason == ("ValueError", "probe drift"), "Unexpected recorded failure")
    rejected = _rejection(root, retry, diagnostic)
    accepted = retry["M"]

    chronology(
        previous["ready_utc"], rejected["started"], rejected["finished"], failure["utc"]
    )

    chronology(
        failure["utc"], diagnostic["start"], diagnostic["finish"], accepted["started"]
    )

    require(diagnostic["reference"] == accepted["P_sha256"], "Wrong diagnostic partner")
    require(diagnostic["oom"] == 0, "Failed diagnostic probe")
    for check in ("loss", "gradient"):
        require(diagnostic["gradient"][check]["passed"], f"Diagnostic {check} drift")

    geo = diagnostic["geometry"]
    pairs.check_geometry(retry["P"]["geometry"], geo)
    same = geo["selected_pairs"] == accepted["geometry"]["selected_pairs"]
    require(same, "Retry and score-only rankings differ")
    return rejected, diagnostic


def _traces(root: Path, tail: list[Record], diagnostic: Record) -> list[int]:
    """Match every continuation trace to its proposal and the diagnostic stream."""
    rows = json_rows(root, "directions/mass/traces.jsonl")
    traces = {trace["name"]: trace for trace in rows}
    require(len(traces) == len(rows), "Duplicate continuation traces")

    expected = {row["name"] for row in tail}
    require(traces.keys() == expected, "Incomplete or unexpected continuation traces")

    offsets = []
    end = verify_trace(diagnostic, _WIDTHS, _PROBES)
    fields = diagnostic["geometry"].keys() - {"residual_norms"}
    stream = _stream(diagnostic)

    for row in tail:
        name, proposal = row["name"], row["M"]
        trace = traces[name]

        valid = trace["P_sha256"] == proposal["P_sha256"]
        require(valid, f"Mislabelled trace: {name}")
        chronology(proposal["started"], trace["utc"], proposal["finished"])
        scores = {key: proposal["geometry"][key] for key in fields}
        require(trace["geometry"] == scores, f"Changed pre-basis scores: {name}")

        offset = verify_trace(trace, _WIDTHS, _PROBES)
        require(offset == end and _stream(trace) == stream, f"Changed draws: {name}")
        offsets.append(offset)

    return offsets


def _stream(trace: Record) -> list[tuple[int, int]]:
    """Retain chunk boundaries to distinguish streams with equal final offsets."""
    draws = (r for b in trace["attempts"] for r in b["requests"])
    return [(r["chunk"], r["end"]) for r in draws]


def _change(left: Record, right: Record) -> float:
    """Return the largest change between two ordered coupling score vectors."""
    a, b = (x["geometry"]["coupling"] for x in (left, right))
    return max(abs(x["value"] - y["value"]) for x, y in zip(a, b, strict=True))


def verify_recovery(root: Path, records: list[Record]) -> dict[str, int]:
    """Reconstruct the recovery table from the unchanged prefix and probe logs."""
    prefix = json.loads(read_data(root, "directions/mass/checks/prefix.json"))
    n = len(prefix)
    require(0 < n < len(records), "Invalid recovery boundary")
    require(list(prefix) == [r["name"] for r in records[:n]], "Non-contiguous prefix")

    for row in records[:n]:
        require(prefix[row["name"]] == row["hashes"], f"Changed prefix: {row['name']}")
    retry = records[n]
    rejected, diagnostic = _diagnosis(root, records[n - 1], retry)
    offsets = _traces(root, records[n:], diagnostic)

    blocks = len(diagnostic["attempts"]) * (1 + len(offsets))
    table: Record = dict(status="PASS", unchanged_prefix=n, rejected=1)
    table.update(recovered_key=retry["name"], untouched_completed=len(offsets) - 1)
    table.update(traced_states=len(offsets), probe_blocks=blocks)
    table["verified_offsets"] = offsets

    selected = diagnostic["geometry"]["selected_pairs"]
    changed = selected != rejected["geometry"]["selected_pairs"]
    table.update(ranking_changed_from_rejected=changed)
    table.update(diagnostic_max_abs_vs_P=_change(retry["P"], diagnostic))
    table.update(max_abs_retry_vs_diagnostic=_change(retry["M"], diagnostic))

    table.update(rejected_attempt_seconds=rejected["cost"]["seconds"])
    table.update(probe_only_seconds=diagnostic["cost"]["seconds"])
    saved = json.loads(read_data(root, "directions/mass/tables/recovery.json"))
    require(table == saved, "Recovery table differs")

    result = dict(mass_prefix=n, mass_rejected=1, mass_traces=len(offsets))
    return dict(result, mass_probe_blocks=blocks)
