"""Reconstruct paired stage and layer comparisons from squared probe estimates."""

import math
from pathlib import Path

from off_block_hessian.experiments.crossing import analysis, verify
from off_block_hessian.records.article import Record, json_rows, read_study


def _check_component(component: Record, groups: list[Record], stream: Record) -> None:
    """Check probe identity, block order and squared-norm reconstruction."""
    if component["stream"] != stream or component["groups"] != groups:
        raise ValueError(f"Unexpected probe stream or partition: {stream['cell']}")
    if any(component[k] != stream[k] for k in ("cell", "replicate", "partition")):
        raise ValueError("Probe observation differs from its stream identity")

    norms = component["diag_frob_returned"]
    squared = component["diag_sq"]
    if list(norms) != [group["name"] for group in groups]:
        raise ValueError("Unexpected diagonal component order")

    for norm, value in zip(norms.values(), squared, strict=True):
        if norm < 0 or not math.isclose(value, norm**2, rel_tol=1e-10):
            raise ValueError("Inconsistent squared diagonal norm")

    phi = component["phi_returned"]
    if not math.isfinite(phi) or phi >= 1:
        raise ValueError("Cannot reconstruct the full norm from this fraction")

    expected = math.fsum(squared) / (1 - phi)
    if not math.isclose(component["full_sq"], expected, rel_tol=1e-10):
        raise ValueError("Inconsistent full norm and discarded fraction")


def _cells(records: list[Record], protocol: Record) -> list[Record]:
    """Restore the fixed roster and pair order before assigning bootstrap streams."""
    settings = protocol["statistics"], protocol["batches"]
    if settings != (verify.STATISTICS, verify.BATCHES):
        raise ValueError("Unexpected resampling or input-batch protocol")

    if protocol["replicates"] != 30 or protocol["probes"] != 100:
        raise ValueError("Unexpected crossing probe budget")

    roster = {r["id"]: r for r in verify.roster()}
    expected = {(r["model"], r["seed"], 300) for r in roster.values()}
    actual = [(c["arch"], c["seed"], c["epoch"]) for c in protocol["checkpoints"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Unexpected crossing checkpoints")

    models = {r["model"] for r in roster.values()}
    groups = {m: verify.architecture_contract(m) for m in models}
    streams = {(s["cell"], s["replicate"], s["partition"]): s for s in verify.streams()}
    pairs: dict[str, list[Record]] = {key: [] for key in roster}

    for record in records:
        cell, index = record["cell"], record["index"]
        keys = ("seed", "model", "batch")
        if cell not in roster or any(record[k] != roster[cell][k] for k in keys):
            raise ValueError(f"Unexpected crossing cell: {cell}")

        obs = record["observation"]
        identity = obs["cell"], obs["replicate"]
        if identity != (cell, index) or not 0 <= index < protocol["replicates"]:
            raise ValueError(f"Mismatched paired observation in {cell}")

        for part in ("stage", "layer"):
            if obs[part]["n_probes"] != protocol["probes"]:
                raise ValueError(f"Unexpected number of probes in {cell}")

            partition = groups[record["model"]][part]
            _check_component(obs[part], partition, streams[cell, index, part])
        pairs[cell].append(obs)

    cells = []
    for key, sample in pairs.items():
        sample.sort(key=lambda r: r["replicate"])

        if [r["replicate"] for r in sample] != list(range(protocol["replicates"])):
            raise ValueError(f"Missing or duplicate paired replicates in {key}")
        cells.append(dict(id=key, status="complete", pairs=sample))

    return cells


def crossing(root: Path) -> Record:
    """Compute simultaneous intervals over both scales and their paired differences."""
    protocol = read_study(root, "exp8_crossing_check")["protocol"]
    cells = _cells(json_rows(root, "records/crossing-pairs.jsonl"), protocol)
    result = analysis.analyze(cells)
    family = result["family"]

    if family["status"] != "available":
        raise ValueError(f"Incomplete simultaneous comparison: {family['reasons']}")

    counts: dict[str, int] = {}
    missed = 0

    for cell in result["cells"]:
        model = cell["model"]
        resolved = cell["crossing"] == "resolved_crossing"
        counts[model] = counts.get(model, 0) + int(resolved)

        scales = [p["S"] for p in cell["partitions"].values()]
        missed += sum(not metric["target_met"] for metric in (*scales, cell["DeltaS"]))

    stats = dict(cells=result["cells"], critical_value=family["critical_value"])
    return dict(stats, resolved=counts, missed_precision_target=missed)
