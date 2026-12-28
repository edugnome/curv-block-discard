"""Compare coupling-ranked and mass-ranked proposals on batch A only."""

from __future__ import annotations

import argparse
import json
from collections import Counter

# isort: split
from pathlib import Path
from statistics import median

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.analysis import directions as study
from off_block_hessian.analysis.directions import Row
from off_block_hessian.records.article import write_rows
from off_block_hessian.records.integrity import check_snapshot, checksum, require, sha

MASS_REGISTRATION_SCHEMA = 2


def _read(path: Path) -> Row:
    """Read a JSON receipt while preserving the original field order."""
    return json.loads(path.read_bytes())


def _encoded(obj: Row) -> bytes:
    """Serialise to the receipt format used for original A record checksums."""
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _check_freeze(design: Path, series: Path, verified: Row) -> Row:
    """Bind the protocol, inputs and reference to the verified source snapshot."""
    path = series / "freeze.json"
    require(
        verified["freeze_sha256"] == checksum(path), "Freeze receipt checksum differs"
    )

    freeze = _read(path)
    files = {"reference": design / "reference.json", "inputs": series / "inputs.json"}
    if "schema" not in freeze or "protocol_sha256" in freeze:
        files["protocol"] = design / "PROTOCOL.md"

    for name, file in files.items():
        require(freeze[name + "_sha256"] == checksum(file), f"Frozen {name} differs")

    protocol = freeze["rule"], freeze["phase"], freeze["drawset"], freeze["band"]
    require(
        protocol == ("mass", "A", "primary", study.BAND), "Unexpected paired protocol"
    )

    check_snapshot(freeze["sources"], _source_snapshot(series, freeze))
    return freeze


def _source_snapshot(series: Path, freeze: Row) -> Path:
    """Use the registered snapshot or the source tree accompanying a legacy archive."""
    if "schema" in freeze:
        require(freeze["schema"] == MASS_REGISTRATION_SCHEMA, "Unknown mass schema")
        return series / "source"

    archived = series.parent / "src"
    current = Path(__file__).resolve().parents[1]
    return archived if archived.is_dir() else current


def _check_roster(
    series: Path, roster: list[str], refs: Row, inputs: Row, verified: Row
) -> None:
    """Match each ordered receipt list and both file sets to the checkpoint roster."""
    expected = [pairs.label(*key) for key in pairs.keys()]

    require(
        roster == list(refs) == list(inputs) == list(verified["readbacks"]) == expected,
        "Unpaired checkpoints",
    )
    files = {key + ".json" for key in roster}

    for folder in ("data", "ready"):
        require(
            {f.name for f in (series / folder).iterdir()} == files,
            f"Unexpected files in {folder}",
        )


def _check_reverse(a: Row, first: bool) -> None:
    """Check the extra reverse-order reading on the first checkpoint only."""
    require(("reverse_qc" in a) == first, "Missing or unexpected reverse-order check")
    if first:
        loss, reverse = a["reads"][0], a["reverse_qc"]
        require(list(reverse) == list(reversed(loss)), "Invalid reverse read order")

        require(
            all(abs(loss[k] - reverse[k]) <= 1e-5 for k in loss),
            "Reverse reading exceeds tolerance",
        )


def _check_readback(
    series: Path, name: str, inputs: Row, ref: Row, verified: Row
) -> tuple[Row, Row]:
    """Authenticate the readback receipt and the two recorded losses it pairs."""
    path = series / "data" / f"{name}.json"
    ready_path = series / "ready" / path.name

    require(
        checksum(ready_path) == verified["readbacks"][name], "Readback checksum differs"
    )
    ready = _read(ready_path)

    require(ready["sha256"] == checksum(path), "Mass-ranked record checksum differs")
    require(
        inputs[name]["capture_sha256"] == ref["capture_sha256"],
        "Input capture differs from reference",
    )

    require(
        sha(_encoded(ref["A"])) == ref["A_sha256"],
        "Coupling-ranked record checksum differs",
    )
    return _read(path), ready


def load_records(design: Path, series: Path) -> list[Row]:
    """Follow the verification chain before exposing any outcomes."""
    verified = _read(series / "verified.json")
    require(verified["qc"] == "PASS", "Incomplete measurement")
    freeze = _check_freeze(design, series, verified)
    refs, inputs = _read(design / "reference.json"), _read(series / "inputs.json")

    _check_roster(series, freeze["roster"], refs, inputs, verified)

    records = []
    for i, (cell, seed, step) in enumerate(pairs.keys()):
        name = pairs.label(cell, seed, step)
        ref = refs[name]
        a, ready = _check_readback(series, name, inputs, ref, verified)

        require(
            a["freeze_sha256"] == verified["freeze_sha256"],
            "Measurement refers to a different freeze",
        )

        require(
            freeze["utc"] <= a["started"] <= a["finished"] <= ready["utc"],
            "Measurement outside receipt times",
        )
        pairs.validate_pair(cell, seed, step, ref, a)

        _check_reverse(a, i == 0)
        row = dict(cell=cell, seed=seed, step=step)
        records.append(dict(row, P=ref["A"], M=a, readback=ready["readback"]))

    return records


def _selection(a: Row) -> list[tuple[str, str]]:
    """Return the ordered selected block pairs for one proposal."""
    return [(v, w) for v, w in a["geometry"]["selected_pairs"]]


def _scores(a: Row, band: float) -> Row:
    """Compare native and matched endpoints, including step and subspace diagnostics."""
    loss = a["reads"][0]
    row = pairs.endpoint(a, band)
    big = loss["full_B"] - loss["rest"] if row["shorter"] == "full" else row["A_F"]
    spec, g = a["spectrum"], a["geometry"]

    row.update(native=loss["full"] - loss["rest"], A_R=big)
    row.update(
        rest_both=min(big, row["A_r"]) > band, full_both=max(big, row["A_r"]) < -band
    )
    row["all_four"] = all(a["gates"][key]["accepted"] for key in study.GATED)

    row.update(
        full_vs_base=loss["full"] - loss["base"],
        rest_vs_base=loss["rest"] - loss["base"],
    )

    row["r"] = min(g["correction_norms"][key] for key in ("full", "rest"))
    row.update(rank=len(spec), signed=min(spec) < 0 < max(spec))
    row.update(min_eigenvalue=min(spec), max_eigenvalue=max(spec))
    row["selected"] = json.dumps(g["selected_pairs"], separators=(",", ":"))
    return row


def paired(rec: Row, band: float = study.BAND) -> Row:
    """Join comparisons and assign a transition for a matched checkpoint."""
    p, m = rec["P"], rec["M"]
    left, right = _selection(p), _selection(m)
    g = m["geometry"]
    row = {key: rec[key] for key in ("cell", "seed", "step")}

    row.update(band=band, overlap=len(set(left) & set(right)), same_order=left == right)
    row.update({key: g[key] for key in ("phi", "phi_sep", "margin")})
    row["max_C"] = max(x["value"] for x in g["coupling"])
    for tag, a in (("P", p), ("M", m)):
        row.update({tag + "_" + key: value for key, value in _scores(a, band).items()})

    transition = {(True, True): "both", (True, False): "lost"}
    transition.update({(False, True): "new", (False, False): "neither"})
    row["transition"] = transition[row["P_event"], row["M_event"]]
    return row


def _counts(rows: list[Row], tag: str) -> Row:
    """Summarise one rule on all checkpoints and on its own admitted endpoints."""

    def n(field: str) -> int:
        """Count or sum one field for this selection rule."""
        return sum(row[tag + field] for row in rows)

    result = dict(
        events=n("event"), model_full=sum(r[tag + "model_r"] < 0 for r in rows)
    )
    result["CE_rest"] = sum(r[tag + "A_r"] > r.get("band", study.BAND) for r in rows)
    result.update({k: n(k) for k in ("reverse", "unresolved", "q_event", "q_opposite")})

    result["trajectories"] = len(
        {(r["cell"], r["seed"]) for r in rows if r[tag + "event"]}
    )

    result.update(
        AA=n("AA_r"), AA_event=sum(r[tag + "AA_r"] and r[tag + "event"] for r in rows)
    )
    result.update({k: n(k) for k in ("all_four", "rest_both", "full_both")})

    result["admitted_rest_both"] = sum(
        r[tag + "all_four"] and r[tag + "rest_both"] for r in rows
    )
    result.update(order=n("order"), signed=n("signed"), heads=n("head_pairs"))
    result["ranks"] = _histogram(rows, tag + "rank")

    return result


def _histogram(rows: list[Row], field: str) -> dict[str, int]:
    """Count ranks or overlap sizes in JSON key order."""
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def _paired_counts(field: str, rows: list[Row]) -> Row:
    """Count changes of one endpoint or admission event across rules."""
    return pairs.transitions([(r["P_" + field], r["M_" + field]) for r in rows])


def describe(rows: list[Row]) -> Row:
    """Separate overall, per-rule and jointly admitted outcomes at matched checkpoints."""
    common = [r for r in rows if r["P_AA_r"] and r["M_AA_r"]]

    result: Row = dict(
        primary=_paired_counts("event", rows),
        common_admitted=_paired_counts("event", common),
    )

    result.update(
        admission=_paired_counts("AA_r", rows), order=_paired_counts("order", rows)
    )
    result["q_event"] = _paired_counts("q_event", rows)

    both = {(r["cell"], r["seed"]) for r in rows if r["P_event"] and r["M_event"]}
    result.update(
        trajectories_both=len(both), same_set=sum(r["overlap"] == 3 for r in rows)
    )
    result.update(same_order=sum(r["same_order"] for r in rows))

    result.update(
        same_rank=sum(r["P_rank"] == r["M_rank"] for r in rows),
        overlap=_histogram(rows, "overlap"),
    )
    result.update(P=_counts(rows, "P_"), M=_counts(rows, "M_"))

    return result


def _groups(rows: list[Row]) -> dict[str, list[Row]]:
    """Group checkpoints by cell, update, changes in selected pairs and retained rank."""
    groups = {"all": rows}
    groups.update(
        {cell: [r for r in rows if r["cell"] == cell] for cell in pairs.CELLS}
    )

    groups.update(
        {f"step-{t}": [r for r in rows if r["step"] == t] for t in study.STEPS}
    )

    groups["changed"] = [r for r in rows if r["overlap"] != 3]
    groups["unchanged"] = [r for r in rows if r["overlap"] == 3]
    groups["same-rank"] = [r for r in rows if r["P_rank"] == r["M_rank"]]
    return groups


def _position(selected: list[tuple[str, str]], pair: tuple[str, str]) -> int:
    """Give the one-based selected rank, or zero when absent."""
    return selected.index(pair) + 1 if pair in selected else 0


def _blocks(records: list[Row]) -> list[Row]:
    """Export both selection ranks and the raw norms for every block pair."""
    out = []
    for rec in records:
        geo = rec["M"]["geometry"]
        left, right = _selection(rec["P"]), _selection(rec["M"])

        diag = geo["diag_frob"]

        for (v, w), score, raw in zip(
            pairs.PAIRS, geo["coupling"], geo["offdiag_sq"], strict=True
        ):
            row = {key: rec[key] for key in ("cell", "seed", "step")}
            row.update(v=v, w=w, a_v=diag[v], a_w=diag[w])

            row.update(C=score["value"], mass=2 * raw["value"])
            row.update(
                P_position=_position(left, (v, w)), M_position=_position(right, (v, w))
            )

            out.append(row)

    return out


def _coupling_change(row: Row) -> float:
    """Find the largest absolute change in coupling scores for one checkpoint."""
    p, m = (row[key]["geometry"]["coupling"] for key in ("P", "M"))
    return max(abs(x["value"] - y["value"]) for x, y in zip(p, m, strict=True))


def _qc(records: list[Row]) -> Row:
    """Summarise timing, storage and numerical drift over all verified measurements."""
    first = records[0]["M"]
    result = dict(
        started=first["started"], last_measurement=records[-1]["M"]["finished"]
    )

    costs = [row["M"]["cost"] for row in records]
    readbacks = [row["readback"] for row in records]

    result.update(
        measure_seconds=sum(x["seconds"] for x in costs),
        readback_seconds=sum(x["seconds"] for x in readbacks),
    )

    result["max_allocated"] = max(
        x["peak_cuda_allocated"] for x in (*costs, *readbacks)
    )
    result["factor_bytes"] = sum(r["M"]["factors"]["bytes"] for r in records)
    result["maximum_C_change"] = max(_coupling_change(row) for row in records)

    differences = (
        abs(r["P"]["reads"][0][k] - r["M"]["reads"][0][k])
        for k in ("theta", "base")
        for r in records
    )

    result["maximum_common_loss_change"] = max(differences)
    result["reverse_spread"] = max(
        abs(v - first["reverse_qc"][k]) for k, v in first["reads"][0].items()
    )
    products = [r["M"]["geometry"]["hvp"] for r in records]

    result["hvp"] = {key: sum(x[key] for x in products) for key in products[0]}

    return result


def _margins(groups: dict[str, list[Row]]) -> Row:
    """Summarise the separation margins for each non-empty group."""
    stats = {}
    for name, subset in groups.items():
        if subset:
            margins = [row["margin"] for row in subset]

            extremes = dict(min=min(margins), median=median(margins), max=max(margins))
            stats[name] = dict(extremes, positive=sum(x > 0 for x in margins))

    return stats


def _transitions(records: list[Row]) -> list[Row]:
    """Recalculate paired transitions at each descriptive loss band."""
    out: list[Row] = []
    fields = ("primary", "common_admitted", "admission", "order", "q_event")

    for band in (study.BAND, 0.001, 0.01):
        for group, subset in _groups([paired(r, band) for r in records]).items():
            stats = describe(subset)

            out.extend(
                dict(band=band, group=group, field=key, **stats[key]) for key in fields
            )

    return out


def _trajectories(rows: list[Row]) -> list[Row]:
    """Summarise paired changes separately for each configuration and seed."""
    runs = []

    for cell in pairs.CELLS:
        for seed in study.SEEDS:
            stats = describe(
                [x for x in rows if x["cell"] == cell and x["seed"] == seed]
            )

            row = dict(cell=cell, seed=seed, **stats["primary"])
            runs.append(
                dict(row, same_set=stats["same_set"], same_rank=stats["same_rank"])
            )

    return runs


def export(design: Path, series: Path, out: Path) -> Row:
    """Validate the receipts and export the paired comparisons and diagnostics."""
    records = load_records(design, series)
    rows = [paired(row) for row in records]
    groups = _groups(rows)

    summary = dict(
        groups={k: describe(v) for k, v in groups.items()},
        qc=_qc(records),
        margin=_margins(groups),
    )

    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "paired.csv", rows)
    write_rows(out / "blocks.csv", _blocks(records))
    write_rows(out / "transitions.csv", _transitions(records))
    write_rows(out / "trajectories.csv", _trajectories(rows))

    (out / "summary.json").write_bytes(_encoded(summary))
    return summary


def main() -> None:
    """Prepare A references from a matrix or summarise a verified paired series."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)

    source.add_argument(
        "--cells", type=Path, help="prepare reference.json from verified cells"
    )

    source.add_argument(
        "--series", type=Path, help="rebuild tables from verified observations"
    )

    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.cells:
        if args.out:
            parser.error("--out is only for analysis")

        data = pairs.reference(args.cells)
        args.design.mkdir(exist_ok=True, parents=True)
        with (args.design / "reference.json").open("xb") as stream:
            stream.write(_encoded(data))

    else:
        if not args.out:
            parser.error("--out is required for analysis")

        result = export(args.design, args.series, args.out)["groups"]["all"]
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
