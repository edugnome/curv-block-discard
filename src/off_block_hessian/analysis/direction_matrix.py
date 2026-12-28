"""Validate and compare the direction measurements for each model and dataset."""

from __future__ import annotations

import argparse
import itertools
import json
import math

# isort: split
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from off_block_hessian.analysis import directions as study
from off_block_hessian.analysis.directions import Row
from off_block_hessian.experiments.config import DIRECTION_PROFILES, ORIGINAL_DIRECTION
from off_block_hessian.experiments.direction.records import REGISTRATION_SCHEMA

# isort: split

from off_block_hessian.records.article import write_rows
from off_block_hessian.records.integrity import check_snapshot, checksum, require

OBSERVATIONS = "E4"  # Directory name in the on-disk measurement format.
ARCHIVED_PRIMARY_SHA256 = (
    "d33f79a718c899b9dfa7ad25b6c76a1c2294d6e342c7e5360338c168a24049ae"
)
BatchRows = dict[tuple[int, int, str], Row]

TrialRows = dict[tuple[int, int, str, str], Row]


class _Losses(NamedTuple):
    """Independent loss summaries and their original batch and trial rows."""

    analysis: Row
    batches: BatchRows
    trials: TrialRows


def _read(path: Path) -> Row:
    """Read the receipt or report directly from its JSON file."""
    return json.loads(path.read_bytes())


def verify_decision(arm: str, models: Row, losses: Row, gate: Row) -> None:
    """Check the ordered acceptance tests on A using the exact loss comparison."""
    model, base = models[arm], models["base"]
    flags = dict(ratio=model["norm"] <= 2 * base["norm"])

    flags.update(
        model=model["model"] <= base["model"], loss=losses[arm] <= losses["base"]
    )
    reason = next((name for name, passed in flags.items() if not passed), None)

    require(
        gate == dict(flags, accepted=reason is None, rejected_by=reason),
        f"Invalid gate on A: {arm}",
    )


def short_pair(a: Row) -> tuple[str, str]:
    """Return the full and remainder candidates matched at the smaller correction norm."""
    shorter = a["scales"]["shorter"]
    require(shorter in ("full", "rest"), "Invalid shorter arm")
    return ("full", "rest_F") if shorter == "full" else ("full_B", "rest")


def _undamped(entry: Row, historical: bool) -> float:
    """Check the native undamped model or reconstruct it from an older receipt."""
    penalty = 0.5 * entry["norm"] ** 2
    estimate = entry["model"] - penalty
    value = estimate

    if not historical:
        require("undamped" in entry, "Missing native undamped model")

        value = entry["undamped"]
        tolerance = 1e-6 + 1e-5 * (abs(entry["model"]) + penalty)
        require(abs(value - estimate) <= tolerance, "Inconsistent displacement penalty")

    finite = all(map(math.isfinite, (value, entry["model"], entry["norm"])))
    require(
        finite and entry["norm"] > 0, "Non-finite model value or invalid displacement norm"
    )
    return value


def rank_state(a: Row, b: Row | None, *, historical: bool) -> Row:
    """Compare equal correction lengths and report transfer only when B was measured."""
    full, rest = short_pair(a)
    models, loss = a["models"], a["reads"][0]
    q = {key: _undamped(entry, historical) for key, entry in models.items()}
    pairs = a["geometry"]["selected_pairs"]

    row = dict(
        shorter=a["scales"]["shorter"],
        model_r=models[full]["model"] - models[rest]["model"],
    )

    row.update(
        undamped_r=q[full] - q[rest],
        undamped_source="reconstructed" if historical else "native",
    )
    row["ratio_r"] = models[full]["norm"] / models[rest]["norm"]

    row["AA_r"] = a["gates"][full]["accepted"] and a["gates"][rest]["accepted"]
    row["A_r"] = loss[full] - loss[rest]

    if b is not None:
        base = b["base"]
        row["B_r"] = b[full] - b[rest]
        row.update(B_full_r_vs_base=b[full] - base, B_rest_r_vs_base=b[rest] - base)

    row.update(
        A_F=loss["full"] - loss["rest_F"], A_control=loss["full"] - loss["ctrl_U"]
    )
    row.update(head_pairs=sum("head" in pair for pair in pairs), pairs=len(pairs))
    return row


def _rank_signs(states: list[Row], key: str) -> list[tuple[int, int]]:
    """Compare strict model ranks with cross-entropy ranks outside the tie band."""
    return [((x[key] > 0) - (x[key] < 0), study.preference(x["A_r"])) for x in states]


def _transfer_wins(row: Row) -> bool:
    """Identify a relative win on B when both corrections are worse than base."""
    band = study.BAND
    relative_win = row["B_r"] < -band
    both_worse = row["B_full_r_vs_base"] > band and row["B_rest_r_vs_base"] > band
    return relative_win and both_worse


def rank_counts(states: list[Row]) -> Row:
    """Report descriptive counts across dependent checkpoints."""
    if not states:
        raise ValueError("No checkpoints to summarise")

    ranks = _rank_signs(states, "model_r")
    undamped = _rank_signs(states, "undamped_r")
    result = dict(n=len(states), model_full=sum(m < 0 for m, _ in ranks))

    result.update(
        CE_rest=sum(y > 0 for _, y in ranks), model_full_CE_rest=ranks.count((-1, 1))
    )

    result.update(
        reverse=ranks.count((1, -1)), unresolved=sum(m * y == 0 for m, y in ranks)
    )

    result["undamped_opposite"] = sum(m * y < 0 for m, y in undamped)
    result["undamped_full_CE_rest"] = undamped.count((-1, 1))
    band = study.BAND

    result.update(
        AA=sum(x["AA_r"] for x in states),
        AA_rest=sum(x["AA_r"] and x["A_r"] > band for x in states),
    )

    result["shorter_full"] = sum(x["ratio_r"] < 1 for x in states)
    result["median_ratio"] = median(x["ratio_r"] for x in states)
    result["A_restF_to_full"] = sum(
        x["A_F"] > band and x["A_control"] < -band for x in states
    )

    result["A_full_to_control"] = sum(
        x["A_F"] < -band and x["A_control"] > band for x in states
    )

    result["B_full_wins_both_worse"] = sum(_transfer_wins(x) for x in states)
    result.update({k: sum(x[k] for x in states) for k in ("head_pairs", "pairs")})
    transfer = ("B_r", "B_full_r_vs_base", "B_rest_r_vs_base")
    contrasts = ("A_r", *transfer, "A_F", "A_control")
    result.update({key: mean(x[key] for x in states) for key in contrasts})

    return result


def _check_receipts(root: Path, seed: int, frozen: Row) -> Row:
    """Verify the capture and the two phase manifests for one run."""
    folder = root / OBSERVATIONS / f"seed_{seed}"
    capture_path = folder / "capture.json"
    cap = _read(capture_path)
    identity = cap["qc"], cap["seed"], cap["steps"], cap["refreshes"]

    require(
        identity == ("PASS", seed, 201, 11) and cap["strict_inversion"],
        "Invalid capture",
    )

    device = _read(folder / "device.json")
    require(
        device["freeze_sha256"] == checksum(root / "freeze/manifest.json"),
        "Freeze identity differs",
    )

    require(
        cap["provenance"]["code_sha256"] == frozen["source_sha256"],
        "Capture sources differ",
    )

    require(
        cap["provenance"]["input_sha256"] == checksum(root / "inventory.json"),
        "Capture inputs differ",
    )

    for phase in ("A", "B"):
        receipt = _read(folder / f"{phase}.json")
        key = receipt["seed"], receipt["phase"], receipt["qc"]
        require(key == (seed, phase, "PASS"), "Invalid phase receipt")

        require(
            receipt["capture_record"] == checksum(capture_path), "Phase capture differs"
        )

        files = [f"{step}-{phase}.json" for step in study.STEPS]
        expected = {name: checksum(folder / name) for name in files}
        require(receipt["files"] == expected, "Invalid phase checksums")

    return cap


def _check_checkpoint(
    rec: Row, identity: tuple[int, int, str, str], capture: Row
) -> None:
    """Match a phase record to the frozen state, phase and code identity."""
    key = rec["seed"], rec["step"], rec["phase"], rec["capture_sha256"]
    valid = key == identity and rec["qc"] == "PASS" and rec["state_and_rng_unchanged"]

    require(valid, "Invalid or modified checkpoint")
    require(
        rec["source_sha256"] == capture["provenance"]["code_sha256"],
        "Checkpoint sources differ",
    )


def _check_construction(a: Row, seed: int) -> None:
    """Check the subspace control, matching radii and decisions on A."""
    control = a["control"]
    valid = control["gram_after"] <= 1e-9 and 0 <= control["realised_relerr"] <= 1e-5
    require(valid, "Invalid control geometry")
    seeds = dict(coupling=seed + 100003, basis=seed + 200003)

    require(a["geometry"]["seeds"] == seeds, "Wrong subspace seeds")

    models, loss = a["models"], a["reads"][0]
    for key in study.GATED:
        verify_decision(key, models, loss, a["gates"][key])

    for arm, native in [("full_B", "rest"), ("rest_F", "full")]:
        matched = math.isclose(
            models[arm]["correction"], models[native]["correction"], rel_tol=1e-5
        )
        require(matched, f"Radius mismatch for {arm}")

    scales = a["scales"]
    shorter = "full" if scales["full_B"] >= 1.0 else "rest"
    require(scales["shorter"] == shorter, "Wrong shorter arm")


def _check_trial(key: str, rec: Row, row: Row, losses: Row, a: Row) -> None:
    """Match a trial loss and applied endpoint to the scalar export and the A gate."""
    ce = losses[key]
    require(ce == float(row[key]) == rec["loss"], f"Trial loss differs for {key}")
    require(rec["draw"] == "P" and rec["repeat"] == 0, "Wrong draw or repeat")
    gate = a["gates"].get(key)

    require(
        rec["decision_A"] == gate and rec["quadratic_A"] == a["models"].get(key),
        "Trial diagnostics differ",
    )

    if key in study.GATED:
        accepted = gate["accepted"]
        require(bool(int(row["accept_" + key])) == accepted, "Gate flag differs")
        require(rec["rejected_by"] == gate["rejected_by"], "Gate reason differs")

        require(
            rec["applied"] == (ce if accepted else losses["base"]), "Incorrect fallback"
        )

    else:
        require(rec["applied"] is None, "Unexpected gate on ungated candidate")


def _check_batch(row: Row, reads: list[Row], a: Row) -> None:
    """Check the loss roster and frozen control diagnostics in one batch."""
    require(
        len(reads) == 1 and set(reads[0]) == set(study.MEASURES),
        "Unexpected observations",
    )

    checked = all(float(row[key]) == a["control"][key] for key in study.ERRORS)
    require(
        row["shorter"] == a["scales"]["shorter"] and checked, "CSV control mismatch"
    )


def _validate_state(
    folder: Path, seed: int, step: int, capture: Row, losses: _Losses
) -> tuple[Row, Row]:
    """Validate both phases, matching disjoint batches and the separate trial export."""
    a, b = (_read(folder / f"{step}-{phase}.json") for phase in ("A", "B"))
    meta = capture["states"][str(step)]

    for rec, phase in ((a, "A"), (b, "B")):
        _check_checkpoint(rec, (seed, step, phase, meta["capture_sha256"]), capture)

    require(
        b["frozen_a_sha256"] == checksum(folder / "A.json"), "A was not frozen before B"
    )
    transfers = study.BATCHES[1:]
    ids = [meta["ids"], *[b["batches"][name]["ids"] for name in transfers]]

    distinct = len(set(itertools.chain.from_iterable(ids))) == 320
    require(
        all(len(batch) == 64 for batch in ids) and distinct,
        "Batch ID overlap or incomplete batch",
    )

    _check_construction(a, seed)
    for name in study.BATCHES:
        row = losses.batches[seed, step, name]
        reads = a["reads"] if name == "A" else b["reads"][name]
        _check_batch(row, reads, a)

        for key in reads[0]:
            trial = losses.trials[seed, step, name, key]
            _check_trial(key, trial, row, reads[0], a)

    return a, {
        key: mean(b["reads"][name][0][key] for name in transfers)
        for key in study.MEASURES
    }


def _legacy_reference(name: str, inputs: Row, frozen: Row) -> bool:
    """Recognise the unlabelled original profile by its name and missing registration fields."""
    named = "profile" in inputs or "profile" in frozen
    registered = "registration_schema" in inputs or "schema" in frozen
    return name == ORIGINAL_DIRECTION.name and not (named or registered)


def _authenticate_archive(table: Path) -> None:
    """Match the original reference table independently of its own receipt."""
    require(
        checksum(table) == ARCHIVED_PRIMARY_SHA256,
        "Original reference table checksum differs",
    )


def _check_design(root: Path, name: str, inputs: Row, frozen: Row) -> None:
    """Bind a named configuration to its frozen design and, when present, source tree."""
    design_path = root / "design.json"
    design = _read(design_path)

    require(
        design["profile"] == frozen["profile"] == name, "Wrong frozen design profile"
    )
    actual = checksum(design_path)

    require(
        actual == inputs["design_sha256"] == frozen["design_sha256"],
        "Design checksum differs",
    )

    if "registration_schema" in inputs or "schema" in frozen:
        receipt_schemas = (inputs.get("registration_schema"), frozen.get("schema"))
        schemas = (*receipt_schemas, design.get("schema"))
        require(schemas == (REGISTRATION_SCHEMA,) * 3, "Invalid registration schema")

        source = frozen["sources"]
        digests = (source["sha256"], frozen["source_sha256"], inputs["source_sha256"])
        require(len(set(digests)) == 1, "Source manifest differs")
        check_snapshot(source, root / "freeze/source")


def _check_identity(root: Path, name: str, inputs: Row, frozen: Row) -> bool:
    """Verify cell inputs and return whether the old model schema needs reconstruction."""
    profile = DIRECTION_PROFILES[name]
    historical = _legacy_reference(name, inputs, frozen)
    recorded = ORIGINAL_DIRECTION.name if historical else inputs["profile"]

    require(
        recorded == name and inputs["weight_sha256"] == profile.weight_sha256,
        "Wrong cell or initial weights",
    )
    require(inputs["train_count"] == profile.train_size, "Wrong training split size")

    for path, digest in frozen["inputs"].items():
        source = (root / path).resolve()
        relative = not Path(path).is_absolute() and ".." not in Path(path).parts

        require(
            relative and source.is_relative_to(root.resolve()),
            "Frozen input lies outside the cell",
        )
        require(checksum(source) == digest, f"Frozen input checksum differs: {path}")

    if historical:
        _authenticate_archive(root / OBSERVATIONS / "primary.csv")
    else:
        _check_design(root, name, inputs, frozen)

    return historical


def _read_losses(main: Path, verified: Row) -> _Losses:
    """Verify and index all batch losses and per-candidate trials."""
    rows_expected = len(study.SEEDS) * len(study.STEPS) * len(study.BATCHES)
    trials_expected = rows_expected * len(study.MEASURES)
    receipt = verified["qc"], verified["rows"], verified["observations"]
    require(receipt == ("PASS", rows_expected, trials_expected), "Incomplete cell")

    for file in ("primary.csv", "trials.jsonl"):
        require(
            checksum(main / file) == verified["files"][file],
            f"Export checksum differs: {file}",
        )

    records = study.read_csv(main / "primary.csv")
    analysis = study.analyse(records)
    rows = {(int(r["seed"]), int(r["step"]), r["batch"]): r for r in records}

    raw = [
        json.loads(line)
        for line in (main / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    trials = {(r["seed"], r["step"], r["batch"], r["candidate"]): r for r in raw}
    require(
        len(raw) == len(trials) == trials_expected, "Missing or repeated trial keys"
    )
    return _Losses(analysis, rows, trials)


def _match_contrasts(stats: Row, reference: Row) -> None:
    """Check that independent receipt and CSV calculations use the same comparators."""
    fields = dict(A_r="A_raw_r", B_r="B_raw_r", A_F="A_vs_rest_F", A_control="A_D")

    for key, field in fields.items():
        require(
            math.isclose(stats[key], reference[field], abs_tol=1e-12),
            f"Misaligned contrast {key}",
        )


def _comparison_rows(
    root: Path, name: str, frozen: Row, historical: bool, losses: _Losses
) -> list[Row]:
    """Compare checkpoint receipts with analyses obtained from the separate CSV."""
    profile = DIRECTION_PROFILES[name]
    expected = profile.model, profile.dataset, profile.num_classes, True

    index = {(r["seed"], r["step"]): r for r in losses.analysis["states"]}
    comparisons = []
    for seed in study.SEEDS:
        cap = _check_receipts(root, seed, frozen)
        cfg = cap["profile"]

        actual = cfg["model"], cfg["dataset"], cfg["num_classes"], cfg["pretrained"]
        require(actual == expected, "Backbone identity differs")
        folder = root / OBSERVATIONS / f"seed_{seed}"

        for step in study.STEPS:
            a, b = _validate_state(folder, seed, step, cap, losses)
            stats = rank_state(a, b, historical=historical)
            _match_contrasts(stats, index[seed, step])
            comparisons.append(dict(seed=seed, step=step, **stats))

    return comparisons


def checked_cell(root: Path, name: str) -> Row:
    """Validate the measurements for one model and dataset before computing summaries."""
    main = root / OBSERVATIONS
    verified = _read(main / "verified.json")
    require(verified["qc"] == "PASS", "Cell verification did not pass")
    frozen = _read(root / "freeze/manifest.json")

    inputs = _read(root / "inventory.json")

    historical = _check_identity(root, name, inputs, frozen)
    losses = _read_losses(main, verified)
    comparisons = _comparison_rows(root, name, frozen, historical, losses)
    groups = {"all": study.STEPS, "early": study.STEPS[:2]}
    groups.update({str(step): (step,) for step in study.STEPS})

    counts = {
        label: rank_counts([x for x in comparisons if x["step"] in group])
        for label, group in groups.items()
    }
    result: Row = dict(name=name, analysis=losses.analysis)

    result.update(comparisons=comparisons, counts=counts)
    timings = verified["seeds"].values()
    result["seconds"] = sum(sum(v["seconds"].values()) for v in timings)

    result.update(
        verification_seconds=verified["cost"]["seconds"], bytes=verified["bytes"]
    )
    result["peak_bytes"] = max(v["peak_cuda_allocated"] for v in timings)
    return result


def run_rows(cell: Row, period: str) -> list[Row]:
    """Return per-run contrasts and the matching leave-one-run-out value."""
    summary = cell["analysis"][period]
    rows = []
    for i, seed in enumerate(study.SEEDS):
        values = {key: rec["values"][i] for key, rec in summary.items()}

        omission = summary["B_D"]["leave_one_out"][i]

        row = dict(profile=cell["name"], period=period, seed=seed, **values)
        rows.append(dict(row, B_D_without_seed=omission))

    return rows


def _short_rank_row(cell: Row) -> tuple:
    """Display model ranks, measured ranks and admission at the smaller radius."""
    counts = cell["counts"]["all"]
    fields = (
        "model_full CE_rest model_full_CE_rest reverse unresolved undamped_full_CE_rest"
    )

    admission = f"{counts['AA_rest']}/{counts['AA']}"
    rank = tuple(counts[k] for k in fields.split())
    length_ratio = f"{counts['median_ratio']:.4f}"
    return cell["name"], *rank, admission, counts["shorter_full"], length_ratio


def _comparator_row(cell: Row) -> tuple:
    """Display strict changes when switching comparators, before and after acceptance."""
    counts, early = (cell["counts"][period] for period in ("all", "early"))
    switches = cell["analysis"]["switches"]["all"]
    raw, applied = switches["A_raw_r"], switches["A_applied_r"]

    changes = tuple(
        x[name] for x in (raw, applied) for name in ("full_to_rest", "rest_to_full")
    )
    fixed_full = counts["A_restF_to_full"], counts["A_full_to_control"]
    head = f"{early['head_pairs']}/{early['pairs']}"

    return cell["name"], *fixed_full, *changes, head


def _number(value: float) -> str:
    """Format a signed cross-entropy difference for the report."""
    return f"{value:+.6f}"


def _period_row(cell: Row, period: str) -> tuple:
    """Display the batched contrast, leave-one-run-out range and changes from base."""
    summary = cell["analysis"][period]
    b = summary["B_D"]
    loo = b["leave_one_out"]

    preferences = "/".join(
        str(b[k]) for k in ("lower_full", "lower_other", "unresolved")
    )
    leave_out = f"{_number(min(loo))} … {_number(max(loo))}"

    a_mean, gap = summary["A_D"]["mean"], summary["gap"]["mean"]
    lead = tuple(map(_number, (a_mean, b["mean"], b["median"], gap)))
    contrasts = ("A_vs_base", "B_vs_base", "B_applied_vs_base")
    from_base = (_number(summary[k]["mean"]) for k in contrasts)
    return cell["name"], *lead, preferences, leave_out, *from_base


def _run_report_row(row: Row) -> tuple:
    """Display the early contrast and leave-one-run-out estimate for one seed."""
    fields = "A_D B_D gap B_vs_base B_D_without_seed"
    return row["profile"], row["seed"], *(_number(row[k]) for k in fields.split())


def _step_row(cell: Row, step: int) -> tuple:
    """Display matched comparisons on A and B at one checkpoint update."""
    counts = cell["counts"][str(step)]
    opposed = f"{counts['model_full_CE_rest']}/{counts['n']}"
    both_worse = f"{counts['B_full_wins_both_worse']}/{counts['n']}"
    fields = "A_r B_r B_full_r_vs_base B_rest_r_vs_base"

    losses = tuple(_number(counts[k]) for k in fields.split())
    return cell["name"], step, opposed, *losses, both_worse


def _cost_row(cell: Row) -> tuple:
    """Display recorded wall time, allocated GPU memory and storage costs."""
    times = (f"{cell[k] / 60:.2f}" for k in ("seconds", "verification_seconds"))
    gibibytes = (f"{cell[k] / 2**30:.2f}" for k in ("peak_bytes", "bytes"))
    return cell["name"], *times, *gibibytes


def _table(headers: str, rows: list[tuple], *, leading: int = 1) -> list[str]:
    """Render a Markdown table with left-aligned labels and right-aligned values."""
    columns = headers.split("|")
    alignment = [":---"] * leading + ["---:"] * (len(columns) - leading)
    data = [columns, alignment, *rows]
    return ["", *("| " + " | ".join(map(str, row)) + " |" for row in data), ""]


def _rank_section(cells: list[Row]) -> list[str]:
    """Explain what the model rank, loss rank and admission columns measure."""
    out = ["## 1. Quadratic rankings on A", ""]
    out.append(
        "At the smaller correction length r, shorten only the longer of full and remainder. Their total displacement lengths can still differ."
    )

    out.append(
        "Opposed means the quadratic favours full but cross-entropy favours remainder. Reverse is the opposite mismatch. A cross-entropy gap within ±0.0001 is unresolved; model ranks are strict. AA means both passed all three gates. Checkpoints from one run share a training trajectory."
    )

    headers = "Configuration|Model: full|CE: rest|Opposed|Reverse|Unresolved|Opposed after penalty removal|CE: rest / AA|Shorter full step|Median total-length ratio"
    out.extend(_table(headers, [_short_rank_row(cell) for cell in cells]))
    out.append(
        "The last column is the ratio of the two total displacement norms, full over remainder. The explicit penalty depends on the total displacement. We subtract it only for scoring and keep the solver and acceptance policy fixed."
    )

    if any(c["comparisons"][0]["undamped_source"] == "reconstructed" for c in cells):
        out.append(
            "For the archived ResNet-50/Cars reference, the undamped quadratic is reconstructed from the stored damped value; the other runs record it directly on the same vectors."
        )

    return out


def _comparator_section(cells: list[Row]) -> list[str]:
    """Explain the matched remainder and two-norm control comparators at F."""
    out = ["## 2. Changing the comparator at fixed full correction", ""]
    out.append(
        "F is the native full correction length. The first comparator is remainder rescaled to F. The two-norm control keeps the full correction's projection along the projected base step and uses the transverse direction from remainder, matching both lengths. Both directions use the same subspace."
    )

    out.append(
        "Raw changes are counted on A before the gates. The final column counts selected pairs involving the classifier at steps 20 and 60; all 15 pairs contribute to the off-block action."
    )

    headers = "Configuration|rest at F → full|full → two-norm control|Native → r: full to rest|Native → r: rest to full|Applied: full to rest|Applied: rest to full|Early head pairs"
    out.extend(_table(headers, [_comparator_row(cell) for cell in cells]))
    return out


def _transfer_section(cells: list[Row]) -> list[str]:
    """Report transfer both relative to the control and relative to the base step."""
    out = ["## 3. Other training batches and the base step", ""]
    out.append(
        "D = CE(full) − CE(two-norm control). Negative favours full. At each checkpoint, average the four disjoint B batches before averaging steps 20 and 60 equally within each run. Step 200 (zero-based) is reported separately."
    )

    out.append(
        "Base is the unmodified K-FAC step. If full is rejected on A, applied full uses the loss of the base step on the batch being compared."
    )
    headers = "Configuration|D A|D B|Median B|B − A|B full/control/tie|B leave-one-out range|Full − base on A|Full − base on B|Applied − base on B"

    for period, title in [("early", "Steps 20 and 60"), ("late", "Step 200")]:
        out.extend(["", "### " + title])
        out.extend(_table(headers, [_period_row(cell, period) for cell in cells]))

    out.append("### Per-run early estimates")
    headers = "Configuration|Seed|D A|D B|B − A|Full − base on B|D B excluding this run"

    out.extend(
        _table(
            headers, [_run_report_row(r) for c in cells for r in run_rows(c, "early")]
        )
    )

    out.extend(["### Relative and absolute preferences at r, by update", ""])
    out.append(
        "The last column counts comparisons on B in which matched full beats matched remainder but both are worse than the unmodified base. Checkpoints in each row come from different runs."
    )
    headers = "Configuration|Step|Opposed|A: full − rest|B: full − rest|B: full − base|B: rest − base|Full wins, both lose"

    steps = [_step_row(cell, step) for cell in cells for step in study.STEPS]
    out.extend(_table(headers, steps, leading=2))

    return out


def _scope_section(cells: list[Row]) -> list[str]:
    """State limits on cross-cell interpretation and describe reported costs."""
    states = sum(len(c["analysis"]["states"]) for c in cells)
    batches = sum(len(c["analysis"]["batches"]) for c in cells)

    out = [
        "## 4. Scope and cost",
        "",
        f"{states} states, {batches} batches, {batches * len(study.MEASURES)} raw cross-entropy values.",
    ]

    out.append(
        "The batches within each checkpoint are disjoint by image ID and file content. Images can recur across checkpoints. B consists of training images evaluated with their own batch-normalisation statistics. ResNet-18 uses ImageNet-1K V1 weights and ResNet-50 uses V2. Cars has 100 complete batches per epoch and CUB has 93; CUB may overlap ImageNet."
    )

    out.append(
        "At a fixed seed, batches can differ across architectures. Cross-cell comparisons are descriptive. Both corrections share a map built from the full Hessian. The estimates describe local changes in the loss at the sampled checkpoints."
    )

    out.append(
        "Measurement time sums capture, A and B, excluding waiting, process start-up and separate validation. Storage includes the pilot run. Peak memory is allocated GPU memory."
    )

    headers = (
        "Configuration|Measurement (min)|Validation (min)|Peak (GiB)|Storage (GiB)"
    )
    out.extend(_table(headers, [_cost_row(c) for c in cells]))

    out.append(
        "`states.csv` contains raw and applied differences for each state. `runs.csv` separates the early average from step 200. `switches.csv` counts strict preference changes at native and matched lengths; a double fallback to base counts as a tie. `matrix.json` includes the numerical results and leave-one-run-out summaries."
    )
    return out


def _matrix_report(cells: list[Row], figures: bool) -> str:
    """Present all comparisons and link the per-cell figures when requested."""
    out = ["# Off-block Hessian corrections to K-FAC steps: replication matrix", ""]

    if any(c["comparisons"][0]["undamped_source"] == "reconstructed" for c in cells):
        out.append(
            "ResNet-50/Cars is the archived reference. Its primary endpoint was D on B, averaged across steps 20 and 60. Model ranking and the fixed-full comparison were exploratory there and specified before measuring the three additional configurations. Only verified main measurements enter the comparisons."
        )
        out.append("")

    sections = (_rank_section, _comparator_section, _transfer_section, _scope_section)
    for section in sections:
        out.extend([*section(cells), ""])

    if figures:
        out.extend(["## Per-state figures", ""])
        for cell in cells:
            name = cell["name"]
            transfer = f"![{name} two-norm comparison]({name}/transfer.png)"

            out.extend([f"### {name}", "", transfer])
            out.extend(["", f"![{name} base comparison]({name}/base.png)", ""])

    return "\n".join(out).rstrip() + "\n"


def _check_matrix_inputs(root: Path) -> None:
    """Require one source version for the named runs and the same CUB split."""
    sources = set()
    cub_splits = set()
    for name, profile in DIRECTION_PROFILES.items():
        cell = root / name

        inputs, frozen = (
            _read(cell / "inventory.json"),
            _read(cell / "freeze/manifest.json"),
        )

        if not _legacy_reference(name, inputs, frozen):
            sources.add(frozen["source_sha256"])
        if profile.data_key == "cub":
            cub_splits.add(inputs["train_sha256"])

    require(len(sources) == 1, "Named configurations use different measurement sources")
    require(len(cub_splits) == 1, "CUB training splits differ")


def _matrix_rows(cells: list[Row]) -> tuple[list[Row], list[Row], list[Row]]:
    """Join state contrasts and collect per-run and preference-change tables."""
    states: list[Row] = []
    runs: list[Row] = []
    switches: list[Row] = []

    for cell in cells:
        name, analysis = cell["name"], cell["analysis"]

        for row, rank in zip(analysis["states"], cell["comparisons"], strict=True):
            require(
                (row["seed"], row["step"]) == (rank["seed"], rank["step"]),
                "Checkpoint order differs",
            )

            states.append(dict(row, profile=name, **rank))

        for period in ("early", "late"):
            runs.extend(run_rows(cell, period))

        for period, scores in analysis["switches"].items():
            switches.extend(
                dict(profile=name, period=period, comparison=k, **v)
                for k, v in scores.items()
            )

    return states, runs, switches


def _draw_matrix(cells: list[Row], destination: Path) -> None:
    """Render transfer and base comparisons for each configuration."""
    from off_block_hessian.reporting.figures.direction import draw

    for cell in cells:
        folder = destination / cell["name"]
        folder.mkdir()
        draw(cell["analysis"]["states"], folder)


def write_matrix(root: Path, destination: Path, *, figures: bool = False) -> None:
    """Export all four checked configurations to a new directory."""
    cells = [checked_cell(root / name, name) for name in DIRECTION_PROFILES]
    _check_matrix_inputs(root)
    states, runs, switches = _matrix_rows(cells)
    destination.mkdir(parents=True, exist_ok=False)

    if figures:
        _draw_matrix(cells, destination)

    write_rows(destination / "states.csv", states)
    write_rows(destination / "runs.csv", runs)
    write_rows(destination / "switches.csv", switches)

    (destination / "matrix.json").write_text(
        json.dumps(cells, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    (destination / "REPORT.md").write_text(
        _matrix_report(cells, figures), encoding="utf-8"
    )


def main() -> None:
    """Parse the cell and output paths, then generate the matrix report."""
    parser = argparse.ArgumentParser(description=__doc__)
    cells_hint = "directory containing the four cell folders"
    parser.add_argument("--cells", type=Path, required=True, help=cells_hint)

    parser.add_argument(
        "--output", type=Path, required=True, help="a new output directory"
    )

    parser.add_argument(
        "--figures", action="store_true", help="render two figures per configuration"
    )
    args = parser.parse_args()

    write_matrix(args.cells, args.output, figures=args.figures)


if __name__ == "__main__":
    main()
