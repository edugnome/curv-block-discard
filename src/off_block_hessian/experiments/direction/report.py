"""Summarise verified direction observations from scalar receipts."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from off_block_hessian.analysis import directions
from off_block_hessian.analysis.direction_matrix import checked_cell

from . import require
from .cli import guard_run
from .records import atomic_json, exclusive, read, sha


def incomplete(root: Path) -> str:
    """List unfinished seeds and failed attempts using the receipt ledger."""

    heading = "# INCOMPLETE — direction comparison"
    message = "The primary estimate requires the outstanding technical checks below."
    lines = [heading, "", message, "", "| Seed | Missing receipts |", "|---:|:---|"]

    for s in directions.SEEDS:
        folder = root / "E4" / f"seed_{s}"
        missing = [
            x for x in ("capture", "A", "B") if not (folder / f"{x}.json").exists()
        ]

        lines.append(f"| {s} | {', '.join(missing) or 'verify or summary'} |")
    for p in sorted((root / "attempts").glob("*.json")):
        r = read(p)

        lines.append(
            f"\n- {r.get('cmd', 'state')} {r.get('seed')}/{r.get('step', '—')} {r.get('phase')}: {r['error']}"
        )
    return "\n".join(lines) + "\n"


def _sign_line(item: dict) -> str:
    """Format the signed mean and counts in the three preference categories."""
    return f"{item['mean']:+.6f} ({item['lower_full']}/{item['lower_other']}/{item['unresolved']})"


def _seed_table(stats: dict) -> list[str]:
    """Show signed contrasts and leave-one-run-out means by seed."""

    keys = ["A_D", "B_D", "gap", "B_vs_base", "B_raw", "B_vs_rest_F", "B_vs_scaled"]
    out = [
        "| Seed | D A | D B | B − A | B: base | B: rest | B: rest_F | B: scaled base | D B excluding this seed |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for i, seed in enumerate(directions.SEEDS):
        nums = [stats[k]["values"][i] for k in keys] + [
            stats["B_D"]["leave_one_out"][i]
        ]
        out.append(f"| {seed} | " + " | ".join(f"{x:+.6f}" for x in nums) + " |")

    for key in ("mean", "median"):
        out.append(
            f"| {key} | " + " | ".join(f"{stats[k][key]:+.6f}" for k in keys) + " | — |"
        )
    return out


def _comparators(stats: dict) -> list[str]:
    """Keep the matched control separate from the raw remainder and base."""
    lines = [
        "| Full minus… | A mean | A median | B mean | B median | B: full / other / unresolved |",
        "|:---|---:|---:|---:|---:|---:|",
    ]

    labels = {"D": "two-norm control", "vs_base": "K-FAC", "raw": "raw remainder"}
    labels["vs_rest_F"] = "remainder at full length"
    labels["vs_scaled"] = "scaled K-FAC"
    labels["applied_vs_base"] = "K-FAC (after A gate)"

    for key, label in labels.items():
        a, b = stats["A_" + key], stats["B_" + key]
        lines.append(
            f"| {label} | {a['mean']:+.6f} | {a['median']:+.6f} | {b['mean']:+.6f} | {b['median']:+.6f} | {b['lower_full']}/{b['lower_other']}/{b['unresolved']} |"
        )

    return lines


def _counts(group: dict) -> list[str]:
    """Tabulate preference changes and joint rejections for each comparison."""
    out = [
        "| Split and comparison | Full | Rest | Unresolved | Full → rest | Rest → full | Both rejected |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]

    fields: tuple[str, ...] = ("lower_full", "lower_rest", "unresolved")
    fields += ("full_to_rest", "rest_to_full", "both_rejected")
    for label, row in group.items():
        cells = " | ".join(str(row[key]) for key in fields)
        out.append(f"| {label} | {cells} |")

    return out


def _historical(root: Path) -> list[str]:
    """Report the optional pilot measurements separately from the fresh runs."""
    path = root / "E2/summary.json"
    if not path.is_file():
        return []

    summary = read(path)
    files = summary["files"]
    folder = path.parent
    heading = ["## Saved pilot states", ""]

    for name in files:
        receipt = folder / name
        safe = receipt.name == name and receipt.resolve() == receipt
        require(safe, f"Invalid pilot receipt: {name}")

    # Some historical scalar archives retain only the pilot summary.
    if files and not any((folder / name).exists() for name in files):
        if "registration_schema" not in read(root / "inventory.json"):
            message = "Only the pilot summary is available. The analysis treats it separately from the main run."
            return [*heading, message]

    draws = []
    for name, checksum in files.items():
        receipt = folder / name
        require(sha(receipt) == checksum, f"Invalid pilot receipt: {name}")
        draws.append(read(receipt))

    status = f"{summary['status']}: {len(files)} pilot subspaces on A, analysed separately from the main run."
    details = _pilot_details(draws) if draws else []
    return [*heading, status, *details]


def _pilot_details(draws: list[dict]) -> list[str]:
    """Show the pilot’s own scores and anchor discrepancies, separately from the main run."""
    scores = [directions.preference(r["D_A"]) for r in draws]
    counts = f"{scores.count(-1)}/{scores.count(1)}/{scores.count(0)}"
    checkpoints = sorted({(x["seed"], x["step"]) for x in draws})
    errors = [x["error"] for r in draws for x in r["anchors"]]

    note = (
        f"{len(errors)} anchors; maximum absolute CE discrepancy {max(errors):.8g}. "
        "Replayed strict gates agree. D A = full minus the control along the projected "
        "axis."
    )

    scope = f"Paired draws within {len(checkpoints)} checkpoints."
    out = [f"Full / control / unresolved: {counts}. {scope}", "", note, ""]

    out.extend(
        ["| Seed | Step | Primary D A | Sensitivity D A |", "|---:|---:|---:|---:|"]
    )

    for seed, step in checkpoints:
        scores_by_draw = {
            x["draw"]: x["D_A"] for x in draws if (x["seed"], x["step"]) == (seed, step)
        }

        values = [
            f"{scores_by_draw[key]:+.6f}" if key in scores_by_draw else "—"
            for key in ("primary", "sensitivity")
        ]
        out.append(f"| {seed} | {step} | " + " | ".join(values) + " |")

    return out


def _verdict(contrast: dict) -> str:
    """Describe the mean using the declared resolution band."""
    labels = {-1: "lower for full", 0: "unresolved", 1: "higher for full"}
    return labels[directions.preference(contrast["mean"])]


def _transfer_summary(early: dict) -> str:
    """Summarise the matched-control transfer and its leave-one-out sensitivity."""
    a, b = early["A_D"], early["B_D"]
    loo = b["leave_one_out"]

    preference = directions.preference
    stable = all(preference(x) == preference(b["mean"]) for x in loo)

    paired = zip(a["values"], b["values"], strict=True)
    same = sum(preference(x) == preference(y) == -1 for x, y in paired)
    stability = "was stable" if stable else "changed"

    outcome = f"On the four disjoint batches B the early mean was {_verdict(b)}: {_sign_line(b)}."
    n_runs = len(a["values"])
    agreement = f"Full was lower on both A and B in {same}/{n_runs} runs."
    sensitivity = f"Leaving one run out gave [{min(loo):+.6f}, {max(loo):+.6f}]; the mean's category {stability}."
    return " ".join((outcome, agreement, sensitivity))


def _overview(early: dict, profile: str) -> list[str]:
    """Explain the contrasts on the construction and transfer batches."""
    heading = f"# Direction comparison: {profile}"

    convention = (
        "Verified K-FAC trajectories. Signed differences in mean cross-entropy, full minus comparator. "
        "Negative favours full. Counts are full / comparator / unresolved (±0.0001, descriptive only)."
    )

    a, b = early["A_D"], early["B_vs_base"]
    construction = f"With both lengths matched, the early mean on A was {_verdict(a)}: {_sign_line(a)}."
    base = f"Full versus the actual K-FAC step: A {_sign_line(early['A_vs_base'])}, B {_sign_line(b)}."
    applied = f"On B the mean was {_verdict(b)}. With the acceptance test fixed on A: B {_sign_line(early['B_applied_vs_base'])}."

    out = [heading, "", convention, "", construction, _transfer_summary(early)]
    out.extend([base + " " + applied, ""])
    return out


def _comparison_tables(title: str, stats: dict, *, description: str = "") -> list[str]:
    """Show the matched and auxiliary contrasts for one group of steps."""
    lines = [title, ""]
    if description:
        lines.extend([description, ""])

    lines.extend([*_seed_table(stats), "", *_comparators(stats), ""])
    return lines


def _preference_section(switches: dict) -> list[str]:
    """Show where scaling or applying the gate changes the preferred candidate."""

    description = (
        "Compare full with rest at unit scale, the shorter common correction length (_r) and the longer (_R). "
        "Switches are relative to unit within the same raw/applied comparison. B denotes the mean of four losses. "
        "Apply the three acceptance tests on A only. Rejection returns the base loss on the batch being evaluated. Double rejection counts as an applied tie."
    )

    lines = ["## Preference changes by checkpoint", "", description, ""]
    for tag, title in [("early", "Steps 20 and 60"), ("late", "Step 200")]:
        lines.extend(["### " + title, "", *_counts(switches[tag]), ""])

    return lines


def _run_cost(root: Path) -> list[str]:
    """Summarise the smoke and measurement workloads separately."""
    smoke, verified = read(root / "E3/summary.json"), read(root / "E4/verified.json")
    hardware = read(root / "inventory.json")["hardware"][0]

    totals = list(verified["seeds"].values())
    seconds = {
        k: sum(row["seconds"][k] for row in totals) for k in ("capture", "A", "B")
    }

    smoke_seconds = sum(smoke["seconds"].values())
    smoke_note = (
        f"Smoke trajectory: {smoke['readings']} trial reads, including the reversed pass, maximum spread {smoke['max_repeat_spread']:.7g}. "
        f"Excluded from the main comparison. Smoke capture and measurements {smoke_seconds:.1f} s."
    )

    peak = max(row["peak_cuda_allocated"] for row in totals) / 2**30
    size = verified["bytes"] / 2**30
    phase_times = f"Capture {seconds['capture']:.1f} s, A {seconds['A']:.1f} s, B {seconds['B']:.1f} s, final validation {verified['cost']['seconds']:.1f} s."
    workload = f"Main comparison: {verified['rows']} batches and {verified['observations']} raw CE values."

    resources = (
        "Synchronous phase totals exclude queue time and interpreter startup. "
        f"Peak allocated {peak:.2f} GiB; run storage at verification {size:.2f} GiB. {hardware} (GPU, driver, MiB)."
    )
    return [smoke_note, " ".join((workload, phase_times, resources))]


def _measurement_checks(root: Path) -> str:
    """Summarise residuals, HVP work and files excluded by the transfer draws."""
    main = root / "E4"
    checkpoints = [(s, t) for s in directions.SEEDS for t in directions.STEPS]
    construction = [read(main / f"seed_{s}" / f"{t}-A.json") for s, t in checkpoints]

    counts = [row["geometry"]["hvp"] for row in construction]
    blocks = sum(row["block_probes"] for row in counts)
    hvps = sum(v for row in counts for k, v in row.items() if k != "block_probes")

    transfer = [read(main / f"seed_{s}" / f"{t}-B.json") for s, t in checkpoints]
    collisions = sum(len(row["duplicate_ids_skipped"]) for row in transfer)

    relative = ("norm_control_relerr", "norm_displacement_relerr", "outside_U_relerr")
    correction, displacement, outside = (
        max(row["control"][k] for row in construction) for k in relative
    )
    gram = max(row["control"]["gram_after"] for row in construction)

    workload = f"Across {len(construction)} states: {hvps} logical full HVPs and {blocks} block probes."
    residuals = f"Worst relative errors: correction {correction:.4g}, displacement {displacement:.4g}, outside span {outside:.4g}; maximum absolute whitened Gram error {gram:.4g}."
    duplicates = f"Duplicate files excluded during B draws: {collisions}."
    return " ".join((workload, residuals, duplicates))


def _interpretation_limits() -> list[str]:
    """Distinguish the measured contrast from causal and training outcomes."""

    control = (
        "The control keeps the full correction’s projection on the projected base-step axis and takes the transverse direction from the remainder. "
        "Both arms share an operator built using the full Hessian. "
        "The comparison measures the combined effect of all off-block terms in the residual."
    )

    inputs = (
        "Each state uses 320 distinct training images by ID and file hash. Different states can reuse images. "
        "Training-mode BatchNorm uses the statistics of each training minibatch."
    )

    outcome = (
        "Only the plain K-FAC step updates the trajectory. The loss comparisons describe local effects at the sampled steps. "
        "See `analysis.json` for all state and run contrasts."
    )
    return ["## Interpretation limits", "", control, inputs + " " + outcome]


def render(root: Path, result: dict, profile: str, *, figures: bool = False) -> str:
    """Explain the estimates, checks and limits of the verified comparison."""
    description = (
        "D = CE(full) − CE(ctrl_U), before acceptance. Average B1–B4 within each state, then weight the two steps equally within each run. "
        "Columns labelled by a comparator are raw full minus that comparator. The last column is the mean across the other four runs."
    )

    heading = "## Main comparison: steps 20 and 60"
    early = result["early"]
    lines = _overview(early, profile)
    lines.extend(_comparison_tables(heading, early, description=description))

    if figures:
        lines.extend(["![Full minus control on A and B](transfer.png)", ""])
        lines.extend(["![Both candidates versus base](base.png)", ""])

    lines.extend(_comparison_tables("## Step 200 separately", result["late"]))
    lines.extend(_preference_section(result["switches"]))
    lines.extend([*_historical(root), "", "## Checks and cost", ""])
    lines.extend([*_run_cost(root), "", _measurement_checks(root), ""])
    lines.extend(_interpretation_limits())

    return "\n".join(lines) + "\n"


def report(root: Path, out: Path, profile: str, *, figures: bool = False) -> None:
    """Read scalar receipts as data and write the report to a new directory."""
    root, out = root.resolve(), out.resolve()
    guard_run(root, out)
    if out.exists():
        raise FileExistsError(f"Report output already exists: {out}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".direction-report-", dir=out.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()

        if (root / "E4/verified.json").is_file():
            _complete_report(root, folder, profile, figures=figures)
        else:
            exclusive(folder / "REPORT.md", incomplete(root).encode())

        folder.rename(out)


def _complete_report(root: Path, folder: Path, profile: str, *, figures: bool) -> None:
    """Validate the receipts, then write the analysis and its presentation."""
    stats = checked_cell(root, profile)["analysis"]

    if (root / "E4/summary/summary.json").is_file():
        require(
            directions.check_reference(root / "E4") == stats, "Archived summary differs"
        )

    atomic_json(folder / "analysis.json", stats)
    if figures:
        from off_block_hessian.reporting.figures.direction import draw

        draw(stats["states"], folder)

    exclusive(
        folder / "REPORT.md", render(root, stats, profile, figures=figures).encode()
    )
