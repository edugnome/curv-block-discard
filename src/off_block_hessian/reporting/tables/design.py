"""Describe the study design and count independent runs and saved checkpoints."""

import csv
from pathlib import Path

from off_block_hessian.records.article import State, paired_states, read_study
from off_block_hessian.reporting.rows import body, row


def _sample(keys: list[State], role: str, network: str, dataset: str) -> str:
    """Count trajectories within one network–dataset combination."""
    seeds = sorted({seed for _, seed, _ in keys})
    if not seeds:
        raise ValueError(f"No runs for {network} on {dataset}")

    label = ", ".join(map(str, seeds))
    if seeds == list(range(seeds[0], seeds[-1] + 1)):
        label = f"{seeds[0]}--{seeds[-1]}"
    return row(role, f"{network}, {dataset}", label, len(seeds), len(keys))


def _cohorts(root: Path) -> str:
    """Keep the initial study separate from the four fine-tuning configurations."""
    primary = paired_states(root, "P")
    rows = []
    cells = ("resnet50-cars", "resnet50-cub", "resnet18-cars", "resnet18-cub")

    for index, cell in enumerate(cells):
        model, data = cell.split("-")
        keys = [key for key in primary if key[0] == cell]

        role = ("Reference", "Extension", "", "")[index]
        label = "CUB" if data == "cub" else "Cars"
        rows.append(_sample(keys, role, "ResNet-" + model[6:], label))

    pilot = read_study(root, "causal_pilot")["rows"]
    keys = [("resnet50-cars", x["seed"], x["step"]) for x in pilot]
    rows.append(r"\midrule")
    rows.append(_sample(keys, "Initial (Appendix D)", "ResNet-50", "Cars"))
    return body(rows)


def tables(root: Path) -> dict[str, str]:
    """Combine the stated comparisons with the observed sampling units."""
    path = root / "data/study/comparisons.csv"
    with path.open(encoding="utf-8", newline="") as source:
        comparisons = body(row(*item.values()) for item in csv.DictReader(source))

    return {"main.1": comparisons, "B.1": _cohorts(root)}
