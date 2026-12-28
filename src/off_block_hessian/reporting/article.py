"""Build the article and supplement tables from the measured observations."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module

# isort: split

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from off_block_hessian.analysis import block_pairs
from off_block_hessian.records.article import mass_states, paired_states
from off_block_hessian.records.verification import verify

SECTIONS = ("design", "pilot", "comparisons", "transfer", "quadratic", "profiles")


@contextmanager
def destination(root: Path, output: Path) -> Iterator[Path]:
    """Publish results only when every requested computation has succeeded."""
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    target = output.resolve()

    for folder in ("src", "tests", "data", "figures", "tools", ".git", ".venv"):
        if target.is_relative_to((root / folder).resolve()):
            raise ValueError(f"Output overlaps {folder}: {output}")

    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp) / "results"
        work.mkdir()
        yield work

        if target.is_symlink() or target.exists():
            raise FileExistsError(f"Output already exists: {target}")
        work.rename(target)


def _index(root: Path) -> list[dict[str, str]]:
    """Read table labels in manuscript order, distinguishing the two documents."""
    with (root / "data/study/tables.csv").open(encoding="utf-8", newline="") as source:
        items = list(csv.DictReader(source))

    if not items or len({x["table"] for x in items}) != len(items):
        raise ValueError("Missing or repeated table identifier")
    return items


def _calculate(root: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Run each analysis once and reject collisions between table identifiers."""
    tables: dict[str, str] = {}
    summaries = {"block_pairs": block_pairs.summary(root)}

    for name in SECTIONS:
        section = import_module(".tables." + name, __package__)
        values = section.tables(root)

        duplicate = tables.keys() & values.keys()
        if duplicate:
            raise ValueError(f"Repeated table numbers: {sorted(duplicate)}")
        tables.update(values)

        if hasattr(section, "summary"):
            summaries[name] = section.summary(root)

    from off_block_hessian.analysis import model_examples

    from . import numbers

    summaries["examples"] = model_examples.summary()
    summaries["supporting"] = numbers.summary(root, summaries["profiles"]["training"])
    return tables, summaries


def _write_tables(root: Path, output: Path, tables: dict[str, str]) -> None:
    """Write editable table bodies and a single text copy in reading order."""
    index = _index(root)
    diff = tables.keys() ^ {item["table"] for item in index}
    if diff:
        raise ValueError(f"Unexpected or missing tables: {sorted(diff)}")

    directory = output / "tables"
    for document in ("main", "s1"):
        (directory / document).mkdir(parents=True)

    with (output / "tables.txt").open("x", encoding="utf-8") as stream:
        for item in index:
            key = item["table"]
            name = item["filename"]
            text = tables[key]

            if not text.strip() or Path(name).name != name or not name.endswith(".tex"):
                raise ValueError(f"Invalid table body or path for {key}")
            document = "main" if key.startswith("main.") else "s1"
            path = directory / document / name

            with path.open("x", encoding="utf-8") as tex:
                tex.write(text.rstrip() + "\n")
            print(f"Table {key}: {item['title']}", file=stream)
            print(text.rstrip(), "\n", file=stream)


def _save(output: Path, data: object) -> None:
    """Write strict JSON, preserving the recorded precision of measurements."""
    with output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def reproduce(root: Path, output: Path, *, tables_only: bool = False) -> None:
    """Recalculate tables, plotted coordinates and optionally the vector PDFs."""
    from .figures.article import build

    with destination(root, output) as folder:
        checks = verify(root)
        tables, summaries = _calculate(root)
        _write_tables(root, folder, tables)

        _save(folder / "verification.json", checks)
        _save(folder / "summary.json", summaries)
        build(root, folder / "figures", tables_only=tables_only)


def _loss_rows(root: Path) -> Iterator[dict[str, Any]]:
    """Yield measured losses, excluding repeat readings used for quality checks."""
    for draw in ("P", "S", "M"):
        source = mass_states(root) if draw == "M" else paired_states(root, draw)

        for (cell, seed, step), record in source.items():
            key = dict(cell=cell, seed=seed, step=step, draw=draw)
            a = record if draw == "M" else record["a"]

            yield dict(key, batch="A", **a["reads"][0])
            if draw != "M":
                for batch, readings in record["b"]["reads"].items():
                    yield dict(key, batch=batch, **readings[0])


def export(root: Path, output: Path) -> None:
    """Export the unrounded trial losses and observation tables by study."""
    with destination(root, output) as folder:
        checks = verify(root)
        rows = _loss_rows(root)
        first = next(rows)

        with (folder / "losses.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)

        _save(folder / "verification.json", checks)
        block_pairs.export(root, folder / "merges")
        _export_studies(root, folder)


def _export_studies(root: Path, output: Path) -> None:
    """Rebuild the observation tables and the two sets of loss contrasts."""
    from . import measurement_tables
    from .exports import export_proposal_rows, export_residual_contrasts, export_tables

    data = root / "data"
    measurement_tables.export(root, output)
    export_tables(data, output / "studies")
    export_proposal_rows(data, output / "proposals")
    export_residual_contrasts(data, output / "contrasts")
