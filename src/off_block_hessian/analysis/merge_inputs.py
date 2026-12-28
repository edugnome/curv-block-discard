"""Select complete stage measurements for single-merge comparisons."""

import csv
import json
from io import StringIO
from pathlib import Path
from typing import NamedTuple

from off_block_hessian.records.article import Record, _data_path, read_data
from off_block_hessian.records.integrity import require, sha, verify_inputs


class Key(NamedTuple):
    """Identify a measurement, including its probe study and training snapshot."""

    bundle: str
    model: str
    snapshot: str
    seed: int


class Panel(NamedTuple):
    """Define the models, training length and probe budget at one snapshot."""

    models: tuple[str, ...]
    epochs: int
    probes: int | None = None
    snapshot: str = "final"
    seeds: tuple[int, ...] = (42, 43, 44)


PAIRED = ("resnet18", "plain_resnet18")
WIDTHS = ("resnet18_w0.5", "resnet18", "resnet18_w2.0", "resnet34")
LONG = "exp8_a1_long_gran_m3000"
SENSITIVITY = "exp8_a1_long"
FIELDS = ("phi", "diag_frob", "coupling", "group_sizes", "test_acc")

PANELS = {
    "exp8": Panel(PAIRED, 100),
    "exp8_a1_v2": Panel(PAIRED, 100, 30),
    "exp8_a1_width": Panel(WIDTHS, 100),
}

PANELS["exp8_a1_imagenet32"] = Panel(PAIRED, 30)
PANELS[LONG] = Panel(PAIRED, 300, 3000)
PANELS["exp8_a2"] = Panel(("resnet50",), 0, snapshot="init", seeds=(42, 43, 44, 45, 46))
PANELS[SENSITIVITY] = Panel(PAIRED, 300, 100)


def metadata(key: Key, row: Record) -> Record:
    """Label the initial head and the alternative probe run separately."""
    panel = PANELS[key.bundle]
    role = "new_head" if key.snapshot == "init" else "trained"
    if key.bundle == SENSITIVITY:
        role = "sensitivity"

    # Table B.1 records 30 probes on 32 images for studies lacking embedded configuration.
    source = "meta.config" if panel.probes is not None else "Table B.1"
    result = dict(key._asdict(), role=role, epochs=panel.epochs)
    result.update(probes=panel.probes or 30, batch_size=32, budget_source=source)
    return dict(result, test_acc=row["test_acc"])


def _unique(items: list[tuple[str, object]]) -> Record:
    """Reject repeated JSON keys before a later value can replace a block."""
    result = dict(items)
    require(len(items) == len(result), "Duplicate key in measurement data")
    return result


def _check_panel(name: str, data: Record) -> None:
    """Validate the study budget against the panel's registered configuration."""
    panel = PANELS[name]
    if panel.probes is not None:
        config = data.pop("meta")["config"]
        require(config["n_probes"] == panel.probes, f"{name}: wrong probe count")

        require(config["hessian_batch_size"] == 32, f"{name}: wrong batch size")
        epochs = config["training"]["epochs"]
        require(epochs == panel.epochs, f"{name}: wrong training length")
    require(data.keys() == set(panel.models), f"{name}: unexpected study contents")


def _select(name: str, data: Record) -> dict[Key, Record]:
    """Keep the recorded fraction and the block norms from the same probe run."""
    panel = PANELS[name]
    expected = {f"seed_{s}" for s in panel.seeds}
    selected = {}

    for model in panel.models:
        rows = data[model][panel.snapshot]["seeds"]
        if not isinstance(rows, dict) or rows.keys() != expected:
            raise ValueError(f"{model}: invalid seeds")

        for seed in panel.seeds:
            key = Key(name, model, panel.snapshot, seed)
            row = rows[f"seed_{seed}"]
            selected[key] = {field: row[field] for field in FIELDS}

            acc = row["test_acc"]
            valid = type(acc) in (float, int) and 0 <= acc <= 1
            require(valid, f"{key}: invalid test accuracy")

    return selected


def load_bundle(name: str, raw: bytes) -> dict[Key, Record]:
    """Read all model and seed combinations at the study's designated snapshot."""
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
        require(isinstance(data, dict), "Expected a study object")
        _check_panel(name, data)

        return _select(name, data)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid measurement in {name}: {exc}") from exc


def _inventory(root: Path) -> dict[str, Record]:
    """Read one file digest and one scientific-field digest per study."""
    raw = read_data(root, "study/merge-inputs.tsv")
    reader = csv.DictReader(StringIO(raw.decode()), delimiter="\t")

    fields = ["bundle", "snapshot", "seed_records", "source_file_sha256"]
    fields.extend(["local_file_sha256", "matched_scientific_fields_sha256"])

    require(reader.fieldnames == fields, "Unexpected merge inventory columns")
    pins: dict[str, Record] = {}
    for row in reader:
        require(None not in row and all(row.values()), "Incomplete merge inventory")
        name = row["bundle"]

        require(name not in pins, f"Duplicate merge study: {name}")
        pins[name] = row
    require(pins.keys() == PANELS.keys(), "Unexpected merge study roster")
    return pins


def _fields_digest(rows: dict[Key, Record]) -> str:
    """Recreate the inventory's nested model, snapshot and seed keys."""
    selected: Record = {}
    for key, row in rows.items():
        model = selected.setdefault(key.model, {})
        model.setdefault(key.snapshot, {})[f"seed_{key.seed}"] = row

    text = json.dumps(selected, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha(text.encode())


def check_sensitivity(rows: dict[Key, Record]) -> None:
    """Require matching group sizes and accuracy at each remeasured checkpoint."""
    for key, row in rows.items():
        if key.bundle != SENSITIVITY:
            continue
        main = rows.get(key._replace(bundle=LONG))

        fields = ("group_sizes", "test_acc")
        if main is None or any(main[field] != row[field] for field in fields):
            raise ValueError(f"Unmatched sensitivity checkpoint: {key}")


def read_panel(root: Path, name: str, pin: Record | None = None) -> dict[Key, Record]:
    """Use the same bytes for checksum verification and block reconstruction."""
    path = _data_path(root, f"reporting/{name}/results.json")
    raw = path.read_bytes()
    if pin is None:
        return load_bundle(name, raw)

    require(sha(raw) == pin["local_file_sha256"], f"{name}: study checksum mismatch")
    rows = load_bundle(name, raw)
    require(pin["snapshot"] == PANELS[name].snapshot, f"{name}: wrong snapshot")
    require(pin["seed_records"] == str(len(rows)), f"{name}: wrong sample size")

    expected = pin["matched_scientific_fields_sha256"]
    require(_fields_digest(rows) == expected, f"{name}: changed scientific fields")
    return rows


def verified(root: Path) -> dict[Key, Record]:
    """Check the source files and selected measurements against both inventories."""
    verify_inputs(root)
    result = {}
    for name, pin in _inventory(root).items():
        result.update(read_panel(root, name, pin))

    check_sensitivity(result)
    return result
