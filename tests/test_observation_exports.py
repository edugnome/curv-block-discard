"""Readable exports retain raw identity, precision and undefined outcomes."""

from __future__ import annotations

import io
import json
import math
import tarfile

# isort: split

from collections.abc import Iterable
from itertools import product
from pathlib import Path

import pytest

from off_block_hessian.experiments.crossing.verify import streams
from off_block_hessian.records.article import Record
from off_block_hessian.reporting import exports


def test_seed_rows_keep_model_checkpoint_and_exact_payload():
    """Preserve the observation, model and checkpoint across a JSON round trip."""
    value = 0.12345678901234567
    payload = {"phi": value, "test_acc": None, "diag_frob": {"a": 2.0}}

    rows = list(exports.seed_rows("exp8", {"net": {"final": {"seeds": {"seed_42": payload}}}}))
    assert rows == [
        {"bundle": "exp8", "cell": ["net", "final"], "seed": 42, "observation": payload}
    ]
    assert json.loads(json.dumps(rows))[0]["observation"]["phi"] == value


def test_nonfinite_encoding_is_explicit_strict_json_and_distinct_from_missing():
    """Distinguish signed infinities and NaN from a missing observation in JSON."""
    actual = exports.encode_nonfinite({"values": [math.nan, math.inf, -math.inf, None, 1.25]})

    assert json.loads(json.dumps(actual, allow_nan=False)) == {
        "values": [
            {"nonfinite": "NaN"},
            {"nonfinite": "+Infinity"},

            {"nonfinite": "-Infinity"},
            None,
            1.25,
        ]
    }


def test_validity_repeat_keeps_cohort_and_step_without_inventing_seed():
    """Keep repeat identity and reject duplicate trajectory steps."""
    data = {"seeds": {"seed_42": {"probes": [{"step": 1500, "t_star": math.nan}]}}}
    (row,) = exports.validity_rows("exp11_kfac_seam", data)
    assert (row["bundle"], row["seed"], row["step"], row["direction"]) == (
        "exp11_kfac_seam",

        42,
        1500,
        "kfac",
    )
    assert math.isnan(row["observation"]["t_star"])

    data["seeds"]["seed_42"]["probes"].append({"step": 1500})
    with pytest.raises(ValueError):
        list(exports.validity_rows("exp11_kfac_seam", data))


def test_seed_rows_reject_ambiguous_seed_labels():
    """Reject an ambiguous training-seed label."""
    with pytest.raises(ValueError):
        list(exports.seed_rows("exp8", {"seeds": {"42-repeat": {}}}))


def crossing_streams() -> dict[tuple[str, int, str], Record]:
    """Use the registered probe assignments for synthetic pair envelopes."""
    return {(s["cell"], s["replicate"], s["partition"]): s for s in streams()}


def pair_component(stream: Record, diagonal: list[float], full: float) -> Record:
    """Construct a valid component envelope for supplied squared norms."""
    groups = [
        {"name": f"g{i}", "size": i + 1, "parameters": [f"p{i}"]} for i in range(len(diagonal))
    ]
    identity = {key: stream[key] for key in ("cell", "replicate", "partition")}

    return {
        **identity,
        "schema": 1,
        "n_probes": 100,
        "groups": groups,

        "diag_sq": diagonal,
        "full_sq": full,
        "diag_frob_returned": {f"g{i}": math.sqrt(v) for i, v in enumerate(diagonal)},
        "phi_returned": 1 - math.fsum(diagonal) / full,

        "stream": stream,
    }


def write_pair_archive(path: Path, pairs: Iterable[Record]) -> None:
    """Store the supplied pairs alongside a path-traversal member for the extraction check."""
    with tarfile.open(path, "w:gz") as archive:
        for pair in pairs:
            label = f"crossing/{pair['cell']}/pair-{pair['replicate']:02d}.json"
            _add_member(archive, label, json.dumps(pair).encode())

        _add_member(archive, "../../planted.py", b"not executed or extracted")


def _add_member(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    """Write one archive member directly from bytes with its size set."""
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


def write_pairs(path: Path, *, duplicate: bool = False, missing: bool = False):
    """Create an archive whose replications have distinct stage and layer estimates."""
    seeds = (42, 43, 44)
    models = ("resnet18", "plain_resnet18")
    indices = list(product(seeds, models, ("B0", "B1"), range(30)))

    if missing:
        indices.pop()
    if duplicate:
        indices.append(indices[0])

    assignments = crossing_streams()
    pairs = [_archive_pair(assignments, *key) for key in indices]
    write_pair_archive(path, pairs)
    return dict(zip(indices, pairs, strict=True))


def _archive_pair(assignments, seed: int, model: str, batch: str, index: int) -> Record:
    """Give each archived replicate its own squared norms and assigned streams."""
    cell = f"s{seed}-{model}-{batch}"
    stage = assignments[cell, index, "stage"]
    layer = assignments[cell, index, "layer"]

    return dict(
        cell=cell, replicate=index,
        stage=pair_component(stage, [1.2 + index / 32], 2.3 + index / 64),
        layer=pair_component(layer, [0.8 + index / 64], 1.9 + index / 32),
    )


def test_crossing_pairs_retain_all_observations_without_extracting(tmp_path):
    """Read every labelled pair in place and leave the archive as the only file."""
    path = tmp_path / "records.tar.gz"
    expected = write_pairs(path)
    rows = list(exports.crossing_pairs(path))
    assert len(rows) == len(expected)

    actual = {
        (r["seed"], r["model"], r["batch"], r["index"]): r["observation"] for r in rows
    }
    assert actual == expected
    assert set(tmp_path.iterdir()) == {path}


@pytest.mark.parametrize("mode", ["duplicate", "missing"])
def test_crossing_pairs_fail_on_duplicate_or_incomplete_family(tmp_path, mode):
    """Reject a repeated or missing replicate before returning any observations."""
    path = tmp_path / "records.tar.gz"

    write_pairs(path, **{mode: True})
    with pytest.raises(ValueError):
        next(exports.crossing_pairs(path))


def test_export_missing_input_does_not_create_output(tmp_path):
    """A missing input raises before the destination is created."""
    with pytest.raises(ValueError):
        exports.export_tables(tmp_path / "absent", tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_flat_derived_export_is_separate_and_retains_all_pairs(tmp_path):
    """Match every exported change to the original proposal and its baseline."""
    from off_block_hessian.reporting.exports import export_proposal_rows
    from tests.test_proposal_diagnostics import _full_proposals

    root = tmp_path / "source"
    path = root / "reporting" / "exp7" / "results.json"
    path.parent.mkdir(parents=True)

    data = _full_proposals()
    path.write_text(json.dumps(data))
    output = tmp_path / "derived"
    counts = export_proposal_rows(root, output)
    rows = (output / "proposal-decomposition.jsonl").read_text().splitlines()

    expected = {}
    for arm, method in data.items():
        for seed, series in method["seeds"].items():
            for raw in series["model_decrease"]:
                expected[arm, seed, raw["step"]] = raw

    assert counts["proposal-decomposition"] == len(rows) == len(expected)
    for row in map(json.loads, rows):
        raw = expected.pop((row["arm"], row["seed"], row["step"]))
        assert row["delta_loss"] == raw["loss_d1"] - raw["loss_d0"]
        assert row["delta_m"] == raw["m_proposal"] - raw["m_kfac"]


def test_residual_contrast_export_is_separate_and_requires_new_directory(tmp_path):
    """Export scale and norm controls separately and reject an existing destination directory."""
    from collections import Counter

    from off_block_hessian.reporting.exports import export_residual_contrasts
    from tests.residual_records import build_bundle

    bundle = build_bundle(tmp_path)
    path = tmp_path / "reporting" / "residual_ablation_v2" / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(bundle))

    destination = tmp_path / "out"
    counts = export_residual_contrasts(tmp_path, destination)
    rows = (destination / "residual-contrasts.jsonl").read_text().splitlines()

    assert counts == Counter(json.loads(row)["type"] for row in rows)
    with pytest.raises(FileExistsError):
        export_residual_contrasts(tmp_path, destination)
