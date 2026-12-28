"""Check that paired estimates retain their assigned random streams."""

import pytest

from off_block_hessian.records import crossing_pairs
from tests.test_observation_exports import write_pair_archive
from tests.test_public_data import _crossing_summary, pair_rows, write_pairs


@pytest.mark.parametrize("field", ["id", "seed"])
def test_public_pairs_reject_foreign_probe_field(tmp_path, field):
    """Reject a borrowed identifier or seed before returning the first pair."""
    rows = list(pair_rows())
    target = rows[-1]["observation"]["stage"]["stream"]
    target[field] = rows[0]["observation"]["stage"]["stream"][field]

    path = tmp_path / "pairs.jsonl"
    write_pairs(path, rows)
    with pytest.raises(ValueError):
        next(crossing_pairs.public_crossing_pairs(path))


def test_primary_pairs_require_probe_identifier(tmp_path):
    """An archived observation requires a probe identifier in addition to its seed."""
    pairs = [row["observation"] for row in pair_rows()]
    del pairs[-1]["layer"]["stream"]["id"]

    path = tmp_path / "pairs.tar.gz"
    write_pair_archive(path, pairs)
    with pytest.raises(ValueError):
        next(crossing_pairs.crossing_pairs(path))


@pytest.mark.parametrize("fields", [("id",), ("seed",), ("id", "seed")])
def test_reconciliation_rejects_swapped_probe_assignments(fields):
    """Exchanging stream fields between partitions preserves all numerical pools."""
    rows = list(pair_rows())
    bundle = _crossing_summary(rows)
    crossing_pairs.reconcile_crossing_pairs(rows, bundle)

    pair = rows[0]["observation"]
    stage, layer = pair["stage"]["stream"], pair["layer"]["stream"]
    for key in fields:
        stage[key], layer[key] = layer[key], stage[key]

    with pytest.raises(ValueError):
        crossing_pairs.reconcile_crossing_pairs(rows, bundle)
