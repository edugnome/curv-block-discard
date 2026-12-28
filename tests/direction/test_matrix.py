"""Check matched comparisons and replication summaries on scalar records."""

from copy import deepcopy

import pytest

from off_block_hessian.analysis import direction_matrix as matrix
from off_block_hessian.analysis.directions import SEEDS


def checkpoint(shorter="rest"):
    """Make a checkpoint whose rankings differ across common lengths."""
    values = dict(base=1.5, full=0.8, rest=0.9, full_B=1.2, rest_F=0.5, ctrl_U=0.85)
    models = {}
    norms = dict(base=1.0, full=1.0, rest=1.5, full_B=0.8, rest_F=1.3)
    scores = dict(base=2.0, full=-1.0, rest=1.5, full_B=0.1, rest_F=1.0)

    for key, norm in norms.items():
        m = scores[key]
        models[key] = dict(norm=norm, model=m, undamped=m - 0.5 * norm**2)
    gates = {k: {"accepted": True} for k in models if k != "base"}

    geometry = {"selected_pairs": [["stem", "head"], ["layer2", "layer3"]]}
    state = dict(models=models, scales={"shorter": shorter}, reads=[values])
    return dict(state, gates=gates, geometry=geometry)


@pytest.mark.parametrize("full,rest", [("full_B", "rest"), ("full", "rest_F")])
def test_match_follows_the_shorter_arm_and_uses_total_norm(full, rest):
    """Select the shorter common correction length and compare total step norms."""
    a = checkpoint("rest" if rest == "rest" else "full")
    b = dict(full=1.8, base=1.5, rest=2.0, full_B=1.9, rest_F=2.3)
    r = matrix.rank_state(a, b, historical=False)

    m, loss = a["models"], a["reads"][0]
    assert r["ratio_r"] == pytest.approx(m[full]["norm"] / m[rest]["norm"])
    assert r["A_r"] == pytest.approx(loss[full] - loss[rest])
    assert r["A_F"] == pytest.approx(loss["full"] - loss["rest_F"])
    assert r["B_r"] == pytest.approx(b[full] - b[rest])

    assert r["model_r"] < 0 and r["undamped_r"] < 0 and r["AA_r"]
    assert r["head_pairs"] == 1 and r["pairs"] == 2
    c = matrix.rank_counts([r])
    assert c["model_full_CE_rest"] == 1 and c["reverse"] == 0
    assert c["B_full_wins_both_worse"] == c["A_restF_to_full"] == 1

    for v in m.values():
        del v["undamped"]
    recovered = matrix.rank_state(a, b, historical=True)
    assert recovered["undamped_r"] == pytest.approx(r["undamped_r"])

    with pytest.raises(ValueError):
        matrix.rank_state(a, b, historical=False)


def test_count_reverse_or_unresolved_without_calling_them_replications():
    """Keep reverse preferences and ties out of the primary count."""
    a = checkpoint()
    r = matrix.rank_state(a, a["reads"][0], historical=False)
    rows = [dict(r, model_r=0), dict(r, A_r=-0.3, model_r=0.2), dict(r, A_r=0.00001)]
    n = matrix.rank_counts(rows)

    assert n["model_full_CE_rest"] == 0 and n["reverse"] == 1 and n["unresolved"] == 2


def test_gate_is_checked_against_A_not_against_transfer_batch():
    """Reject each inconsistent A gate and a step just outside the trust region."""
    a = checkpoint()
    m = a["models"]
    v = a["reads"][0]
    gate = dict(accepted=True, ratio=True, model=True, loss=True, rejected_by=None)

    matrix.verify_decision("full", m, v, gate)
    for field in ("ratio", "loss", "model", "accepted"):
        with pytest.raises(ValueError):
            matrix.verify_decision("full", m, v, dict(gate, **{field: False}))

    bad = deepcopy(m)
    bad["full"]["norm"] = 2 * m["base"]["norm"] + 1e-10
    with pytest.raises(ValueError):
        matrix.verify_decision("full", bad, v, gate)


def test_missing_or_unverified_cell_is_not_an_empty_sample(tmp_path):
    """Reject a cell whose verification receipt is missing or marked as failed."""
    with pytest.raises((ValueError, FileNotFoundError)):
        matrix.checked_cell(tmp_path, "resnet50-cub")

    folder = tmp_path / matrix.OBSERVATIONS
    folder.mkdir()
    (folder / "verified.json").write_text('{"qc":"FAIL"}')
    with pytest.raises(ValueError):
        matrix.checked_cell(tmp_path, "resnet50-cub")


def test_replication_needs_all_four_distinct_cells(tmp_path):
    """Require all four configuration cells before writing matrix output."""
    dst = tmp_path / "out"
    with pytest.raises((ValueError, FileNotFoundError)):
        matrix.write_matrix(tmp_path / "cells", dst)
    assert not dst.exists()


def test_early_rows_preserve_each_seed_not_checkpoint_frequency():
    """Keep one row per seed and attach the matching leave-one-out value."""
    values = list(range(len(SEEDS)))
    excluded = list(reversed(values))
    series = dict(values=values, leave_one_out=excluded)
    x = dict.fromkeys(("A_D", "B_D", "gap", "A_raw", "B_raw"), series)

    cell = {"name": "resnet50-cub", "analysis": {"early": x}}
    rows = matrix.run_rows(cell, "early")
    assert [row["seed"] for row in rows] == list(SEEDS)
    assert [row["A_D"] for row in rows] == values
    assert [row["B_D_without_seed"] for row in rows] == excluded

    assert all(r["profile"] == cell["name"] and r["period"] == "early" for r in rows)
