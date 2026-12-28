"""Average observations within each state before aggregating by independent seed."""

from collections import defaultdict
from statistics import mean, median

import pytest

from off_block_hessian.analysis.directions import analyse, preference, switches


def observations():
    """Generate scalar losses that distinguish means over steps, seeds and batches."""
    rows = []

    losses = dict(
        theta=3.0, base=2.0, rest=1.5, rest_F=0.8, base_scaled=1.7, full_B=1.8, off=2.1
    )
    gates = dict(accept_rest=0, accept_rest_F=0, accept_full_B=0)

    errors = dict(
        norm_control_relerr=0.0, norm_displacement_relerr=0.0, outside_U_relerr=0.0
    )
    fixed = dict(draw="P", qc="PASS", shorter="rest", **losses, **gates, **errors)
    batches = ("A", "B1", "B2", "B3", "B4")

    for seed, shift in enumerate((0.3, 1.4, 0.0, 0.5, 0.2), start=101):
        for step in (20, 60, 200):
            state = dict(fixed, seed=seed, step=step, accept_full=int(step != 60))
            ref = shift + (40 if step == 200 else 1 + step / 200)

            for i, batch in enumerate(batches):
                value = 1 if i == 0 else 2 + i / 10 + shift * i / 8
                rows.append(dict(state, batch=batch, full=value, ctrl_U=ref))

    return rows


def _state_contrasts(rows: list[dict]) -> dict[str, float]:
    """Weight transfer batches equally and apply the construction decision once."""
    (a,) = (r for r in rows if r["batch"] == "A")
    transfer = [r for r in rows if r["batch"] != "A"]
    on_a = a["full"] - a["ctrl_U"]
    on_b = mean(r["full"] - r["ctrl_U"] for r in transfer)

    change = mean(r["full"] - r["base"] for r in transfer)
    applied = change if a["accept_full"] else 0.0
    return dict(A_D=on_a, B_D=on_b, gap=on_b - on_a, B_applied_vs_base=applied)


def _check_run_summary(summary: dict, runs: list[float]) -> None:
    """Check leave-one-out means by omitting one entire run at a time."""
    total = sum(runs)
    omitted = [(total - value) / (len(runs) - 1) for value in runs]

    assert summary["values"] == pytest.approx(runs)
    assert summary["mean"] == pytest.approx(total / len(runs))
    assert summary["median"] == pytest.approx(median(runs))
    assert summary["leave_one_out"] == pytest.approx(omitted)


def test_contrasts_average_batches_then_checkpoints_within_each_run():
    """Check run estimates and their summaries against grouped synthetic losses."""
    rows = observations()
    stats = analyse(rows)

    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["seed"], row["step"]].append(row)
    reference = {key: _state_contrasts(batch) for key, batch in grouped.items()}

    assert sorted((r["seed"], r["step"]) for r in stats["states"]) == sorted(reference)
    for state in stats["states"]:
        expected = reference[state["seed"], state["step"]]
        for field, value in expected.items():
            assert state[field] == pytest.approx(value)

    seeds = sorted({row["seed"] for row in rows})
    for period, steps in (("early", (20, 60)), ("late", (200,))):
        for field in ("A_D", "B_D", "gap", "B_applied_vs_base"):
            runs = [mean(reference[s, t][field] for t in steps) for s in seeds]
            _check_run_summary(stats[period][field], runs)


def test_preference_switches_and_rejections_are_order_independent():
    """Count one decision per checkpoint, independent of input row order."""
    rows = observations()
    stats = analyse(rows)
    early_a = [r for r in rows if r["step"] < 200 and r["batch"] == "A"]

    changes = stats["switches"]["early"]
    assert changes["B_applied_r"]["both_rejected"] == len(early_a)
    assert changes["A_raw_r"]["full_to_rest"] == len(early_a)
    assert changes["A_raw_R"]["full_to_rest"] == len(early_a)
    assert analyse(rows[::-1]) == stats


def test_band_and_reverse_switch_are_not_fallbacks():
    """Keep ties and changes in preference distinct from rejecting both arms."""
    assert preference(-1e-4) == preference(1e-4) == 0

    s = switches(
        [(0.3, -0.4, False), (-0.4, 0.3, False), (0.2, 0.0, True), (0.3, 1e-6, False)]
    )
    assert s["rest_to_full"] == s["full_to_rest"] == s["both_rejected"] == 1
    assert s["unresolved"] == 2


_BAD_LABELS = ({"qc": "FAIL"}, {"accept_rest": 1}, {"shorter": "full"})
_BAD_NUMBERS = ({"ctrl_U": float("nan")}, {"norm_control_relerr": 1e-3})


def test_missing_observation_invalidates_the_grid():
    """A state must include every transfer batch."""
    with pytest.raises(ValueError):
        analyse(observations()[:-1])


def test_duplicate_observation_invalidates_the_grid():
    """Reject a grid containing a duplicate construction observation."""
    rows = observations()
    with pytest.raises(ValueError):
        analyse([*rows, rows[0].copy()])


@pytest.mark.parametrize("bad", _BAD_LABELS + _BAD_NUMBERS)
def test_invalid_transfer_observation_is_rejected(bad):
    """Reject invalid losses, failed checks and deviations from the frozen decision."""
    rows = observations()
    rows[1].update(bad)

    with pytest.raises(ValueError):
        analyse(rows)


def test_figure_points_and_incomplete_report(tmp_path):
    """Plot the scalar contrasts and keep local metadata out of diagnostics."""
    from off_block_hessian.experiments.direction.report import incomplete
    from off_block_hessian.reporting.figures.direction import figure_inputs

    rows = observations()
    seed, step = rows[0]["seed"], rows[0]["step"]
    series = [r for r in rows if (r["seed"], r["step"]) == (seed, step)]
    a, *b = series
    row = figure_inputs(analyse(rows)["states"])[step][0]

    assert row["B_full"] == pytest.approx(mean(r["full"] - r["base"] for r in b))
    assert row["B_control"] == pytest.approx(mean(r["ctrl_U"] - r["base"] for r in b))
    assert row["A_D"] == pytest.approx(a["full"] - a["ctrl_U"])

    secret = "private-dataset-location"
    (tmp_path / "local.json").write_text(secret)
    assert secret not in incomplete(tmp_path)


def test_summary_only_pilot_is_optional_in_historical_scalar_exports(tmp_path):
    """Skip unbundled pilot draws, but reject partial or changed draw receipts."""
    from off_block_hessian.experiments.direction import records, report

    inventory = tmp_path / "inventory.json"
    records.atomic_json(inventory, {})
    folder = tmp_path / "E2"
    first, second = folder / "first.json", folder / "second.json"

    records.atomic_json(first, {"D_A": -0.5})
    files = {path.name: records.sha(first) for path in (first, second)}
    records.atomic_json(folder / "summary.json", dict(status="PASS", files=files))
    first.unlink()
    assert report._historical(tmp_path)

    records.atomic_json(first, {"D_A": -0.5})
    with pytest.raises(FileNotFoundError):
        report._historical(tmp_path)

    records.atomic_json(second, {"D_A": 0.5})
    with pytest.raises(ValueError):
        report._historical(tmp_path)

    first.unlink()
    second.unlink()
    inventory.unlink()
    records.atomic_json(inventory, {"registration_schema": records.REGISTRATION_SCHEMA})

    with pytest.raises(FileNotFoundError):
        report._historical(tmp_path)


def test_unequal_lengths_change_which_ray_is_reused():
    """Compare the matching scaled rays when the full correction is shorter."""
    rows = observations()
    for r in rows:
        r["shorter"] = "full"

    state = analyse(rows)["states"][0]
    a = rows[0]
    assert state["A_raw_r"] == pytest.approx(a["full"] - a["rest_F"])
    assert state["A_raw_R"] == pytest.approx(a["full_B"] - a["rest"])
    assert state["A_applied_r"] == pytest.approx(a["full"] - a["base"])

    assert state["B_applied_R"] == pytest.approx(0.0)
