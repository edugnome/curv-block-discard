"""Check within-seed reductions and model contrasts on synthetic measurements."""

import math
from statistics import mean

import pytest

from off_block_hessian.analysis.profiles import head_contribution, measured_profile
from off_block_hessian.records.article import Record
from off_block_hessian.reporting import numbers


def _cell(values, sizes=(4, 1)) -> Record:
    """Use unit diagonal norms for both blocks in each seed’s default profile."""
    seeds = {
        f"seed_{i}": dict(phi=v, group_sizes=list(sizes), diag_frob={"a": 1.0, "b": 1.0})
        for i, v in enumerate(values)
    }

    return dict(phi_mean=mean(values), seeds=seeds)


def test_cnn_cell_uses_seed_means_not_seed_majority_or_norm_mean():
    """Average the profile references computed separately from each seed’s diagonal norms."""
    cell = _cell([0.25, 0.25, 0.25], sizes=(100, 1))
    cell["seeds"]["seed_1"]["diag_frob"]["a"] = 100.0
    comparison = numbers.reference_comparison(cell)

    expected = mean(2 * a / (1 + a) ** 2 for a in (1, 100, 1))
    assert comparison["profile_reference"] == pytest.approx(expected)
    assert comparison["between"]

    mixed = _cell([0.3, 0.3, 0.45])
    comparison = numbers.reference_comparison(mixed)
    assert comparison["between"] and comparison["seeds_below_size"] == 2


@pytest.mark.parametrize("value", [1 - (4**2 + 1) / 5**2, 0.5])
def test_cnn_equality_is_not_strictly_between(value):
    """Ties at either reference are outside the strict interval."""
    cell = _cell([value] * 3)
    assert not numbers.reference_comparison(cell)["between"]


def test_cnn_unequal_seed_equality_uses_published_mean():
    """Use the published mean to preserve a tie despite a rounding difference of one ulp."""
    lower = 1 - (4**2 + 1) / 5**2
    cell = _cell([lower - 0.01, lower + 0.01, math.nextafter(lower, 1.0)])
    cell["phi_mean"] = lower
    assert not numbers.reference_comparison(cell)["between"]


@pytest.mark.parametrize("fault", ["seeds", "phi", "mean", "norm", "sizes"])
def test_cnn_cohort_rejects_incomplete_or_nonfinite_cells(fault):
    """Reject missing or invalid observations to preserve the full seed cohort."""
    cell = _cell([0.4] * 3)
    sample = cell["seeds"]["seed_1"]

    if fault == "seeds":
        del cell["seeds"]["seed_1"]
    elif fault == "phi":
        sample["phi"] = math.nan

    elif fault == "mean":
        cell["phi_mean"] *= 2
    elif fault == "norm":
        sample["diag_frob"]["a"] = math.inf

    else:
        del sample["group_sizes"]
    with pytest.raises(ValueError):
        numbers.reference_comparison(cell)


def test_resnet_final_ranges_separate_cell_means_from_size_references() -> None:
    """Find separate extrema for measured and size references at final residual checkpoints."""
    low = _cell([0.1, 0.2, 0.3], sizes=(1, 3))
    high = _cell([0.5, 0.6, 0.7], sizes=(1, 4))
    other = _cell([0.4] * 3, sizes=(1, 1))
    plain = _cell([0.05] * 3, sizes=(1, 10))

    residual = dict(mid=_cell([0.9] * 3, sizes=(1, 3)), final=low)
    first = dict(resnet18=residual, plain_resnet18=dict(mid=plain, final=plain))
    sweep = dict(resnet34=dict(mid=other, final=other))
    anchor = dict(resnet18=dict(mid=high, final=high))

    studies: dict[str, Record] = dict(exp8=first, exp8_a1_width=sweep, exp8_a1_imagenet32=anchor)
    studies.update(exp9={}, exp9_a3_llm={}, exp8_a2={})
    ranges = numbers._phi_cells_by_weight_state(studies)["resnet_final_ranges"]
    assert ranges["phi"] == pytest.approx([0.2, 0.6])
    assert ranges["size_reference"] == pytest.approx([2 * 4 / 5**2, 2 / 2**2])


def test_schedule_range_uses_individual_short_finals_across_executions() -> None:
    """One execution supplies the minimum and the other the maximum, before pairing."""
    first = dict(resnet18=dict(final=_cell([0.3, 0.6, 0.4])))
    repeat = dict(resnet18=dict(final=_cell([0.4, 0.1, 0.5])))
    long = _cell([0.9, 0.8, 0.9])

    for run in long["seeds"].values():
        run["phi_by_probes"] = {"300": 0.55}
    studies = dict(exp8=first, exp8_a1_v2=repeat, exp8_a1_long=dict(resnet18=dict(final=long)))
    result = numbers._schedule_contrast(studies)

    assert (result["short_min"], result["short_max"]) == pytest.approx((0.1, 0.6))
    assert result["long_mean"] == pytest.approx(0.55)
    assert not result["above_all"]


def test_profile_decomposition():
    """Off-block excess is the sum of profile shift and excess over the profile."""
    cell = _cell([0.7, 0.6, 0.3])
    comparison = numbers.reference_comparison(cell)
    observed = comparison["excess_over_size"]

    terms = [measured_profile(row) for row in cell["seeds"].values()]
    shift = comparison["profile_minus_size"]
    assert observed == pytest.approx(shift + mean((1 - p.sep) * (1 - p.scale) for p in terms))
    assert observed == pytest.approx(shift + comparison["excess_over_profile"])


def test_head_share_and_body_scale_reconstruct_squared_mass():
    """Off-diagonal pairs occur twice in the full squared norm."""
    norms = {"a": 2.0, "b": 3.0, "head": 5.0}
    pairs = {"a->b": 2.0, "a->head": 1.0, "head->b": 0.0}
    data = dict(diag_frob=norms, coupling=pairs)
    result = head_contribution(data)

    body_pair = 2**2 * norms["a"] * norms["b"]
    head_pair = norms["a"] * norms["head"]
    assert result["head_share"] == pytest.approx(head_pair / (body_pair + head_pair))
    assert result["body_scale"] == pytest.approx((2 + 3) ** 2 / (2**2 + 3**2 + 2 * body_pair))

    del pairs["head->b"]
    with pytest.raises(ValueError):
        head_contribution(data)


def test_remainder_fraction_uses_the_same_partition_for_both_masses():
    """Derive the remainder mass and the full Hessian mass from the layer partition alone."""
    norms = {"rest": 3.0, "module": 4.0}
    sample = dict(diag_frob_by_granularity={"layer": norms}, phi_by_granularity={"layer": 0.5})
    assert numbers.remainder_fraction(sample) == pytest.approx(3**2 / (2 * (3**2 + 4**2)))


def test_acceptance_shares_keep_refreshes_disjoint():
    """The two observed rates recover total acceptance after weighting by counts."""
    decisions = dict(proposed=12, refreshes=4, at_refresh=1, between=5)
    refresh, between = numbers.acceptance_shares(decisions)
    assert refresh == pytest.approx(1 / 4)
    assert between == pytest.approx(5 / 8)

    decisions.update(proposed=4, between=0)
    assert numbers.acceptance_shares(decisions)[1] is None


def test_extreme_blocks_keep_infinite_condition_and_first_ties():
    """Indefinite blocks rank above finite ratios; ties keep their original order."""
    ratios = dict(left=math.inf, right=math.inf, low=1.0, other=1.0)
    blocks = {k: {"kappa": {"0.01": {"mean": v}}} for k, v in ratios.items()}
    assert numbers.extreme_blocks(blocks) == ("left", "low")


def test_constant_couplings_cannot_pass_the_correlation_criterion():
    """Keep the rank correlation undefined and fail the joint criterion."""
    run = dict(final_acc=0.6, epochs_to_target=2)
    method = dict(seeds={"seed_1": run})
    study = {"kfac": method, "kfac+overlay": method}

    arm = dict(gap=dict(median=0.5, interval=[0.1, 0.9]), pooled=dict(rho=None, nominal_p=None))
    result = numbers._payoff(study, {"kfac+overlay": arm})
    assert result["spearman"]["rho"] is None
    assert not result["checks"]["spearman"] and not result["pass"]


def test_failed_first_fraction_is_not_a_zero_step():
    """Keep the agreement prefix empty if the first fraction fails and a later one passes."""
    first = dict(t=0.01, dL=0.0, m=1.0, rel_err=math.inf)
    second = dict(t=0.1, dL=1.0, m=1.0, rel_err=0.0)
    probe = dict(step=600, curve_d0=[first, second], t_star=math.nan)
    arm = dict(meta=dict(tolerance=0.1), seeds={"seed_1": dict(probes=[probe])})

    result = numbers._extent_summary(arm)
    assert result["late"] is None
    assert result["first_failures"] and all(f["second_passes"] for f in result["first_failures"])

    probe["t_star"] = second["t"]
    with pytest.raises(ValueError):
        numbers._extent_summary(arm)


def test_damping_screen_handles_unrecorded_ratios():
    """A failed sign check settles the decision; a pass requires finite reduction ratios."""
    from off_block_hessian.analysis.training_statistics import damping_screen

    assert damping_screen(0.20, [0.25, 4.0])
    assert not damping_screen(0.21, [])
    assert not damping_screen(0.1, [1.0, 4.1])

    with pytest.raises(ValueError):
        damping_screen(0.1, [])
    with pytest.raises(ValueError):
        damping_screen(0.1, [math.nan])
