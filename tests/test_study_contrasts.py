"""Check paired architecture contrasts, training criteria and directed block actions."""

import math
from copy import deepcopy
from statistics import mean, median

import numpy as np
import pytest
from scipy import stats

from off_block_hessian.analysis import architecture_statistics as architecture
from off_block_hessian.analysis import correlation as corr
from off_block_hessian.analysis import decoder_statistics as decoder
from off_block_hessian.analysis import training_statistics as training

# isort: split

from off_block_hessian.records.article import Record
from off_block_hessian.reporting.numbers import _schedule_contrast

_BOOT = 400
_COUPLINGS = [i / 10 for i in range(1, 11)]
_STEPS = (0, 5, 10)


def _record(base: float, applied: float, reference: float, step: int = 0) -> Record:
    """Record the three model values entering the Newton-gap fraction."""
    return dict(step=step, m_kfac=base, m_overlay=applied, m_newton=reference)


def _cross(step, couplings, actions):
    """Attach directed block names to coupling and action measurements."""
    pairs = {}
    for i, (c, e) in enumerate(zip(couplings, actions, strict=True)):
        pairs[f"b{i}->b{i + 1}"] = dict(coupling=c, eps=e)
    return dict(step=step, pairs=pairs)


def _method(*runs: Record) -> Record:
    """Assign a distinct seed to each supplied trajectory."""
    return {"seeds": {f"seed_{i}": run for i, run in enumerate(runs, 1)}}


def _sensitivity_method() -> Record:
    """Generate symmetric couplings with refresh-specific receiver and source effects."""
    rng = np.random.default_rng(8102)
    records: list[Record] = []

    for refresh in range(3):
        field = rng.normal(size=(4, 4))
        field = (field + field.T) / 2

        row, col = rng.normal(size=(2, 4)) * (refresh + 2)
        scale = rng.normal(size=4) * 3
        pairs = {}

        for i, v in enumerate("abcd"):
            for j, w in enumerate("abcd"):
                if i == j:
                    continue

                c = math.exp(field[i, j] + scale[i] + scale[j])
                e = math.exp(0.6 * field[i, j] + row[i] + col[j] + rng.normal())
                pairs[f"{v}->{w}"] = dict(coupling=c, eps=e)
        records.append(dict(step=refresh, pairs=pairs))

    models = [_record(1.0, 1.0, 2.0, row["step"]) for row in records]
    return _method(dict(cross_term=records, model_decrease=models))


def _residuals(records):
    """Fit each logged variable by least squares with one level as reference."""
    rows = [(k.split("->"), v) for r in records for k, v in r["pairs"].items()]
    levels = sorted({block for pair, _ in rows for block in pair})[1:]
    design = []

    for pair, _ in rows:
        design.append([1] + [int(block == g) for block in pair for g in levels])
    x = np.asarray(design, dtype=float)
    residuals = []

    for field in ("coupling", "eps"):
        y = np.array([math.log(v[field]) for _, v in rows])
        residuals.append(y - x @ np.linalg.lstsq(x, y, rcond=None)[0])
    return residuals


def test_retrospective_adjusts_both_logs_per_refresh_and_pools_within_seed():
    """Fit both log adjustments per refresh, then rank the pooled residuals within each seed."""
    method = _sensitivity_method()
    run = method["seeds"]["seed_1"]
    records = run["cross_term"]
    separate = [_residuals([record]) for record in records]

    expected = stats.spearmanr(*np.hstack(separate)).statistic
    average = mean(stats.spearmanr(*pair).statistic for pair in separate)
    pooled_c, pooled_e = _residuals(records)
    assert expected != pytest.approx(average)
    assert expected != pytest.approx(stats.spearmanr(pooled_c, pooled_e).statistic)

    rows = [x for record in records for x in record["pairs"].values()]
    c, e = [x["coupling"] for x in rows], [x["eps"] for x in rows]
    assert expected != pytest.approx(stats.spearmanr(c, pooled_e).statistic)
    result = corr.coupling_sensitivity(method)["seed_1"]
    assert training.gamma_records(run)[1] == len(records)

    raw, adjusted = result["raw"], result["adjusted"]
    assert raw["rho"] == pytest.approx(stats.spearmanr(c, e).statistic)
    assert adjusted["rho"] == pytest.approx(expected, abs=1e-12)
    assert raw["n_pairs"] == adjusted["n_pairs"] == len(rows)
    assert raw["n_records"] == adjusted["n_records"] == len(records)

    assert result["symmetric"]["n_pairs"] * 2 == len(rows)
    assert adjusted["n_skipped"] == 0

    second = deepcopy(run)
    for record in second["cross_term"]:
        for values in record["pairs"].values():
            values["eps"] = 1 / values["eps"]

    both = corr.coupling_sensitivity(_method(run, second))
    assert both["seed_1"] == result
    assert both["seed_2"]["adjusted"]["rho"] == pytest.approx(-expected, abs=1e-12)


def _sensitivity(pairs):
    """Compute all three associations for a single synthetic refresh."""
    method = _method(dict(cross_term=[dict(pairs=pairs)]))
    return corr.coupling_sensitivity(method)["seed_1"]


def test_retrospective_domains_missing_reverse_zero_negative_and_nonfinite():
    """Filter directed observations, complete pairs and positive logs separately."""

    observations = [
        ("a->b", 2, 0), ("b->a", 2, 4), ("a->c", 3, 9), ("c->a", 3, 16),
        ("b->c", 4, -1), ("c->b", 4, 25), ("a->d", 5, 2),
        ("b->d", 6, math.nan), ("d->b", 6, 36), ("c->d", math.nan, 49), ("d->c", 7, 64),
    ]

    pairs = {key: dict(coupling=c, eps=e) for key, c, e in observations}
    result = _sensitivity(pairs)
    finite = [(c, e) for _, c, e in observations if math.isfinite(c) and math.isfinite(e)]
    assert result["raw"]["n_pairs"] == len(finite)
    assert result["adjusted"]["n_pairs"] == sum(c > 0 and e > 0 for c, e in finite)

    symmetric = result["symmetric"]
    assert symmetric["n_candidates"] == len({frozenset(k.split("->")) for k in pairs})
    assert symmetric["n_pairs"] == 2  # The zero action still has a geometric mean.
    assert symmetric["n_missing_reverse"] == 1
    assert math.isnan(symmetric["rho"])

    other = _sensitivity(dict(reversed(list(pairs.items()))))
    for key, row in result.items():
        assert row["n_pairs"] == other[key]["n_pairs"]
        assert row["n_pairs"] + row["n_skipped"] == row["n_candidates"]
    assert other["raw"]["rho"] == result["raw"]["rho"]


def test_retrospective_symmetric_target_and_reverse_consistency():
    """Pair opposite actions by geometric mean and require the same coupling."""
    pairs = {}
    data = [("a", "b", 1, 1, 4), ("a", "c", 2, 9, 1), ("b", "c", 3, 1, 1)]

    for a, b, c, forward, reverse in data:
        pairs[f"{a}->{b}"] = dict(coupling=c, eps=forward)
        pairs[f"{b}->{a}"] = dict(coupling=c, eps=reverse)

    expected = stats.spearmanr([x[2] for x in data], [math.sqrt(x[3] * x[4]) for x in data])
    assert _sensitivity(pairs)["symmetric"]["rho"] == pytest.approx(expected.statistic)
    pairs["b->a"]["coupling"] *= 2
    with pytest.raises(ValueError):
        _sensitivity(pairs)


def _constant_pairs():
    """Give each directed off-diagonal pair the same coupling and action."""
    return {f"{v}->{w}": dict(coupling=1.0, eps=2.0) for v in "abc" for w in "abc" if v != w}


def test_retrospective_constant_and_empty_domains_are_undefined_without_warnings():
    """Constant fields and absent records have undefined associations."""
    pairs = _constant_pairs()
    method = _method(dict(cross_term=[dict(pairs=pairs)]), dict(cross_term=[]))
    rows = corr.coupling_sensitivity(method)

    for row in rows.values():
        assert all(math.isnan(domain["rho"]) for domain in row.values())
    assert rows["seed_1"]["adjusted"]["n_pairs"] == len(pairs)
    assert rows["seed_1"]["adjusted"]["n_skipped"] == 0


@pytest.mark.parametrize("field", ["coupling", "eps"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_retrospective_nonpositive_domains_apply_to_both_variables(field, value):
    """Allow zeros in the symmetric statistic and require positive inputs for both log fits."""
    pairs = _constant_pairs()

    for key in ("a->b", "b->a"):
        pairs[key][field] = value

    row = _sensitivity(pairs)
    assert row["raw"]["n_pairs"] == len(pairs) - (0 if math.isfinite(value) else 2)
    assert row["symmetric"]["n_pairs"] == len(pairs) // 2 - (value != 0)
    assert row["adjusted"]["n_pairs"] == len(pairs) - 2
    assert row["adjusted"]["n_skipped"] == 2


def test_gamma_records_rule() -> None:
    """Skip unresolved Newton gaps on both scales but retain overshoots."""
    records = [_record(-1, -1.5, -2), _record(-1, -1.25, -2), _record(-1, -1, -1)]
    records += [_record(-1, -2.2, -2), _record(-1, -1, -1 - 1e-9)]
    records.append(_record(-100, -100.5, -100 - 5e-7))

    values, skipped = training.gamma_records(dict(model_decrease=records))
    assert skipped == 3
    assert values == pytest.approx([0.5, 0.25, 1.2])


def test_gap_closed_known_values() -> None:
    """Take the median over the combined eligible refreshes from all seeds."""
    first, second = [0.5, 0.25, 1.2], [0.8]
    records = [_record(-1, -1 - x, -2) for x in first]
    records.append(_record(-1, -1, -1))
    other = [_record(-1, -1 - x, -2) for x in second]

    method = _method(dict(model_decrease=records), dict(model_decrease=other))
    result = training.gap_closed(method, n_boot=_BOOT)
    values = first + second
    assert result["n_records"] == len(values) and result["n_skipped"] == 1
    assert result["median"] == pytest.approx(median(values))

    assert result["frac_above_one"] == pytest.approx(mean(v > 1 for v in values))
    medians = [median(first), median(second)]
    assert list(result["per_seed_median"].values()) == pytest.approx(medians)
    assert min(values) <= result["ci_low"] <= result["median"]
    assert result["median"] <= result["ci_high"] <= max(values) + 1e-12

    method["seeds"] = dict(reversed(list(method["seeds"].items())))
    assert training.gap_closed(method, n_boot=_BOOT) == result
    empty = training.gap_closed(_method(dict(model_decrease=[])), n_boot=_BOOT)
    assert math.isnan(empty["median"]) and empty["n_records"] == 0


def test_validity_share() -> None:
    """Count positive base scores among finite base observations only."""
    first = [dict(m_kfac=x) for x in (-1, 0.5, 2.0, math.nan)]
    second = [dict(m_kfac=x) for x in (-1, -3)]
    bare = dict(m_newton=-1)

    method = _method(dict(model_decrease=[*first, bare]), dict(model_decrease=second))
    result = training.validity_share(method)
    assert result["per_seed"] == pytest.approx({"seed_1": 2 / 3, "seed_2": 0.0})
    assert result["pooled"] == pytest.approx(2 / 5) and result["n_records"] == 5

    empty = training.validity_share(_method(dict(model_decrease=[bare])))
    assert empty["n_records"] == 0 and math.isnan(empty["pooled"])
    assert math.isnan(empty["per_seed"]["seed_1"])


def test_validity_share_reports_counted_records_whose_loss_does_not_fall() -> None:
    """List a rising, unchanged, missing or non-finite loss only for positive scores."""
    losses = [4, 5.5, 6, 5, math.nan]
    records = [dict(step=i, m_kfac=1, loss_theta=5, loss_d0=x) for i, x in enumerate(losses)]
    records[2]["m_kfac"] = -1
    records.append(dict(step=5, m_kfac=1))

    result = training.validity_share(_method(dict(model_decrease=records)))
    assert result["loss_not_falling"] == [("seed_1", i) for i in (1, 3, 4, 5)]
    falls = training.validity_share(_method(dict(model_decrease=records[:1])))
    assert not falls["loss_not_falling"]


def test_nonfinite_record_steps_lists_the_seeds_that_went_non_finite() -> None:
    """Treat an absent baseline loss differently from a recorded infinite loss."""
    records = [dict(step=i, loss_theta=x) for i, x in enumerate([5, 6, math.nan, math.inf])]
    method = _method(dict(model_decrease=records[:2]), dict(model_decrease=records))
    method["seeds"]["seed_3"] = dict(model_decrease=[dict(step=1)])

    assert training.nonfinite_record_steps(method) == {"seed_2": [2, 3]}
    assert not training.nonfinite_record_steps(_method(dict(model_decrease=[])))


def _decisions(total, ratio, model, loss):
    """Store first-failure counts and their sum for one training run."""
    reasons = dict(ratio=ratio, model=model, loss=loss)
    counts = dict(n_proposed=total, n_reject=sum(reasons.values()), n_reject_by=reasons)
    return dict(safeguard=counts)


def test_reject_breakdown() -> None:
    """Use all proposals, including those accepted, as the denominator."""
    mixed = _method(_decisions(10, 2, 3, 4), _decisions(5, 0, 0, 1))
    result = training.reject_breakdown(mixed)
    assert result["n_proposed"] == 15 and result["n_accepted"] == 5
    assert result["n_reject_by"] == {"ratio": 2, "model": 3, "loss": 5}

    assert result["accept_share"] == pytest.approx(5 / 15)
    assert result["reject_share_by"]["loss"] == pytest.approx(5 / 15)
    none = training.reject_breakdown(_method(_decisions(0, 0, 0, 0)))
    assert none["n_proposed"] == 0 and math.isnan(none["accept_share"])
    assert all(math.isnan(v) for v in none["reject_share_by"].values())

    unknown = _decisions(4, 0, 1, 0)
    del unknown["safeguard"]["n_reject_by"]
    result = training.reject_breakdown(_method(unknown))
    assert result["n_reject"] == 1 and result["n_accepted"] == 3
    assert not any(result["n_reject_by"].values())


def test_negative_curvature_share() -> None:
    """Divide the total negative curvature count by the total solve count across seeds."""
    a = dict(newton_cg=dict(n_solves=10, n_negative_curvature=4))
    b = dict(newton_cg=dict(n_solves=5, n_negative_curvature=5))
    result = training.negative_curvature_share(_method(a, b))

    assert result["n_solves"] == 15 and result["n_negative_curvature"] == 9
    assert result["share"] == pytest.approx(9 / 15)
    zero = dict(newton_cg=dict(n_solves=0, n_negative_curvature=0))
    none = training.negative_curvature_share(_method(zero, {}))
    assert none["n_solves"] == 0 and math.isnan(none["share"])


def test_spearman_rows_matches_scipy_with_ties() -> None:
    """Use average ranks for ties and return NaN for a constant row."""
    rng = np.random.default_rng(1)
    c = rng.integers(0, 5, size=40).astype(float)
    e = np.round(c + rng.normal(size=40))

    expected = stats.spearmanr(c, e).statistic
    assert corr._spearman_rows(c[None], e[None])[0] == pytest.approx(expected, abs=1e-12)
    constant = corr._spearman_rows(np.ones((1, 5)), c[None, :5])
    assert math.isnan(constant[0])


def _monotone(positive=True) -> list[Record]:
    """Give every refresh the same strictly ordered action field."""
    eps = [c * c if positive else 1.0 / c for c in _COUPLINGS]
    return [_cross(step, _COUPLINGS, eps) for step in _STEPS]


def test_spearman_monotone_relation() -> None:
    """Identical monotone refreshes have a point bootstrap interval."""
    records = _monotone()
    result = corr.spearman_coupling_eps(_method(dict(cross_term=records)), n_boot=_BOOT)
    assert result["rho"] == pytest.approx(1) and result["p"] < 0.01
    assert result["n_pairs"] == len(records) * len(_COUPLINGS)

    assert result["ci_low"] == result["ci_high"] == 1.0
    anti = _method(dict(cross_term=_monotone(False)))
    assert corr.spearman_coupling_eps(anti, n_boot=_BOOT)["rho"] == pytest.approx(-1)
    records[0]["pairs"]["b0->b1"]["coupling"] = math.nan

    filtered = corr.spearman_coupling_eps(_method(dict(cross_term=records)), n_boot=_BOOT)
    assert filtered["n_pairs"] == result["n_pairs"] - 1
    assert filtered["rho"] == pytest.approx(1)
    empty = corr.spearman_coupling_eps(_method(dict(cross_term=[])), n_boot=_BOOT)
    assert math.isnan(empty["rho"]) and empty["n_pairs"] == 0


def _eps_fit(values):
    """Encode a log-action field as directed measurements, then fit additive effects."""
    pairs = {f"{v}->{w}": dict(eps=math.exp(x)) for (v, w), x in values.items()}
    return corr.eps_variance_decomposition([dict(pairs=pairs)])


def _additive():
    """Make an exact sum of row and column effects off the diagonal."""
    a, b = [2.0, -1.0, 0.5], [0.3, -0.7, 1.1]
    return {(v, w): x + y for v, x in enumerate(a) for w, y in enumerate(b) if v != w}


def test_eps_variance_decomposition_is_order_invariant() -> None:
    """Reordering or transposing pairs preserves the residual sum of squares."""
    values = _additive()
    values[0, 1] += 5
    original = _eps_fit(values)

    shuffled = _eps_fit(dict(reversed(list(values.items()))))
    transposed = _eps_fit({(w, v): value for (v, w), value in values.items()})
    for fit in (shuffled, transposed):
        assert fit["residual_share"] == pytest.approx(original["residual_share"], abs=1e-9)


def test_eps_variance_decomposition_additive_data_has_zero_residual() -> None:
    """Separate row and column effects explain all variation of additive data."""
    values = _additive()
    fit = _eps_fit(values)
    assert fit["n_used"] == len(values) and fit["n_skipped"] == 0

    assert fit["residual_share"] == pytest.approx(0, abs=1e-9)
    assert fit["additive_share"] == pytest.approx(1, abs=1e-9)


def test_eps_variance_decomposition_pair_specific_term_raises_residual() -> None:
    """A perturbation confined to one pair increases the residual share of the additive fit."""
    values = _additive()
    plain = _eps_fit(values)
    values[0, 1] += 5
    assert _eps_fit(values)["residual_share"] > plain["residual_share"] + 1e-6


def test_eps_variance_decomposition_skips_nan_and_nonpositive_eps() -> None:
    """Exclude undefined logarithms from both the fit and the total variation."""
    pairs = {f"{v}->{w}": dict(eps=math.exp(x)) for (v, w), x in _additive().items()}
    for key, bad in zip(("0->1", "1->2", "2->0"), (math.nan, 0.0, -2.0), strict=True):
        pairs[key]["eps"] = bad

    fit = corr.eps_variance_decomposition([dict(pairs=pairs)])
    assert fit["n_used"] == fit["n_skipped"] == 3
    assert fit["additive_share"] + fit["residual_share"] == pytest.approx(1.0, abs=1e-9)


def test_eps_variance_decomposition_empty_is_nan() -> None:
    """An empty pair set yields NaN for both variance shares and both effect spreads."""
    fit = _eps_fit({})
    assert fit["n_used"] == fit["n_skipped"] == 0
    for key in ("residual_share", "additive_share", "row_effect_sd", "col_effect_sd"):
        assert math.isnan(fit[key])


def test_coupling_eps_by_pair() -> None:
    """Keep the coupling and action from the same observation after filtering."""
    first = _cross(0, [0.5, math.nan], [2.0, 1.0])
    second = _cross(5, [0.7, 0.4], [math.nan, 3.0])
    by_pair = corr.coupling_eps_by_pair(_method(dict(cross_term=[first, second])))

    assert list(by_pair) == list(first["pairs"])
    assert {k: (list(c), list(e)) for k, (c, e) in by_pair.items()} == {
        "b0->b1": ([0.5], [2.0]), "b1->b2": ([0.4], [3.0]),
    }


def test_coupling_field_values() -> None:
    """Each ordered pair contributes once per seed and refresh."""
    runs = [dict(cross_term=_monotone()) for _ in range(2)]
    method = _method(*runs)
    values = corr.coupling_field_values(method)
    repeats = len(runs) * len(_STEPS)

    assert sorted(values) == sorted(_COUPLINGS * repeats)
    by_pair = corr.coupling_eps_by_pair(method)
    for i, (c, e) in enumerate(by_pair.values()):
        assert len(c) == len(e) == repeats
        assert np.allclose(c, _COUPLINGS[i]) and np.allclose(e, c**2)


def test_coupling_field_values_does_not_consult_eps() -> None:
    """Keep a valid coupling in the marginal field and omit it from the joint sample."""
    record = _cross(0, [0.5, 0.9], [2.0, math.nan])
    method = _method(dict(cross_term=[record]))
    assert corr.coupling_field_values(method) == [0.5, 0.9]

    ((c, e),) = corr.coupling_eps_records(method)
    assert list(c) == [0.5] and list(e) == [2.0]
    assert list(corr.coupling_eps_by_pair(method)) == ["b0->b1"]


def _study(residual, plain):
    """Form final off-block measurements paired by training seed."""
    a = _method(*(dict(phi=v) for v in residual))
    b = _method(*(dict(phi=v) for v in plain))
    return {"resnet18": {"final": a}, "plain_resnet18": {"final": b}}


def test_architecture_inversion() -> None:
    """Require both a sufficient mean difference and a positive sign in every seed."""
    plain = (0.30, 0.31, 0.29)
    passing = architecture.architecture_inversion(_study((0.50, 0.52, 0.48), plain))
    assert passing["pass"] and not passing["missing"]
    assert passing["mean_delta"] == pytest.approx(0.2)

    assert math.isnan(passing["ci_low"])
    for residual in ((0.50, 0.52, 0.28), (0.32, 0.33, 0.34)):
        failed = architecture.architecture_inversion(_study(residual, plain))
        assert not failed["pass"]

    large = _study((0.5, 0.52, 0.48, 0.51, 0.49), (*plain, 0.3, 0.3))
    result = architecture.architecture_inversion(large, architecture.Inversion(n_boot=_BOOT))
    assert result["pass"] and result["ci_low"] <= result["mean_delta"] <= result["ci_high"]
    missing = architecture.architecture_inversion({"resnet18": large["resnet18"]})
    assert not missing["pass"] and missing["missing"]


def test_replicated_inversion_pools_two_runs() -> None:
    """Estimate execution and seed spreads separately, including incomplete studies."""
    first = _study((0.50, 0.52, 0.48), (0.30, 0.31, 0.29))
    second = _study((0.40, 0.42, 0.38), (0.30, 0.31, 0.29))
    result = architecture.replicated_inversion([first, second])

    estimates = [r["mean_delta"] for r in result["per_bundle"]]
    assert estimates == pytest.approx([0.2, 0.1]) and result["n"] == 6
    assert result["mean"] == pytest.approx(mean(estimates))
    assert result["ci_low"] < result["mean"] < result["ci_high"]
    assert all(r["pass"] for r in result["per_bundle"])

    del second["plain_resnet18"]
    missing = architecture.replicated_inversion([first, second])
    assert missing["missing"] and not missing["n"] and math.isnan(missing["mean"])
    single = architecture.replicated_inversion([_study([0.5], [0.3])])

    assert single["n"] == single["n_seeds"] == 1
    assert math.isnan(single["ci_low"]) and math.isnan(single["ci_low_seeds"])
    assert single["mean"] == pytest.approx(0.5 - 0.3)


def _interval(values):
    """Compute an independent Student interval over the given seed means."""
    uncertainty = stats.sem(values)
    return stats.t.interval(0.95, len(values) - 1, loc=mean(values), scale=uncertainty)


def test_replicated_inversion_interval_over_seeds() -> None:
    """Average repeated executions within seed before estimating the interval."""
    runs = np.array([[0.40, 0.60, 0.80], [0.42, 0.62, 0.82]])
    plain = np.array([0.30, 0.30, 0.30])
    result = architecture.replicated_inversion([_study(row, plain) for row in runs])

    values = np.mean(runs - plain, axis=0)
    assert result["n_seeds"] == len(values)
    assert list(result["per_seed_mean"].values()) == pytest.approx(values)
    assert (result["ci_low_seeds"], result["ci_high_seeds"]) == pytest.approx(_interval(values))


def test_replicated_inversion_zero_seed_spread() -> None:
    """Opposite run perturbations cancel, leaving a point interval across seeds."""
    plain = [0.3] * 3
    first = _study((0.40, 0.35, 0.30), plain)
    second = _study((0.50, 0.55, 0.60), plain)
    result = architecture.replicated_inversion([first, second])

    assert list(result["per_seed_mean"].values()) == pytest.approx([0.15] * len(plain))
    assert result["ci_low_seeds"] == pytest.approx(0.15)
    assert result["ci_high_seeds"] == pytest.approx(0.15)


def _trajectory(accuracy, first, second):
    """Set different primary and high-budget estimates at each checkpoint."""
    series = {}
    for i, label in enumerate(("init", "50", "100", "final")):

        seeds = [
            dict(test_acc=accuracy[i], phi=0.1, phi_by_probes={"300": x[i]})
            for x in (first, second)
        ]
        series[label] = _method(*seeds)

    return series


def _long_run() -> Record:
    """Construct two matches per seed, each between different epochs."""
    residual = _trajectory(
        [0.05, 0.50, 0.70, 0.86], [0.90, 0.60, 0.66, 0.68], [0.91, 0.62, 0.70, 0.71]
    )

    plain = _trajectory(
        [0.05, 0.30, 0.505, 0.70], [0.10, 0.40, 0.50, 0.55], [0.11, 0.42, 0.50, 0.53]
    )
    return dict(resnet18=residual, plain_resnet18=plain)


def test_accuracy_matched_delta_phi_pairing_and_ci() -> None:
    """Exclude initial plain checkpoints and reject a nearest but distant match."""
    study = _long_run()
    result = architecture.accuracy_matched_delta_phi(study, tol=0.02, probes="300")
    deltas = [[0.60 - 0.50, 0.66 - 0.55], [0.62 - 0.50, 0.70 - 0.53]]

    for pairs, expected in zip(result["pairs"].values(), deltas, strict=True):
        assert [p[:4] for p in pairs] == [("100", "50", 0.505, 0.50), ("final", "100", 0.70, 0.70)]
        assert [p[4] for p in pairs] == pytest.approx(expected)

    means = [mean(values) for values in deltas]
    assert result["n_pairs"] == sum(map(len, deltas)) and result["n_seeds"] == len(means)
    assert list(result["per_seed_mean"].values()) == pytest.approx(means)
    assert result["mean"] == pytest.approx(mean(means))
    assert result["sd"] == pytest.approx(np.std(means, ddof=1))

    assert (result["ci_low"], result["ci_high"]) == pytest.approx(_interval(means))
    empty = architecture.accuracy_matched_delta_phi(study, tol=-1.0)
    assert empty["n_pairs"] == empty["n_seeds"] == 0
    assert math.isnan(empty["mean"]) and not empty["per_seed_mean"]
    assert not any(empty["pairs"].values())


def test_accuracy_matched_delta_phi_skips_a_seed_one_arch_never_measured() -> None:
    """Skip a seed when every residual-network checkpoint for that seed is missing."""
    study = _long_run()
    for cell in study["resnet18"].values():
        del cell["seeds"]["seed_2"]

    result = architecture.accuracy_matched_delta_phi(study)
    assert not result["pairs"]["seed_2"] and "seed_2" not in result["per_seed_mean"]
    assert result["n_seeds"] == 1 and result["n_pairs"] == 2
    assert result["mean"] == pytest.approx(mean([0.60 - 0.50, 0.66 - 0.55]))


def test_same_label_delta_phi_on_synthetic_bundle() -> None:
    """At a common epoch, use sample spread across paired seed differences."""
    study = _long_run()
    result = architecture.same_label_delta_phi(study)
    assert result.keys() == study["resnet18"].keys()
    expected = [0.66 - 0.50, 0.70 - 0.50]

    assert result["100"]["n"] == len(expected)
    assert result["100"]["deltas"] == pytest.approx(expected)
    assert result["100"]["mean"] == pytest.approx(mean(expected))
    assert result["100"]["sd"] == pytest.approx(np.std(expected, ddof=1))
    assert result["init"]["mean"] == pytest.approx(mean([0.90 - 0.10, 0.91 - 0.11]))


@pytest.mark.parametrize("largest", [0.4, 0.5, 0.6])
def test_long_schedule_comparison_uses_each_short_seed(largest):
    """Compare against every seed of both shorter executions, treating ties strictly."""
    long = _long_run()
    for row in long["resnet18"]["final"]["seeds"].values():
        row["phi_by_probes"]["300"] = 0.5

    for name in ("exp8", "exp8_a1_v2"):
        studies = {k: _study([0.1, 0.2], [0.3, 0.4]) for k in ("exp8", "exp8_a1_v2")}
        studies[name]["resnet18"]["final"]["seeds"]["seed_1"]["phi"] = largest
        result = _schedule_contrast(dict(studies, exp8_a1_long=long))
        assert result["above_all"] == (0.5 > largest)


def test_accuracy_matched_delta_generalises_to_any_quantity() -> None:
    """Reuse the same accuracy matches across measured quantities."""
    study = _long_run()
    result = architecture.accuracy_matched_delta_phi(study)
    by_accuracy = architecture.accuracy_matched_delta(study, value=lambda p: p["test_acc"])

    for key, pairs in result["pairs"].items():
        assert [p[:4] for p in pairs] == [p[:4] for p in by_accuracy["pairs"][key]]
        expected = mean(p[3] - p[2] for p in pairs)
        assert by_accuracy["per_seed_mean"][key] == pytest.approx(expected)

    assert by_accuracy["sd"] == 0
    assert by_accuracy["ci_low"] == by_accuracy["mean"] == by_accuracy["ci_high"]


def _comparison(*, values=(-1.4, -1.5, -1.6), epochs=2, accuracy=0.8, positive=True):
    """Match corrected runs to a base with a one-unit Newton model gap."""
    records = [_record(-1, value, -2, step) for value, step in zip(values, _STEPS, strict=True)]
    base = dict(epochs_to_target=3, final_acc=0.8)
    updated = dict(epochs_to_target=epochs, final_acc=accuracy)

    updated.update(model_decrease=records, cross_term=_monotone(positive))
    return {"kfac": _method(base, base), "kfac+overlay": _method(updated, updated)}


def _payoff(**kwargs):
    """Use a small bootstrap for synthetic training comparisons."""
    return training.training_payoff(_comparison(**kwargs), training.Payoff(n_boot=_BOOT))


def test_training_payoff() -> None:
    """Vary model gap, time to target, final accuracy and association separately."""
    passing = _payoff()
    assert passing["pass"] and all(passing["checks"].values())
    assert passing["gap_closed"]["median"] == pytest.approx(0.5)
    assert passing["epochs_to_target_median"] == {"kfac": 3, "kfac+overlay": 2}

    assert passing["min_final_acc_delta"] == 0
    assert passing["spearman_by_arm"].keys() == {"kfac+overlay"}
    low = _payoff(values=(-1.1,) * len(_STEPS))
    assert not low["pass"] and not low["checks"]["gap_closed"]
    assert low["checks"]["spearman"]

    slower = _payoff(epochs=None)
    assert not slower["checks"]["epochs_to_target"]
    assert math.isinf(slower["epochs_to_target_median"]["kfac+overlay"])
    assert not _payoff(accuracy=0.79)["checks"]["final_acc"]
    assert _payoff(accuracy=0.796)["checks"]["final_acc"]

    anti = _payoff(positive=False)
    assert not anti["checks"]["spearman"] and anti["spearman"]["rho"] < 0
    missing = training.training_payoff({"kfac": _comparison()["kfac"]})
    assert not missing["pass"] and missing["missing"]


def test_training_payoff_reports_other_correlations() -> None:
    """Report the auxiliary correlation separately and use KFAC with overlay for the decision."""
    study = _comparison()
    study["ekfac+overlay"] = _method(dict(cross_term=_monotone(False)))
    result = training.training_payoff(study, training.Payoff(n_boot=_BOOT))

    assert result["pass"]
    assert result["spearman_by_arm"]["kfac+overlay"]["rho"] == pytest.approx(1.0)
    assert result["spearman_by_arm"]["ekfac+overlay"]["rho"] == pytest.approx(-1.0)
    assert result["spearman"] == result["spearman_by_arm"]["kfac+overlay"]


def test_refresh_stability() -> None:
    """Use the eigenbasis refresh count and reject NaN validation losses."""
    run: Record = dict(n_steps=100, val_loss=[1.0], safeguard=dict(n_refresh_failed=0))
    study = {"ekfac": _method(run), "ekfac+overlay": _method(deepcopy(run))}
    assert training.refresh_stability(study)["pass"]

    run["safeguard"]["n_refresh_failed"] = 1
    failed = training.refresh_stability(study)
    assert not failed["pass"] and failed["max_failed_ratio"] == pytest.approx(1 / (100 / 10))
    faster = training.RefreshStability(refresh_period=1)
    assert training.refresh_stability(study, faster)["pass"]

    run["val_loss"].append(math.nan)
    invalid = training.refresh_stability(study, faster)
    assert not invalid["pass"] and invalid["any_nan_val_loss"]
    assert not training.refresh_stability(_comparison())["pass"]


def _vo(layer: int) -> str:
    """Give the value and output projections at one layer."""
    return f"L{layer}.attn_v->L{layer}.attn_o"


def _qk(layer: int) -> str:
    """Give the query and key projections at one layer."""
    return f"L{layer}.attn_q->L{layer}.attn_k"


def _om(layer: int) -> str:
    """Give the output projection and feed-forward block at one layer."""
    return f"L{layer}.attn_o->L{layer}.mlp"


_NO_ROLE = ["embed->L0.attn_q", "L0.attn_q->L0.attn_v", "L1.attn_q->L1.attn_v"]


def test_pair_role() -> None:
    """Match within-layer and adjacent roles only, independently of layer indices."""
    assert decoder.pair_role(_vo(3)) == "v->o"
    assert decoder.pair_role("L3.attn_k->L3.attn_q") == decoder.pair_role(_qk(0)) == "q<->k"
    assert decoder.pair_role(_om(3)) == "o->mlp"

    assert decoder.pair_role("L2.mlp->L3.attn_q") == "mlp->next.attn_q"
    assert decoder.pair_role("L2.attn_v->L3.attn_v") == "adjacent.attn_v"
    assert decoder.pair_role("L2.mlp->L3.mlp") == "adjacent.mlp"
    assert decoder.pair_role("L2.attn_v->L4.attn_v") is None
    assert all(decoder.pair_role(pair) is None for pair in _NO_ROLE)


def _decoder(*pairs, size=1):
    """Assign decreasing mean couplings in the requested order."""
    return dict(n_params=size, coupling={p: dict(mean=1 / (i + 1)) for i, p in enumerate(pairs)})


def test_decoder_overlap() -> None:
    """Use the largest toy model and ignore an otherwise matching fourth pair."""
    toy = dict(small=_decoder(*_NO_ROLE), large=_decoder(_vo(0), _qk(0), _om(0), size=2))
    strong = _decoder(_vo(5), _qk(5), "L2.mlp->L3.attn_q")
    passing = decoder.decoder_overlap(toy, dict(model=strong))

    assert passing["pass"] and passing["toy_model"] == "large"
    assert passing["toy_role_counts"] == {"v->o": 1, "q<->k": 1, "o->mlp": 1}
    result = passing["llm"]["model"]
    assert result["matched_roles"] == {"v->o": 1, "q<->k": 1}
    assert result["n_matched"] == 2 and result["J"] == pytest.approx(2 / 3)

    weak = _decoder(_vo(5), *_NO_ROLE[:2], _qk(5))
    failing = decoder.decoder_overlap(toy, dict(model=weak))
    assert not failing["pass"] and failing["llm"]["model"]["n_matched"] == 1
    missing = decoder.decoder_overlap(toy, None)
    assert not missing["pass"] and missing["missing"]


def test_decoder_matches_pairs_not_distinct_roles() -> None:
    """Multiple layers can supply independent matches of the same role."""
    toy = dict(reference=_decoder(_vo(0), _vo(1), _vo(2)))
    first = _decoder(_vo(5), _vo(6), _vo(7))
    frozen = dict(first=first, second=_decoder(_vo(9), _vo(10), _vo(11)))
    result = decoder.decoder_overlap(toy, frozen)

    assert result["pass"] and result["llm"].keys() == frozen.keys()
    for row in result["llm"].values():
        assert row["matched_roles"] == {"v->o": 3}
        assert row["n_matched"] == 3 and row["J"] == 1 and row["pass"]


def test_decoder_counts_the_smaller_side_of_each_role() -> None:
    """Match named roles one to one, bounded by the smaller count for each role."""
    cases = [
        ([_vo(0), _vo(1), _vo(2)], [_vo(5), _vo(6), _qk(5)], 2),
        ([_vo(0), _vo(1), _qk(0)], [_vo(5), _qk(5), _qk(6)], 2),
        ([_vo(0), _vo(1), _vo(2)], [_vo(5), _qk(5), _om(5)], 1),

        ([_vo(0), _vo(1), _vo(2)], [_qk(5), _qk(6), _qk(7)], 0),
        (_NO_ROLE, _NO_ROLE, 0),
        ([_vo(0), *_NO_ROLE[:2]], [_vo(5), *_NO_ROLE[1:]], 1),
    ]

    for a, b, expected in cases:
        result = decoder.decoder_overlap(dict(toy=_decoder(*a)), dict(frozen=_decoder(*b)))
        entry = result["llm"]["frozen"]
        assert entry["n_matched"] == expected and entry["J"] == pytest.approx(expected / len(a))
        assert entry["pass"] == (expected >= 2)


def test_decoder_requires_every_language_model() -> None:
    """Require each pretrained language model to meet the overlap criterion independently."""
    toy = dict(reference=_decoder(_vo(0), _vo(1), _vo(2)))
    good = _decoder(_vo(5), _vo(6), _vo(7))
    bad = _decoder(_vo(9), *_NO_ROLE[:2])

    result = decoder.decoder_overlap(toy, dict(first=good, second=bad))
    assert result["llm"]["first"]["pass"]
    assert not result["llm"]["second"]["pass"] and not result["pass"]
