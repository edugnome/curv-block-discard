"""Check normalisation and alignment of step-validity measurements."""

from statistics import mean, pstdev

import pytest

from off_block_hessian.analysis import quadratic_steps as steps
from off_block_hessian.records.article import Record
from off_block_hessian.reporting.manifests import _check_arm_protocol


def _arms() -> dict[str, Record]:
    """Make three arms with the same observations and different update rules."""
    meta: Record = dict(t_grid=[0.1, 1.0], probe_steps=[0, 1], tolerance=0.2)
    meta.update(damping=1, lr=1, batch_size=8)
    result = {}

    for source, study in steps.METHODS.items():
        seeds: Record = {name: {} for name in ("seed_1", "seed_2")}
        aggregate = dict(probes=[dict(step=t) for t in meta["probe_steps"]])
        result[study] = dict(meta=dict(meta, step_source=source), seeds=seeds, aggregate=aggregate)

    return result


def test_step_source_identifies_the_arm():
    """Only the K-FAC measurements may omit the step source."""
    arms = _arms()
    _check_arm_protocol(arms)
    del arms["exp11"]["meta"]["step_source"]
    _check_arm_protocol(arms)

    for name in arms:
        changed = _arms()
        changed[name]["meta"]["step_source"] = "adam" if name != "exp11_adam" else "sgd"
        with pytest.raises(ValueError):
            _check_arm_protocol(changed)

    del arms["exp11_sgd"]["meta"]["step_source"]
    with pytest.raises(ValueError):
        _check_arm_protocol(arms)


@pytest.mark.parametrize("field", ["damping", "lr", "batch_size", "tolerance", "t_grid"])
def test_arms_must_share_the_protocol(field):
    """Require all methods to share damping, learning rate, batch size, tolerance and grid."""
    arms = _arms()
    meta = arms["exp11_adam"]["meta"]
    meta[field] = meta[field] * 2

    with pytest.raises(ValueError):
        _check_arm_protocol(arms)


@pytest.mark.parametrize("missing", ["arm", "seed", "step"])
def test_incomplete_arm_rejected(missing):
    """Require the same seeds and the same sequence of updates for each method."""
    arms = _arms()
    if missing == "arm":
        del arms["exp11"]

    elif missing == "seed":
        del arms["exp11_sgd"]["seeds"]["seed_1"]
    else:
        arms["exp11_adam"]["aggregate"]["probes"][0]["step"] += 1

    with pytest.raises(ValueError):
        _check_arm_protocol(arms)


def _probe(seed, norm, secant, *, step=0):
    """Create a positive quadratic with different measured endpoint curvature."""
    terms = dict(norm_d0=norm, lambda_norm_d0_sq=norm**2, g_dot_d0=0, d0_H_d0=2.0)
    curve = [dict(t=t, dL=t**2 * secant / 2, m=t**2 * (2 + norm**2) / 2) for t in steps.GRID]
    raw = dict(step=step, curve_d0=curve, decomposition=terms, payoff=dict(loss_theta=2))

    raw["sharpness"] = dict(lambda_max=2, lambda_min=0)
    raw["kinks"] = dict(n_relu=10, rows=[dict(t=1, relu_flips=1)])
    return steps._probe(seed, raw, 1.0)


def test_secant_curvature_averages_normalised_seed_values() -> None:
    """Divide each secant by its own squared displacement before reducing seeds."""
    samples = [(1.0, 7.0), (3.0, 9.0)]
    probes = [_probe(i, *sample) for i, sample in enumerate(samples)]
    normalised = [value / norm**2 for norm, value in samples]

    _, _, _, secant, *_ = steps.seed_statistics(probes, 0)
    assert secant == pytest.approx((mean(normalised), pstdev(normalised)))

    for probe, (_, raw_secant) in zip(probes, samples, strict=True):
        assert probe.local / probe.secant == pytest.approx(2.0 / raw_secant)


@pytest.mark.parametrize("extent", [None, 0.01, 0.1, 0.25, 1.0])
def test_short_prefix_counts_only_defined_extents(extent):
    """Use a closed upper limit and exclude empty prefixes from both counts."""
    probe = _probe(1, 1.0, 3.0)
    empty = _probe(2, 1.0, 30.0)

    index = 0 if extent is None else steps.GRID.index(extent) + 1
    if index < len(steps.GRID):
        probe.change[index] *= 2
    summary = steps._short_prefixes([probe, empty], tolerance=0.1)

    assert summary["defined"] == int(extent is not None)
    assert summary["total"] == 2
    assert summary["median"] == extent
    for cut, count in summary["at_most"].items():
        assert count == int(extent is not None and extent <= float(cut))


def test_coarse_prefixes_count_defined_quarters_from_step_twenty() -> None:
    """The quarter-step cut applies at ten per cent error, excluding initial probes."""
    initial = _probe(1, 1, 3)
    quarter = _probe(1, 1, 3, step=20)
    empty = _probe(1, 1, 30, step=60)
    full = _probe(1, 1, 3, step=steps.STEPS[-1])

    quarter.change[steps.GRID.index(0.5)] *= 1.25
    methods = dict(kfac=[initial, quarter, empty, full], sgd=[full], adam=[full])
    coarse = steps._main_summary(methods)["damped_from_20"]
    assert (coarse["total"], coarse["defined"]) == (5, 4)
    assert coarse["at_most"]["0.25"] == 1


def test_late_medians_exclude_empty_prefixes_at_each_tolerance() -> None:
    """Hold the late window fixed while the error limit changes each probe’s validity prefix."""
    first = _probe(1, 1, 3, step=steps.STEPS[-1])
    second = _probe(1, 1, 3, step=steps.STEPS[-1])
    missing = _probe(1, 1, 30, step=steps.STEPS[-1])

    for probe, mild, severe in ((first, 0.05, 0.25), (second, 0.1, 0.5)):
        probe.change[steps.GRID.index(mild)] *= 1.25
        probe.change[steps.GRID.index(severe)] *= 3

    methods = dict(kfac=[_probe(1, 1, 3, step=60), first], sgd=[second], adam=[missing])
    sweep = steps._main_summary(methods)["late_damped"]
    assert sweep["0.05"]["median"] == pytest.approx(mean([0.01, 0.05]))
    assert sweep["0.5"]["median"] == pytest.approx(mean([0.1, 0.25]))


def test_final_curvature_ratio_divides_normalised_seed_means() -> None:
    """Different displacements distinguish a ratio of means from a mean of ratios."""
    first = _probe(1, 1, 4, step=steps.STEPS[-1])
    second = _probe(2, 2, 1, step=steps.STEPS[-1])
    result = steps._method_summary([_probe(1, 3, 10, step=200), first, second])

    expected = mean([2, 2 / 4]) / mean([4, 1 / 4])
    assert result["final_ratio_of_means"] == pytest.approx(expected)
    assert result["final_ratio_range"] == pytest.approx([2 / 4, 2])

    opposite = _probe(2, 1, -4, step=steps.STEPS[-1])
    cancelled = steps._method_summary([first, opposite])
    assert cancelled["final_ratio_of_means"] is None
    assert cancelled["final_ratio_range"] == pytest.approx([-0.5, 0.5])


def test_curvature_ranges_pool_only_kfac_and_sgd_from_sixty() -> None:
    """Pool only KFAC and SGD curvature ratios at step 60 and later."""
    kfac = [_probe(1, 1, 40, step=20), _probe(1, 1, 1, step=60)]
    kfac.append(_probe(1, 1, 2, step=steps.STEPS[-1]))
    sgd = [_probe(1, 2, 4, step=steps.STEPS[-1])]

    adam = [_probe(1, 1, 8, step=60), _probe(1, 1, 0.5, step=steps.STEPS[-1])]
    result = steps._main_summary(dict(kfac=kfac, sgd=sgd, adam=adam))
    assert result["kfac_sgd_ratio_range_from_60"] == pytest.approx([2 / 4, 2 / 1])
    assert result["adam"]["ratio_range_from_60"] == pytest.approx([2 / 8, 2 / 0.5])
