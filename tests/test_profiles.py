"""Check seed pairing, curvature profiles and training diagnostics on small samples."""

from itertools import permutations
from statistics import mean, pstdev, stdev

import numpy as np
import pytest
from scipy.stats import spearmanr

from off_block_hessian.analysis import profiles, profiles_coupling, profiles_training
from off_block_hessian.records.article import Record


def test_profile_uses_each_seeds_own_diagonal() -> None:
    """Compute the reference separately from each seed's norms, then average the fractions."""
    norms = [(2, 1), (3, 5), (1, 6)]

    seeds = {
        str(i): dict(phi=0.5, diag_frob=dict(a=a, b=b), group_sizes=[1, 2])
        for i, (a, b) in enumerate(norms)
    }

    result = profiles.profile(seeds)
    expected = [2 * a * b / (a + b) ** 2 for a, b in norms]
    assert result["sep"] == pytest.approx(mean(expected))
    assert result["scale"] == pytest.approx(mean(0.5 / (1 - x) for x in expected))


def _toy(values: list[float], sizes: tuple[int, int]) -> Record:
    """Give each fixed decoder its own partition and several probe estimates."""
    seeds = {
        str(i): dict(phi=value, group_sizes=list(sizes), diag_frob=dict(a=2, b=1))
        for i, value in enumerate(values)
    }

    return dict(phi=dict(mean=mean(values)), seeds=seeds)


def test_toy_extremes_keep_each_selected_models_size_reference() -> None:
    """Use only mean Phi to rank models and report the size reference for the selected extremes."""
    low = _toy([0.3, 0.1, 0.2], (1, 1))
    high = _toy([0.5, 0.6, 0.7], (4, 1))
    middle = _toy([0.01, 0.9, 0.4], (2, 1))
    tied = _toy([0.2] * 3, (8, 1))

    study = dict(meta={}, large=high, medium=middle, small=low, tied=tied)
    result = profiles.toy_extremes(study)
    assert result["minimum"]["model"] == "small"
    assert result["maximum"]["model"] == "large"

    assert result["minimum"]["phi"] == pytest.approx(mean([0.3, 0.1, 0.2]))
    assert result["maximum"]["phi"] == pytest.approx(mean([0.5, 0.6, 0.7]))
    assert result["minimum"]["size_reference"] == pytest.approx(2 / 2**2)
    assert result["maximum"]["size_reference"] == pytest.approx(2 * 4 / 5**2)

    middle["phi"]["mean"] = 0.95
    with pytest.raises(ValueError):
        profiles.toy_extremes(study)


def test_zero_diagonal_has_no_profile_reference() -> None:
    """Reject a zero diagonal profile even when the full norm is positive."""
    with pytest.raises(ValueError):
        profiles.measured_profile(dict(phi=1, diag_frob=dict(a=0, b=0)))


def _checkpoint(values: list[float], names: str) -> Record:
    """Give the two probe budgets different measurements at each checkpoint."""
    seeds = {}
    for key, value in zip(names, values, strict=True):
        sweep = {"100": value / 2, "300": value}
        seeds[key] = dict(test_acc=value, phi=value / 2, phi_by_probes=sweep)

    return {"seeds": seeds}


def test_long_schedule_pairs_by_seed_and_uses_two_spread_conventions() -> None:
    """Only the paired difference uses a sample standard deviation."""
    a, b = [0.2, 0.3, 0.7], [0.5, 0.1, 0.2]
    residual = _checkpoint(a, "abc")
    plain = _checkpoint(b[::-1], "cba")
    result = profiles.paired_checkpoint(residual, plain)

    delta = [x - y for x, y in zip(a, b, strict=True)]
    assert result["resnet"] == pytest.approx((mean(a), pstdev(a)))
    assert result["plain"] == pytest.approx((mean(b), pstdev(b)))
    assert result["delta"] == pytest.approx((mean(delta), stdev(delta)))

    del plain["seeds"]["a"]
    with pytest.raises(ValueError):
        profiles.paired_checkpoint(residual, plain)


def test_accuracy_matching_weights_seeds_not_pairs() -> None:
    """Average matching checkpoints within each seed before giving the seeds equal weight."""
    residual = dict(final=_checkpoint([0.6, 0.4], "ab"))
    first = _checkpoint([0.5, 0.5], "ab")
    last = _checkpoint([0.6, 0.8], "ab")
    plain = dict(init=last, mid=first, final=last)

    study = dict(resnet18=residual, plain_resnet18=plain)
    result = profiles.matched_accuracy(study, 0.15)
    seed_a = mean([0.6 - 0.5, 0.6 - 0.6])
    seed_b = 0.4 - 0.5
    assert result["mean"] == pytest.approx(mean([seed_a, seed_b]))


def test_head_mass_and_body_scale_from_an_exact_hessian() -> None:
    """Counting each edge once preserves the head share and halves the squared off-block norm."""
    hessian = np.array([[2, 1, 3], [1, 4, 2], [3, 2, 5]])
    names = ("a", "b", "head")
    diagonal = dict(zip(names, hessian.diagonal(), strict=True))
    coupling = {}

    for i, j in zip(*np.triu_indices(len(names), 1), strict=True):
        scale = np.sqrt(hessian[i, i] * hessian[j, j])
        coupling[f"{names[i]}->{names[j]}"] = abs(hessian[i, j]) / scale

    result = profiles.head_contribution(dict(diag_frob=diagonal, coupling=coupling))
    off = hessian - np.diag(hessian.diagonal())
    share = 1 - np.sum(off[:-1, :-1] ** 2) / np.sum(off**2)
    body = hessian[:-1, :-1]
    assert result["head_share"] == pytest.approx(share)

    assert result["body_scale"] == pytest.approx(np.trace(body) ** 2 / np.sum(body**2))
    del coupling["a->b"]
    with pytest.raises(ValueError):
        profiles.head_contribution(dict(diag_frob=diagonal, coupling=coupling))


def test_only_loss_rejections_enter_separate_medians() -> None:
    """Pair the model and penalty changes before taking the undamped median."""
    changes = [(-12, 1), (-4, 3), (-8, 2)]
    base = dict(m_kfac=1, loss_d0=2, norm_d0=2, damping=2)
    records = []

    for change, norm in changes:
        proposal = dict(m_proposal=1 + change, loss_d1=3, norm_d1=norm)
        records.append(dict(**base, **proposal, rejected_by="loss", accepted=False))

    records.append({**records[0], "rejected_by": "model"})
    records.append({**records[1], "rejected_by": None, "accepted": True})
    result = profiles_training.loss_rejections(records)
    undamped = [change - (norm**2 - base["norm_d0"] ** 2) for change, norm in changes]

    assert result["count"] == len(changes)
    assert result["lower_q"] == sum(value < 0 for value in undamped)
    assert result["delta_q"] == pytest.approx(np.median(undamped))


def test_solver_costs_distinguish_logged_iterations_from_all_stops() -> None:
    """Use recorded iterations for solve cost but every solve for the stop rate."""
    solves = dict(n_solves=4, n_negative_curvature=1)
    epochs = dict(val_acc=[0.6], wall_sec_per_epoch=[12], hvp_per_epoch=[16])
    iterations = [{"n_hvp_newton": 3}]

    run: Record = dict(**epochs, newton_cg=solves, n_steps=4, model_decrease=iterations)
    result = profiles_training.training_cost({"first": run})

    assert result["hvp_per_solve"] == run["model_decrease"][0]["n_hvp_newton"]
    assert result["hvp_per_step"] == sum(run["hvp_per_epoch"]) / run["n_steps"]
    assert result["stop_rate"] == solves["n_negative_curvature"] / solves["n_solves"]


def _pairs(scale: float) -> Record:
    """Generate actions with distinct source and receiver factors."""
    pairs = {}

    for i, j in permutations(range(1, 5), 2):
        coupling = (i + j) ** 2 + i * j
        action = scale * i**2 * j * (1 + i * j)
        pairs[f"{i}->{j}"] = dict(coupling=coupling, eps=action)

    return pairs


def test_symmetric_action_counts_each_unordered_pair_once() -> None:
    """Compare with the geometric mean of the two measured orientations."""
    pairs = _pairs(1)
    expected = []

    for key, values in pairs.items():
        i, j = key.split("->")

        if i < j:
            reverse = pairs[f"{j}->{i}"]
            target = np.sqrt(values["eps"] * reverse["eps"])
            expected.append((values["coupling"], target))

    result = profiles_coupling.associations([dict(pairs=pairs)])
    assert result["symmetric"] == pytest.approx(spearmanr(expected).statistic)
    assert result["n_symmetric"] == len(expected)

    pairs["1->2"]["coupling"] *= 2
    with pytest.raises(ValueError):
        profiles_coupling.associations([dict(pairs=pairs)])


def test_coupling_order_cannot_drop_a_pair_because_action_is_missing() -> None:
    """The fourth coupling uses all pairs; ranks use only pairs with measured action."""
    pairs = _pairs(1)
    expected = sorted({v["coupling"] for v in pairs.values()}, reverse=True)[3]
    pairs["1->2"]["eps"] = np.nan
    pooled = profiles_coupling.pooled_action([dict(pairs=pairs)])

    assert pooled["minimum_fourth"] == expected
    assert pooled["count"] == len(pairs) - 1
    del pairs["1->2"], pairs["2->1"]
    with pytest.raises(ValueError):
        profiles_coupling.pooled_action([dict(pairs=pairs)])


def test_adjustment_removes_refresh_specific_multiplicative_effects() -> None:
    """Positive row and column rescalings within each refresh preserve the adjusted ranks."""
    rng = np.random.default_rng(42)
    original, scaled = [], []

    for scale in (2, 7):
        pairs = _pairs(scale)
        changed = {}

        for key, values in pairs.items():
            i, j = map(int, key.split("->"))
            values["eps"] *= rng.uniform()
            changed[key] = {**values, "eps": values["eps"] * i**scale / j}

        original.append(dict(pairs=pairs))
        scaled.append(dict(pairs=changed))

    reference = profiles_coupling.associations(original)
    adjusted = profiles_coupling.associations(scaled)
    assert adjusted["adjusted"] == pytest.approx(reference["adjusted"])
