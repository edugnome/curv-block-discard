"""Check single merges against dense projections and independent allocations."""

import json
from itertools import combinations
from math import inf, nextafter

import numpy as np
import pytest

from off_block_hessian.analysis import block_pairs, merge_inputs, merge_selection
from off_block_hessian.analysis.block_pairs import ADJACENT, GROUPS, reductions


def test_merge_conserves_symmetric_mass():
    """The two transposed blocks contribute equally to the new diagonal."""
    rng = np.random.default_rng(921)
    x = rng.normal(size=(8, 8))
    matrix = x @ x.T
    blocks = dict(first=slice(0, 3), second=slice(3, 5), last=slice(5, 8))

    norm = np.linalg.norm
    diagonal = {k: float(norm(matrix[i, i])) for k, i in blocks.items()}

    scores = {}
    for i, a in enumerate(blocks):
        for b in list(blocks)[i + 1 :]:
            value = norm(matrix[blocks[a], blocks[b]])
            scores[a, b] = value / np.sqrt(diagonal[a] * diagonal[b])

    gains = reductions(diagonal, scores)
    expected = 2 * norm(matrix[:3, 3:5]) ** 2 / norm(matrix) ** 2
    assert gains["first", "second"] == pytest.approx(expected)

    total = sum(v**2 for v in diagonal.values()) / norm(matrix) ** 2
    assert total + sum(gains.values()) == pytest.approx(1.0)


def test_incomplete_block_pairs():
    """Require an estimate for every cross-block pair before computing merge gains."""
    with pytest.raises(ValueError):
        reductions({"x": 1.0, "y": 2.0}, {})


def _fraction(matrix, labels):
    """Mask every entry whose coordinates belong to the same group."""
    cross = labels[:, None] != labels[None, :]
    return float(np.sum(matrix[cross] ** 2) / np.sum(matrix**2))


def _norms(matrix, labels):
    """Measure the diagonal blocks in an arbitrary partition."""
    norm = np.linalg.norm
    return {i: float(norm(matrix[labels == i][:, labels == i])) for i in set(labels)}


def _record(matrix, sizes):
    """Form the measured quantities directly from a dense symmetric matrix."""
    labels = np.repeat(GROUPS, sizes)
    norms = _norms(matrix, labels)
    coupling = {}

    for a, b in combinations(GROUPS, 2):
        block = matrix[labels == a][:, labels == b]
        score = np.linalg.norm(block) / np.sqrt(norms[a] * norms[b])
        coupling[f"{a}->{b}"] = float(score)

    record = dict(phi=_fraction(matrix, labels), group_sizes=sizes, test_acc=0.5)
    return dict(record, diag_frob=norms, coupling=coupling)


@pytest.mark.parametrize("kind", ["positive", "indefinite", "diagonal"])
def test_every_merge_against_direct_projection(kind):
    """Merging coordinates gives the same residual mass and both references."""
    sizes = [1, 2, 1, 1, 3, 2]
    labels = np.repeat(GROUPS, sizes)
    x = np.random.default_rng(647).normal(size=(sum(sizes), sum(sizes)))

    matrix = x @ x.T if kind == "positive" else x + x.T
    if kind == "diagonal":
        matrix = np.eye(len(x))
    record = _record(matrix, sizes)
    pairs = block_pairs.compare_map(record).pairs

    for a, b in combinations(GROUPS, 2):
        merged = np.where(labels == b, a, labels)
        row = pairs[a, b]
        phi = _fraction(matrix, merged)
        norms = _norms(matrix, merged)

        assert row["phi_after"] == pytest.approx(phi)
        assert row["gain"] == pytest.approx(record["phi"] - phi)
        assert row["merged_size"] == np.sum(merged == a)
        assert row["merged_norm"] == pytest.approx(norms[a])

        null = _fraction(np.ones_like(matrix), merged)
        shares = np.array(list(norms.values())) / sum(norms.values())
        assert row["merged_phi_null"] == pytest.approx(null)
        assert row["merged_phi_sep"] == pytest.approx(1 - shares @ shares)

        added = 2 * np.sum(labels == a) * np.sum(labels == b)
        assert row["extra_entries"] == added
        assert row["gain_per_entry"] == pytest.approx((record["phi"] - phi) / added)

        outside = np.count_nonzero(labels[:, None] != labels[None, :])
        density = record["phi"] / outside
        assert row["size_gain_per_entry"] == pytest.approx(density)
        assert row["size_gain"] == pytest.approx(density * added)
        assert row["uniform_gain"] == pytest.approx(record["phi"] / len(pairs))


def test_exact_ties_give_all_maximisers_and_loss_interval():
    """Break a score tie by one ulp while holding all measured gains fixed."""
    a, b, c = ADJACENT
    gains = {a: 0.125, b: 0.25, c: 0.375}
    scores = {b: 2.0, c: 1.0, a: 2.0}
    tied = merge_selection.best_choices(scores, gains)

    losses = [gains[c] - gains[k] for k in (a, b)]
    assert set(tied.winners) == {a, b}
    assert tied.margin == 0
    assert tied.loss_range == (min(losses), max(losses))

    scores[b] = nextafter(scores[a], inf)
    unique = merge_selection.best_choices(scores, gains)
    assert unique.margin == scores[b] - scores[a]
    assert unique.loss_range == (losses[1], losses[1])
    assert merge_selection.common_pair([unique, unique]) == b

    for group in ([], [tied], [unique, merge_selection.best_choices(gains, gains)]):
        with pytest.raises(ValueError):
            merge_selection.common_pair(group)


def _sparse():
    """Put the largest cross-block outside the adjacent stages."""
    matrix = np.diag([1.0, 6.0, 4.0, 3.0, 1.0, 1.0])
    for i, j, value in [(1, 2, 3), (2, 3, 4), (3, 4, 2), (0, 5, 5)]:
        matrix[i, j] = matrix[j, i] = value
    return matrix


def test_load_primary_not_sweep_and_preserve_full_key():
    """Load final primary estimates keyed by bundle, model, snapshot and seed."""
    name = "exp8"
    panel = merge_inputs.PANELS[name]
    record = _record(_sparse(), [1] * len(GROUPS))

    record["phi_by_probes"] = {"30": 0.0}
    seeds = {f"seed_{seed}": record for seed in panel.seeds}
    data = {model: dict(final=dict(seeds=seeds), init={}) for model in panel.models}
    sample = merge_inputs.load_bundle(name, json.dumps(data).encode())

    expected = {(name, m, "final", s) for m in data for s in panel.seeds}
    assert sample.keys() == expected
    assert all(row["phi"] == record["phi"] for row in sample.values())

    seeds.popitem()
    with pytest.raises(ValueError):
        merge_inputs.load_bundle(name, json.dumps(data).encode())


def test_sensitivity_requires_the_same_checkpoint():
    """Permit different probe estimates for the same checkpoint and require equal test accuracy."""
    name = merge_inputs.LONG
    panel = merge_inputs.PANELS[name]
    main = merge_inputs.Key(name, panel.models[0], panel.snapshot, panel.seeds[0])
    repeat = main._replace(bundle=merge_inputs.SENSITIVITY)

    record = _record(_sparse(), [1] * len(GROUPS))
    other = _record(np.eye(len(GROUPS)), record["group_sizes"])
    rows = {main: record, repeat: other}
    merge_inputs.check_sensitivity(rows)
    rows[repeat]["test_acc"] /= 2

    with pytest.raises(ValueError):
        merge_inputs.check_sensitivity(rows)


def test_duplicate_orientation_and_profile_coverage():
    """Each unordered pair and each diagonal group must occur exactly once."""
    row = _record(_sparse(), [1] * len(GROUPS))
    a, b = ADJACENT[0]
    row["coupling"][f"{b}->{a}"] = row["coupling"][f"{a}->{b}"]

    with pytest.raises(ValueError):
        block_pairs.compare_map(row)

    del row["coupling"][f"{b}->{a}"]
    del row["diag_frob"][a]
    with pytest.raises(ValueError):
        block_pairs.compare_map(row)


def test_inconsistent_estimates_are_not_completed_from_the_sweep():
    """The primary fraction must agree with the same run's cross-block masses."""
    row = _record(_sparse(), [1] * len(GROUPS))
    row["phi_by_probes"] = {"30": row["phi"]}
    row["phi"] /= 2

    with pytest.raises(ValueError):
        block_pairs.compare_map(row)


def test_calibration_and_candidate_sets_are_separate():
    """The adjacent decision uses the full-map forecast but a local optimum."""
    matrix = _sparse()
    record = _record(matrix, [1] * len(GROUPS))
    pairs, choices = block_pairs.compare_map(record)
    norms = np.diag(matrix)

    weights = np.outer(norms, norms)
    budget = np.triu(weights, 1).sum()
    for i, j in combinations(range(len(norms)), 2):
        target = record["phi"] * weights[i, j] / budget
        assert pairs[GROUPS[i], GROUPS[j]]["profile_gain"] == pytest.approx(target)

    for field in ("gain", "profile_gain", "uniform_gain", "size_gain"):
        total = sum(row[field] for row in pairs.values())
        assert total == pytest.approx(record["phi"])
    assert sum(p["profile_error"] for p in pairs.values()) == pytest.approx(0.0)

    for domain, pool in [("inner3", ADJACENT), ("all15", tuple(pairs))]:
        row = choices[domain]
        gains = [pairs[k]["gain"] for k in pool]
        selected = max(pool, key=lambda k: pairs[k]["profile_weight"])
        forgone = max(gains) - pairs[selected]["gain"]

        assert row["profile_regret_min"] == pytest.approx(forgone)
        assert row["profile_regret_max"] == pytest.approx(forgone)
        assert row["size_regret_min"] == 0
        assert row["size_regret_max"] == pytest.approx(max(gains) - min(gains))
        assert not row["global_best_in_inner"]


def test_tied_profile_keeps_the_whole_error_range():
    """An equal diagonal profile can select both the best and the worst merge."""
    matrix = _sparse()
    np.fill_diagonal(matrix, 1.0)
    record = _record(matrix, [1] * len(GROUPS))
    pairs, choices = block_pairs.compare_map(record)

    for domain, pool in [("inner3", ADJACENT), ("all15", tuple(pairs))]:
        row = choices[domain]
        gains = [pairs[k]["gain"] for k in pool]
        errors = [gain - record["phi"] / len(pairs) for gain in gains]

        assert row["selected_error_min"] == pytest.approx(min(errors))
        assert row["selected_error_max"] == pytest.approx(max(errors))
        assert row["profile_regret_min"] == 0
        assert row["profile_regret_max"] == pytest.approx(max(gains) - min(gains))
        assert not row["first_equal"]


def test_zero_mass_does_not_erase_profile_order():
    """Retain distinct diagonal-product scores even when all forecast gains are zero."""
    matrix = np.diag(np.diag(_sparse()))
    record = _record(matrix, [1] * len(GROUPS))
    pairs, choices = block_pairs.compare_map(record)

    assert all(p["profile_gain"] == 0 for p in pairs.values())
    for row in choices.values():
        assert row["profile_gain_margin"] == row["profile_regret_max"] == 0
        assert row["profile_margin"] > 0
        assert not row["first_equal"] and not row["order_equal"]


def test_signed_substitutions_and_localisation():
    """Residual differences favour the second merge when it removes more mass."""
    matrix = _sparse()
    record = _record(matrix, [1] * len(GROUPS))
    pairs, choices = block_pairs.compare_map(record)
    inner = choices["inner3"]

    for (i, a), (j, b) in combinations(enumerate(ADJACENT, 1), 2):
        suffix = f"{i}{i + 1}_{j}{j + 1}"
        obs = 2 * (matrix[j, j + 1] ** 2 - matrix[i, i + 1] ** 2) / (matrix**2).sum()
        control = pairs[b]["profile_gain"] - pairs[a]["profile_gain"]

        assert inner[f"contrast_{suffix}"] == pytest.approx(obs)
        assert inner[f"control_{suffix}"] == pytest.approx(control)
        assert inner[f"residual_{suffix}"] == pytest.approx(obs - control)

    for domain, pool, omit in [("inner3", ADJACENT, 1), ("all15", pairs, 2)]:
        row = choices[domain]
        kept = set(pool) - set(ADJACENT[:omit])
        errors = [abs(pairs[k]["profile_error"]) for k in kept]

        assert row["mae_without"] == pytest.approx(np.mean(errors))
        total = row["omitted_contribution"] + sum(errors) / len(pool)
        assert row["mae"] == pytest.approx(total)


def test_network_contrasts_are_paired_and_signed():
    """Compare residuals and prediction errors in opposite network directions."""
    matrix = _sparse()
    residual = block_pairs.compare_map(_record(matrix, [1] * len(GROUPS)))
    matrix[0, -1] = matrix[-1, 0] = 0
    plain = block_pairs.compare_map(_record(matrix, [1] * len(GROUPS)))

    merge_selection.network_contrasts(residual, plain)
    for pair, r in residual.pairs.items():
        p = plain.pairs[pair]
        assert r["delta_phi_r_p"] == pytest.approx(r["phi_after"] - p["phi_after"])
        assert "delta_phi_r_p" not in p

    for domain, pool in [("inner3", ADJACENT), ("all15", tuple(residual.pairs))]:
        row = residual.choices[domain]
        delta = plain.choices[domain]["mae"] - row["mae"]
        assert row["delta_mae_p_r"] == pytest.approx(delta)

        errors = [residual.pairs[k]["delta_abs_error_p_r"] for k in pool]
        assert np.mean(errors) == pytest.approx(delta)
        assert row["n_error_p_gt_r"] == sum(e > 0 for e in errors)
        assert row["n_error_p_lt_r"] == sum(e < 0 for e in errors)
        assert row["n_error_ties"] == errors.count(0)


def test_invalid_mass_cannot_become_zero():
    """Reject non-finite intermediate norms and inconsistent off-block fractions."""
    for scale in (1e-300, 1e300, inf):
        with pytest.raises(ValueError):
            reductions({"a": scale, "b": scale}, {("a", "b"): 0.1})

    record = _record(_sparse(), [1] * len(GROUPS))
    for value in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            block_pairs.compare_map(dict(record, phi=value))


def test_single_edge_and_permuted_keys():
    """The only cross-block action disappears on merging its two endpoints."""
    matrix = np.eye(len(GROUPS))
    matrix[1, 2] = matrix[2, 1] = -2.0
    record = _record(matrix, [1] * len(GROUPS))
    result = block_pairs.compare_map(record)

    for name in ("coupling", "diag_frob"):
        record[name] = dict(reversed(record[name].items()))
    assert result == block_pairs.compare_map(record)
    edge = result.pairs[GROUPS[1], GROUPS[2]]
    assert edge["phi_after"] == pytest.approx(0.0)


def test_probe_budget_cannot_be_replaced_by_a_sweep():
    """A different primary probe count invalidates the run even with a matching sweep."""
    name = merge_inputs.LONG
    panel = merge_inputs.PANELS[name]
    record = _record(_sparse(), [1] * len(GROUPS))
    record["phi_by_probes"] = {str(panel.probes): record["phi"]}

    seeds = {f"seed_{s}": record for s in panel.seeds}
    data: dict = {m: {panel.snapshot: dict(seeds=seeds)} for m in panel.models}
    training = dict(epochs=panel.epochs)
    config = dict(n_probes=panel.probes, hessian_batch_size=32, training=training)
    data["meta"] = dict(config=config)

    raw = json.dumps(data).encode()
    assert merge_inputs.load_bundle(name, raw)
    with pytest.raises(ValueError):
        merge_inputs.load_bundle(name, b'{"meta": {},' + raw[1:])

    config["n_probes"] = 1
    with pytest.raises(ValueError):
        merge_inputs.load_bundle(name, json.dumps(data).encode())


def test_same_best_pair_need_not_give_same_ranking():
    """The runners-up may swap even though both rules agree on the optimum."""
    matrix = _sparse()
    matrix[1, 2] = matrix[2, 1] = 5.0
    matrix[2, 3] = matrix[3, 2] = 1.0
    record = _record(matrix, [1] * len(GROUPS))

    ranking = block_pairs.compare_map(record).choices["inner3"]
    assert ranking["first_equal"] and not ranking["order_equal"]
