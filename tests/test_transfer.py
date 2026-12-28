"""Check comparisons of correction losses across minibatches and subspaces."""

import numpy as np
import pytest

from off_block_hessian.analysis import pilot_comparison
from off_block_hessian.analysis import transfer as tr
from off_block_hessian.analysis.transfer_mass import capture_bounds, persistence


def test_held_out_choice_is_not_scored_on_the_selection_batch() -> None:
    """The selected direction can lose on every batch left for evaluation."""
    pair = ("left", "right")
    training = {"left": 2.0, "right": 1.0}
    losses = [(1.0, 5.0), (3.0, 1.0), (4.0, 2.0), (7.0, 4.0)]
    batches = [dict(left=x, right=y, base=2.0) for x, y in losses]

    folds = tr.batch_choices(training, batches, pair, frozenset({"left"}))
    for i, fold in enumerate(folds):
        means = np.mean(np.delete(losses, i, axis=0), axis=0)
        excess = means - means.min()
        selected = np.argmin(losses[i])

        assert fold["separate"] == pytest.approx(excess[selected])
        assert fold["construction"] == pytest.approx(excess[1])
        assert fold["full"] == pytest.approx(excess[0])
        eligible_gap = means[0] - 2.0 if losses[i][0] < 2.0 else 0.0
        assert fold["accepted_minus_base"] == pytest.approx(eligible_gap)


def test_unresolved_choice_favours_base_then_full() -> None:
    """Use the tolerance to resolve choices and raw cross-entropy to measure excess loss."""
    pair = ("left", "right")
    tied = dict(base=tr.EPS, left=tr.EPS / 2, right=0.0)
    other = dict(base=1.0, left=4.0, right=3.0)

    batches = [tied, other, other, other]
    first = tr.batch_choices(tied, batches, pair, frozenset(pair))[0]
    assert first["separate"] == other["left"] - other["right"]
    assert first["accepted_minus_base"] == 0

    with pytest.raises(ValueError):
        tr.batch_choices(tied, batches[:-1], pair, frozenset(pair))


def test_fallback_is_applied_independently() -> None:
    """Rejecting both proposals produces a tie irrespective of their losses."""
    losses = dict(full=1.0, rest=2.0, base=3.0)
    assert tr.applied(losses, frozenset()) == (losses["base"], losses["base"])
    assert tr.applied(losses, frozenset({"rest"})) == (losses["base"], losses["rest"])


def test_unresolved_length_is_not_a_split() -> None:
    """A split needs strict, opposed preferences at the two matched lengths."""
    loss = dict(full=0.0, rest_F=tr.EPS, full_B=1.0, rest=0.0)
    assert tr.matched_winner(loss) == "unresolved"
    assert tr.matched_winner(dict(loss, rest_F=2 * tr.EPS)) == "split"


def test_gram_bounds_contain_the_orthogonal_projection() -> None:
    """The eigenvalue bounds enclose the projection for either basis."""
    basis = np.array([[1.0, 2.0], [1.0, -1.0], [0.0, 3.0]])
    action = np.array([3.0, -2.0, 2.0])
    norm_sq = float(action @ action)
    orthogonal, _ = np.linalg.qr(basis)

    reference = np.linalg.norm(orthogonal.T @ action) ** 2 / norm_sq
    for vectors in (orthogonal, basis):
        coordinates = vectors.T @ action
        gram = vectors.T @ vectors
        low, high = np.linalg.eigvalsh(gram)

        rho = float(coordinates @ coordinates) / norm_sq
        lower, upper = capture_bounds(rho, low, high)
        assert lower - 1e-14 <= reference <= upper + 1e-14


def test_singular_span_has_no_inverse_gram_estimate() -> None:
    """The projection bounds need a strictly positive smallest Gram eigenvalue."""
    with pytest.raises(ValueError):
        capture_bounds(0.5, 0.0, 2.0)


def test_persistence_requires_joint_selection_and_a_resolved_remainder_win() -> None:
    """Only a P win for the remainder can still be shared on the unmeasured M batches."""
    selected = dict(disagrees=True)
    excluded = dict(disagrees=False)
    both = dict(P=selected, M=selected)

    contrasts = [-1.0, tr.EPS, 1.0, 0.5]
    records = [dict(both, key=i, P_on_B=gap) for i, gap in enumerate(contrasts)]
    records.append(dict(key=len(records), P=excluded, M=selected, P_on_B=1.0))

    result = persistence(records)
    possible = {i for i, gap in enumerate(contrasts) if gap > tr.EPS}
    assert set(result["possible"]) == possible
    assert result["lower_bound"] == 0
    assert result["upper_bound"] == len(possible)


def _trial(key: tr.State, training: tr.Loss, batches: list[tr.Loss]) -> tr.Checkpoint:
    """Set neutral model and length tests so only the loss on A can reject an arm."""
    loss = dict(theta=5.0, base=5.0, base_scaled=5.0, off=5.0, ctrl_U=3.0)
    loss.update(full=2.0, rest=3.0, rest_F=2.0, full_B=2.0)
    loss.update(training)
    gates: dict[str, tr.Record] = {}

    for arm in tr.PROPOSALS:
        ok = loss[arm] <= loss["base"]
        gates[arm] = dict(ratio=True, model=True, loss=ok, accepted=ok)
        gates[arm]["rejected_by"] = None if ok else "loss"

    models = {k: dict(norm=1.0, model=0.0) for k in loss}
    record = dict(gates=gates, models=models, reads=[loss], scales=dict(shorter="full"))
    record["geometry"] = dict(correction_norms=dict(full=1.0, rest=2.0))
    return tr.Checkpoint(key, tr.Construction(record), batches)


def _cohort(rebuilt: bool) -> list[tr.Checkpoint]:
    """Keep the number of rescaled rejections fixed while changing which keys qualify."""
    training: list[tr.Loss] = [{}, {}, dict(rest_F=6.0), dict(rest=6.0)]
    training.extend([dict(full=7.0, rest=6.0), dict(full=3.0, rest=2.0)])

    if rebuilt:
        training[2], training[3] = {}, dict(full=7.0, rest=6.0)
        training[4]["rest_F"] = 6.0

    losses = [(1.0, 3.0, 4.0), (2.0, 5.0, 4.0 if rebuilt else 1.0)]
    losses += [(3.0, 2.0, 4.0)] * 2 + [(2.0, 3.0, 4.0), (1.0, 1.0, 3.0)]
    points = []

    for i, (full, rest, base) in enumerate(losses):
        loss = dict(full=full, rest=rest, base=base)
        batches = [loss] * 4
        if i == 0:
            batches[0] = dict(loss, base=0.5)

        points.append(_trial(("cell", i, 7), training[i], batches))
    return points


def test_original_subsets_preserve_independent_fallback_and_batch_means() -> None:
    """Count original wins, wins over both comparators and each applied outcome."""
    first = [(6, 3, 2, 3, 2, 1), (4, 2, 1, 3, 0, 1), (2, 2, 1, 2, 0, 0)]
    second = [(6, 3, 3, 2, 3, 1), (3, 2, 2, 2, 0, 1), (3, 2, 2, 2, 0, 1)]
    names = ("all", "gain", "accepted_gain")

    for rebuilt, expected in enumerate((first, second)):
        result = tr.original_comparisons(_cohort(bool(rebuilt)))
        for name, counts in zip(names, expected, strict=True):
            row = result[name]
            applied = row["applied"]

            after = (applied["full"], applied["unresolved"], applied["remainder"])
            assert (row["n"], row["wins"], row["both"], *after) == counts

        # In the second draw a proposal also beats the base while losing to the remainder.
        assert result["accepted_gain"]["every_batch_below_base"] == (0, 2)[rebuilt]


def test_shared_transfer_and_gate_events_use_the_same_keys() -> None:
    """Align gate and transfer events by checkpoint identity across draws."""
    p = {x.key: x for x in _cohort(False)}
    s = {x.key: x for x in reversed(_cohort(True))}
    result = tr.paired_events(p, s)
    assert result["accepted_gain_both"] == [("cell", 0, 7)]

    step = result["by_step"]["7"]
    expected = [k for k in p if k[1] not in (2, 4)]
    assert step["matched_remainder_accepted"] == expected
    assert step["rejected_full"] == [("cell", 4, 7)]

    s.pop(next(iter(s)))
    with pytest.raises(ValueError):
        tr.paired_events(p, s)


def test_transition_matrix_preserves_split_and_unresolved_outcomes() -> None:
    """Exercise every cell with asymmetric frequencies and two matched lengths."""
    labels = ("full", "remainder", "split", "unresolved")
    endpoints = [(3.0, 1.0), (1.0, 3.0), (3.0, 3.0), (2.0, 3.0)]
    losses = [dict(full=2.0, rest=2.0, rest_F=f, full_B=h) for f, h in endpoints]
    group = []

    for i, a in enumerate(losses):
        for j, b in enumerate(losses):
            for k in range(i + 2 * j + 1):
                group.append(_trial((f"cell-{j}", i, k), a, [b] * 4))

    result = tr.transitions(group)
    for i, source in enumerate(labels):
        for j, target in enumerate(labels):
            assert result["counts"][source][target] == i + 2 * j + 1
    assert result["runs_switched"] == 1


def test_choice_summary_counts_each_unresolved_fold_once() -> None:
    """Count a fold once if any of A, the selection batch or its complement is tied."""
    cases = [(1, 0.0, [0.0, 1.0, 1.0, -1.0]), (2, 1.0, [0.0, 1.0, 1.0, -1.0])]
    cases.extend([(2, -1.0, [2.0] * 4), (2, -1.0, [1.0] * 4)])
    group = []

    excess = []
    versus_base = []

    for i, (seed, a, gaps) in enumerate(cases):
        training = dict(full=2.0 + a)
        batches = [dict(full=2.0 + gap, rest_F=2.0, base=2.5) for gap in gaps]
        group.append(_trial(("cell", seed, i), training, batches))

        for j, selected in enumerate(gaps):
            held = np.delete(gaps, j).mean()
            best = min(held, 0.0)
            separate = held if selected <= 0 else 0.0

            choices = (held if a <= 0 else 0.0, held, separate)
            excess.append(np.array(choices) - best)
            versus_base.append(separate - 0.5)

    result = tr.choice_summary(group)
    assert result["selections_with_an_unresolved_pair"] == 4 + 3
    assert result["selections"] == len(excess)
    assert result["runs_improved"] == 1

    rules = ("construction", "full", "separate")
    for rule, values in zip(rules, np.array(excess).T, strict=True):
        assert result[rule] == pytest.approx(values.mean())
        assert result["matches"][rule] == np.count_nonzero(values <= tr.EPS)
    assert result["accepted_minus_base"] == pytest.approx(np.mean(versus_base))


def test_action_error_retains_unresolved_native_preferences() -> None:
    """Report median action error as a fraction of the full Hessian action."""
    states: tr.States = {}

    for i, delta in enumerate((-tr.EPS, tr.EPS, 1.0)):
        loss = dict(full=max(delta, 0.0), rest=max(-delta, 0.0))
        geometry = dict(hd_norm=4.0, residual_norms=dict(off=float(i + 1)))
        states["cell", i, 7] = dict(a=dict(reads=[loss], geometry=geometry))

    errors = pilot_comparison.action_errors(states)
    assert errors["unresolved"] == dict(count=2, median=0.375)
    assert errors["full"] == dict(count=0, median=None)
    assert errors["rest"] == dict(count=1, median=0.75)
