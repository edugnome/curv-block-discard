"""Retrospective scalar contrasts from recorded candidate losses only."""

import math

import pytest

from off_block_hessian.analysis.residual_ablation import (
    contrast_values,
    summarise_contrasts,
)


def candidate(loss, baseline=10.0, repeats=None, baselines=None):
    """Build one raw measurement and its repeated loss evaluations."""
    return {
        "raw_status": "finite",

        "loss": loss,
        "loss_d0": baseline,
        "loss_repeats": repeats or [loss] * 3,
        "loss_d0_repeats": baselines or [baseline] * 3,
    }


def test_additive_quadratic_and_strict_signs():
    # L(d)=10+d^2, off=1, rest=2, full=3: J=2*1*2.
    """A quadratic has a cross-term, whereas an additive loss has none."""
    result = contrast_values(
        {"off": candidate(11), "rest": candidate(14), "full": candidate(19)}
    )

    assert (result["x"], result["y"], result["j"]) == (1, 5, 4)
    additive = contrast_values(
        {"off": candidate(11), "rest": candidate(12), "full": candidate(13)}
    )

    assert (additive["x"], additive["y"], additive["j"]) == (1, 1, 0)
    reversal = contrast_values(
        {"off": candidate(11), "rest": candidate(12), "full": candidate(9)}
    )
    assert reversal["x"] > 0 and reversal["y"] < 0 and reversal["j"] < 0


def test_repeat_envelopes_keep_shared_baseline_coefficient():
    """The common baseline enters the interaction envelope only once."""
    b = [10, 11, 12]
    result = contrast_values(
        {
            "off": candidate(14, 10, [14, 15, 16], b),

            "rest": candidate(20, 10, [20, 22, 24], b),
            "full": candidate(25, 10, [25, 27, 29], b),
        }
    )
    assert result["envelopes"] == {"x": [2, 6], "y": [1, 9], "j": [-5, 7]}


def test_zero_alpha_is_not_forced_to_zero():
    """Retain small measured differences even at zero scale."""
    result = contrast_values(
        {"off": candidate(10.01), "rest": candidate(10.02), "full": candidate(10.03)}
    )
    assert result["x"] != 0 and result["y"] != 0


def test_unequal_baseline_and_nonfinite_are_not_silently_cancelled():
    """Reject incompatible baselines and non-finite raw losses."""
    with pytest.raises(ValueError):
        contrast_values(
            {"off": candidate(11, 9), "rest": candidate(12), "full": candidate(13)}
        )

    with pytest.raises(ValueError):
        contrast_values(
            {"off": candidate(math.nan), "rest": candidate(12), "full": candidate(13)}
        )


def test_unavailable_is_not_a_zero_and_matching_has_no_j():
    """Keep failed measurements unavailable and report only the two-arm matched contrast."""
    failed = candidate(11)
    failed["raw_status"] = "technical_failure"

    result = contrast_values(
        {"off": failed, "rest": candidate(12), "full": candidate(13)}
    )

    assert result["status"] == "technical_unavailable" and result["x"] is None
    matched = contrast_values(
        {"rest": candidate(12), "full": candidate(11)}, matched=True
    )
    assert matched["y"] == -1 and "j" not in matched and "x" not in matched


def test_repeat_baseline_disagreement_nonfinite_and_missing_are_distinct():
    """Reject inconsistent repeats but mark a missing arm as unavailable."""
    valid = {"off": candidate(11), "rest": candidate(12), "full": candidate(13)}
    valid["off"]["loss_d0_repeats"] = [10, 10, 10.1]

    with pytest.raises(ValueError):
        contrast_values(valid)
    valid["off"]["loss_d0_repeats"] = [10, 10, 10]
    valid["off"]["loss_repeats"] = [11, math.inf, 11]

    with pytest.raises(ValueError):
        contrast_values(valid)
    del valid["off"]
    assert contrast_values(valid)["status"] == "technical_unavailable"


def _contrast_pair(seed, step, *, full, off, rest, matched, draw="primary"):
    """Describe one unit-scale loss triple and its matched full-minus-rest loss."""
    state = dict(seed=seed, step=step, drawset=draw)
    unit = dict(state, type="scale", alpha=1, delta_full=full, delta_rest=rest)

    if off is None:
        unit.update(status="technical_unavailable", x=None, y=None, j=None)
    else:
        unit.update(status="finite", x=off, y=full - rest, j=full - off - rest)

    status = "technical_unavailable" if matched is None else "finite"
    control = dict(state, type="matched_full_rest", status=status, y=matched)
    return unit, control


def test_unit_preferences_follow_seed_step_and_draw():
    """Only a strict unit-scale preference contributes a matched outcome."""
    pairs = [
        _contrast_pair(42, 20, full=1, off=1, rest=2, matched=1),
        _contrast_pair(42, 60, full=2, off=-2, rest=3, matched=-1),
        _contrast_pair(42, 200, full=-1, off=None, rest=1, matched=1),

        _contrast_pair(43, 20, full=-1, off=1, rest=2, matched=None),
        _contrast_pair(43, 60, full=-2, off=-3, rest=1, matched=0),
        _contrast_pair(43, 200, full=0, off=2, rest=-1, matched=-1),
        _contrast_pair(44, 20, full=0, off=0, rest=0, matched=None),

        _contrast_pair(42, 20, full=-2, off=-1, rest=0, matched=0, draw="sensitivity"),
    ]
    units, controls = zip(*pairs, strict=True)
    half_scale = dict(units[0], alpha=0.5)
    summary = summarise_contrasts([*units, half_scale, *reversed(controls)])

    primary = summary["primary"]
    first, second = primary["42"], primary["43"]
    assert first["total"] == 3 and first["unavailable"] == 1
    assert first["full_over_rest"] == first["preference_full_harm"] == 2
    assert first["matched_reversal"] == first["matched_persists"] == 1

    assert second["total"] == 3 and second["unavailable"] == 0
    assert second["matched_tie"] == second["matched_unavailable"] == 1
    assert second["full_over_rest"] == second["full_improves"] == 2
    assert primary["44"]["full_over_rest"] == 0

    assert primary["all_states"] == dict(
        total=7, unavailable=1, off_harm=3, rest_harm=4, full_harm=2,
        full_improves=2, full_over_rest=4, preference_full_harm=2,
        off_harm_full_over_rest=2, both_harm_full_improves=1, j_negative=3,

        matched_reversal=1, matched_persists=1, matched_tie=1, matched_unavailable=1,
    )
    sensitivity = summary["sensitivity"]
    assert sensitivity["42"] == sensitivity["all_states"]
    assert sensitivity["42"]["total"] == sensitivity["42"]["matched_tie"] == 1


@pytest.mark.parametrize("duplicate", [0, 1], ids=["unit", "matched"])
def test_duplicate_contrasts_cannot_reweight_a_state(duplicate):
    """Reject duplicate measurements so each state contributes each contrast once."""
    rows = _contrast_pair(42, 20, full=-1, off=1, rest=2, matched=1)
    with pytest.raises(ValueError):
        summarise_contrasts([*rows, rows[duplicate].copy()])
