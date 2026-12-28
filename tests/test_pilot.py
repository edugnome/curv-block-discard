"""Check component contrasts, fallback and projection resolution on small examples."""

import numpy as np
import pytest

from off_block_hessian.analysis import pilot, pilot_replay
from off_block_hessian.analysis.pilot_ablation import Ablation
from off_block_hessian.analysis.pilot_comparison import counts, projected_fraction
from off_block_hessian.records.article import Record


def test_interaction_removes_both_isolated_effects() -> None:
    """For a quadratic, the interaction is precisely the mixed term."""

    def loss(x: float, y: float) -> float:
        """Measure the change from the origin."""
        return x**2 + y**2 - 3 * x * y

    x, y = 0.5, 0.75
    effects = pilot.Effects(loss(x, y), loss(x, 0), loss(0, y))
    assert effects.interaction == pytest.approx(-3 * x * y)
    assert "only_full" in effects.events(0)

    tied = pilot.Effects(-x, x, 0)
    assert "sign_change" not in tied.events(x)
    assert "only_full" not in tied.events(0)
    assert "only_full_weak" in tied.events(0)


def test_fallback_is_not_a_tolerance_test() -> None:
    """An arbitrarily small model increase rejects an improving candidate."""
    base, first, second = 2.0, 1.0, 1.5
    full = pilot.gates(2.0, 1.0, 1e-12, 0.0, first, base)
    rest = pilot.gates(2.0, 1.0, 0.0, 0.0, second, base)
    result = pilot.contrast(first - base, second - base, full["accepted"], rest["accepted"])

    assert result.raw < 0 < result.applied
    assert result.applied == pytest.approx(base - second)


def test_projection_and_unresolved_estimate() -> None:
    """A non-orthonormal basis still allows a Gram-corrected projection."""

    basis = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    action = np.array([0.0, 2.0, 3.0])
    gram, s = basis.T @ basis, basis.T @ action
    energy = float(action @ action)

    exact = projected_fraction(gram, s, energy)
    assert exact == pytest.approx(sum(action[:2] ** 2) / energy)
    assert pilot.action_fraction(s @ s, energy, 0.0, np.max(abs(gram - np.eye(2)))) is None

    assert pilot.action_fraction(0.0, energy, 0.0, 0.0) == 0.0
    assert pilot.action_fraction(0.0, energy, energy**0.5, 0.0) is None
    assert pilot.action_fraction(2 * energy, energy, 0.0, 0.0) is None


def test_refresh_uses_the_grid_minimum_and_each_network_base() -> None:
    """The refreshed direction may win at matched length but lose to a grid point."""
    losses = {"original": 4, "gradient_refresh": 3, "curvature_refresh": 5}
    losses.update(both_refresh=4, start=5, middle=2)
    candidates = {k: {"loss_d0": 5, "loss": v} for k, v in losses.items()}

    comparison = {"predicted_endpoint_slope": 1, "endpoint_slope": -2}
    controls = [{"candidate": name} for name in ("start", "middle", "original")]
    native = dict(candidates=candidates, scale_control=controls, comparison=comparison)
    fixed = {"relu": {"loss_d0": 6, "loss": 8}, "pool": candidates["original"]}

    result = pilot.refresh(native, fixed, matched_original=4.5, matched_refresh=3)
    assert result.matched < 0 < result.grid
    assert result.predicted > 0 > result.actual
    assert result.relu_gain == result.gain + result.base_shift - result.full_shift
    assert result.relu_gain < 0 < result.gain


def test_shared_effects_require_the_same_checkpoint() -> None:
    """Counts can agree across draws even when their affected checkpoints are disjoint."""
    first, second = ("small", 1, 0), ("wide", 1, 0)
    gain = {"a": {"reads": [dict(base=1, full=0, rest=1, off=2)]}}
    tie = {"a": {"reads": [dict(base=1, full=1, rest=1, off=1)]}}

    primary = {first: gain, second: tie}
    rebuilt = {second: gain, first: tie}
    totals = counts({}, {"P": primary, "S": rebuilt})
    assert totals["P"]["sign_change"] == totals["S"]["sign_change"] > 0
    assert not totals["both"]["sign_change"]


def test_endpoint_sign_is_recomputed_before_display() -> None:
    """A changed slope invalidates an otherwise matching exported row."""
    from off_block_hessian.records.verification import verify_slope

    slopes = dict(predicted_endpoint_slope=-1.25, endpoint_slope=0.25)
    display = dict(predicted_sign=-1, AD_positive="True")
    verify_slope(slopes, display)

    slopes["endpoint_slope"] *= -1
    with pytest.raises(ValueError):
        verify_slope(slopes, display)


def _original_draw(draw: str, gain: float, screened: bool) -> tuple[Ablation, Record]:
    """Construct an isolated harm and a possibly much smaller applied gain."""
    harm = 2.0**-16
    changes = {"full": -gain, "rest": 0.0, "off": harm}

    unit = {
        arm: dict(loss=2 + x, loss_d0=2, gates={"accepted": x <= 0})
        for arm, x in changes.items()
    }

    matched = {("full", "rest"): {arm: unit[arm] for arm in ("full", "rest")}}
    status = "resolved" if screened else "nonorthogonal_basis"
    basis = {"native_screen": {"status": status}}
    study = Ablation({1.0: unit}, matched, {}, basis, 0.5 if screened else None, 0.0)

    saved = dict(seed=7, step=4, draw=draw, screen=str(screened), five=str(gain > 0))
    saved.update(off=harm, applied=-gain, raw=-gain, at_smaller_norm=-gain)
    saved.update(unit_gate="AA", matched_gate="AA")
    return study, saved


def _repeated_pairs() -> pilot_replay.Conditions:
    """Reverse the native applied contrast within tolerance; reject both S64 arms."""
    tiny = 2.0**-16
    pairs: pilot_replay.Conditions = {}
    targets = {"full": 1.0, "rest": 2.0, "off": 1.0}
    radii = dict(half_lower=0.5, lower=1.0, middle=1.5, upper=2.0)

    for version in pilot_replay.MAPS:
        changes = {"full": 0.0, "rest": -tiny, "off": tiny if version == "F32" else -tiny}
        for label in ("unit", *pilot_replay.RADII, *pilot_replay.FIXED):
            group = pairs[version, label] = {}

            for arm in targets if label == "unit" else ("full", "rest"):
                radius = radii.get(label.removeprefix("original_"), targets[arm])
                delta = changes[arm]
                accepted = version != "S64" and delta <= 0

                group[arm] = dict(
                    base_loss=2.0, loss=2 + delta, delta=delta, gates={"accepted": accepted},
                    target=radius, scale=radius / targets[arm],
                )

    return pairs


def test_original_subsets_do_not_follow_the_replayed_signs() -> None:
    """Selection uses strict original signs; the ranking uses the descriptive band."""
    gain = 2.0**-16
    first, a = _original_draw("primary", gain, False)
    second, b = _original_draw("sensitivity", 0, True)
    draws = {pilot.case(a): first, pilot.case(b): second}

    groups = {key: _repeated_pairs() for key in draws}
    result = pilot_replay.paired_summary(draws, groups, [b, a])
    selected = result["selected_comparisons"]
    assert {row["radius"] for row in selected} == {"unit", *pilot_replay.RADII}
    assert all(row["draw"] == a["draw"] and row["version"] == "F32" for row in selected)

    assert all(row["off_alone"] > 0 and row["applied"] == gain for row in selected)
    totals = result["tallies"]
    assert totals["off_harm/Q64/unit/after"] == {"unresolved": 2}
    assert totals["screen_harm/Q64/unit/after"] == {"unresolved": 1}
    assert totals["five/Q64/unit/after"] == {"unresolved": 1}


def test_map_changes_distinguish_fallback_from_a_tie() -> None:
    """Compare S64 and Q64 at the same key even when both contrasts are tiny."""
    draw, saved = _original_draw("primary", 2.0**-16, True)
    key, pairs = pilot.case(saved), _repeated_pairs()
    rest = pairs["Q64", "original_half_lower"]["rest"]
    rest.update(loss=rest["loss"] - 0.5, delta=rest["delta"] - 0.5)

    result = pilot_replay.paired_summary({key: draw}, {key: pairs}, [saved])
    totals = result["tallies"]
    assert totals["screen_five/S64/unit/after"] == {"fallback": 1}
    assert totals["screen_five/Q64/unit/after"] == {"unresolved": 1}
    assert totals["screen/Q64/original_half_lower/raw"] == {"rest": 1}

    changes = {
        row["radius"]: set(row["changes"]) for row in result["changes"]
        if row["reference"] == "S64" and row["alternative"] == "Q64"
    }
    assert changes["unit"] == {"after", "gate"}

    assert changes["original_half_lower"] == {"winner", "after", "gate"}
    sensitivity = result["S64_vs_Q64"]
    assert sensitivity["fixed"]["max_contrast_change"] == pytest.approx(0.5)
    assert sensitivity["recomputed"]["max_contrast_change"] == 0

    assert sensitivity["unit"]["rank_changes"] == 0
    assert sensitivity["unit"]["applied_changes"] == sensitivity["unit"]["decision_changes"] == 1


@pytest.mark.parametrize("field", ["screen", "five", "applied", "off"])
def test_replay_rejects_changed_original_selection(field: str) -> None:
    """The saved subgroup must still agree with its initial measurements."""
    draw, saved = _original_draw("primary", 2.0**-16, True)
    saved[field] = "False" if field in ("screen", "five") else 0.0
    key = pilot.case(saved)

    with pytest.raises(ValueError):
        pilot_replay.paired_summary({key: draw}, {key: _repeated_pairs()}, [saved])
