"""Check paired preferences before acceptance, at each proposal's own radius."""

import re
from itertools import product
from math import inf, nextafter

import pytest

from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.analysis import directions as study
from off_block_hessian.analysis import transfer as tr
from off_block_hessian.analysis import transfer_mass as mass
from off_block_hessian.experiments.config import DIRECTION_PROFILES, ORIGINAL_DIRECTION


def proposal(shorter, *, accepted=False):
    """Build A losses, models and gates for a selected radius ordering."""
    loss = dict(full=1.0, rest_F=1.5, full_B=2.0, rest=0.5, ctrl_U=3.0)

    models = {
        k: dict(norm=1.0, model=m, undamped=m - 0.5)
        for k, m in dict(full=0.0, rest_F=1.0, full_B=0.1, rest=0.6).items()
    }

    geometry = {"selected_pairs": [["stem", "head"]]}
    gates = {k: dict(accepted=accepted) for k in models}
    state = dict(models=models, reads=[loss], geometry=geometry)
    return dict(state, scales=dict(shorter=shorter), gates=gates)


def test_own_radii_and_no_gate_filter():
    """Compare losses at each draw’s own matched radius regardless of acceptance."""
    primary, mass = proposal("rest"), proposal("full", accepted=True)
    p, m = pairs.endpoint(primary), pairs.endpoint(mass)
    assert p["event"] and not p["AA_r"]
    assert not m["event"] and m["AA_r"]

    a, b = primary["reads"][0], mass["reads"][0]
    assert p["A_r"] == a["full_B"] - a["rest"]
    assert m["A_r"] == b["full"] - b["rest_F"]
    assert not any(k.startswith("B_") for row in (p, m) for k in row)


def test_no_vote_for_ties_or_reverse():
    """Require a strict model win for full and a resolved loss win for rest."""
    a = proposal("rest")
    a["reads"][0].update(full_B=study.BAND, rest=0.0)
    assert not pairs.endpoint(a)["event"]
    a["reads"][0]["full_B"] = 0.01

    a["models"]["rest"] = a["models"]["full_B"].copy()
    assert not pairs.endpoint(a)["event"]
    a["models"]["rest"] = dict(norm=1.0, model=0.0, undamped=-0.5)
    a["reads"][0].update(rest=0.2)
    assert pairs.endpoint(a)["reverse"] and not pairs.endpoint(a)["event"]


def test_count_discordant_keys_even_when_totals_agree():
    """Count paired gains and losses even if their totals cancel."""
    flags = (True, False)
    events = list(product(flags, flags))
    result = pairs.transitions(events)

    assert result["n"] == len(events)
    assert result["P"] == result["M"] == sum(p for p, _ in events)
    assert result["both"] == result["neither"] == result["lost"] == result["new"] == 1
    assert result["agree"] == sum(p == m for p, m in events)

    with pytest.raises(ValueError):
        pairs.transitions([(True, None)])


def test_exclude_reference_and_smoke():
    """Include every study checkpoint once, excluding the reference and smoke run."""
    cells = set(DIRECTION_PROFILES) - {ORIGINAL_DIRECTION.name}
    expected = set(product(cells, study.SEEDS, study.STEPS))
    assert set(pairs.keys()) == expected
    assert len(pairs.keys()) == len(expected)


def _blocks(eligible):
    """Use unit diagonal norms and tie the weak pairs exactly at the threshold."""
    scores: list[study.Row] = []
    weights: list[study.Row] = []

    for i, pair in enumerate(pairs.PAIRS):
        value = 0.5 if i < eligible else 0.1
        scores.append(dict(pair=list(pair), value=value))
        weights.append(dict(pair=list(pair), value=value**2))

    total = 2 * sum(item["value"] for item in weights)
    diagonal = dict.fromkeys(pairs.GROUPS, 1.0)
    phi, sep = total / (len(diagonal) + total), 1 - 1 / len(diagonal)

    geometry: study.Row = dict(coupling=scores, diag_frob=diagonal, offdiag_sq=weights)
    geometry.update(phi=phi, phi_sep=sep, margin=sep - phi)
    geometry["residual_norms"] = dict(full=2.0, off=1.0, rest=1.0)
    geometry["correction_norms"] = dict(full=1.0, rest=1.0)
    return geometry


def _construction(key, rule, eligible):
    """Produce a paired receipt with known gates and a two-dimensional signed form."""
    cell, seed, step = key
    geometry = _blocks(eligible)
    count = min(3, eligible) if rule == "coupling" else 3
    selected = [list(pair) for pair in pairs.PAIRS[:count]]

    streams = dict(coupling=100_003 + seed, basis=200_003 + seed)
    budget = dict(masked_and_base=7, models=len(study.GATED), reduced=2)
    budget["power_and_basis"] = count * (2 * 8 + 1) * 4
    budget["block_probes"] = 10 * (len(pairs.GROUPS) + len(pairs.PAIRS))

    geometry.update(pair_rule=rule, drawset="primary", seeds=streams, hvp=budget)
    geometry.update(selected_pairs=selected, split_checks={"passed": True})
    geometry["replay_checks"] = {k: dict(passed=True) for k in ("loss", "gradient")}
    geometry["coverage"] = dict(numerator=0.25, denominator=1.0, resolution_norm=0.01)

    loss = dict.fromkeys(study.MEASURES, 1.0)
    loss.update(theta=0.0, base=0.0, full=2.0)
    base = dict(norm=1.0, correction=0.0, model=0.0, undamped=-0.5)
    models = {k: dict(base, correction=1.0) for k in study.GATED}
    models["full"].update(model=-0.25, undamped=-0.75)

    gate = dict(ratio=True, model=True, loss=False, accepted=False, rejected_by="loss")
    control = dict.fromkeys((*study.ERRORS, "gram_after", "realised_relerr"), 0.0)
    control.update(rank=2, min_eig=1.0, max_eig=2.0)
    record = dict(seed=seed, step=step, phase="A", qc="PASS", cell=cell)

    record.update(capture_sha256=pairs.label(*key), state_and_rng_unchanged=True)
    record.update(geometry=geometry, control=control, reads=[loss], spectrum=[-1, 1])
    record.update(scales=dict(shorter="full", rest_F=1.0, full_B=1.0))
    return dict(record, models=dict(models, base=base), gates=dict.fromkeys(study.GATED, gate))


def synthetic_pair(key, eligible=3):
    """Link two A receipts through their common checkpoint and primary observation."""
    p = _construction(key, "coupling", eligible)
    m = _construction(key, "mass", eligible)
    ref = dict(A=p, A_sha256="primary-" + pairs.label(*key), capture_sha256=p["capture_sha256"])
    return ref, dict(m, P_sha256=ref["A_sha256"])


@pytest.mark.parametrize("eligible", [1, 2, 3, 5])
def test_probe_budget_tracks_eligible_pairs_only_in_primary(eligible):
    """The primary selection costs one basis per retained pair; mass always takes three."""
    key = "example", 4, 7
    ref, m = synthetic_pair(key, eligible)
    pairs.validate_pair(*key, ref, m)

    p = ref["A"]["geometry"]
    p["hvp"]["power_and_basis"] += (2 * 8 + 1) * 4
    with pytest.raises(ValueError):
        pairs.validate_pair(*key, ref, m)

    ref, m = synthetic_pair(key, eligible)
    m["geometry"]["selected_pairs"].pop()
    m["geometry"]["hvp"]["power_and_basis"] -= (2 * 8 + 1) * 4
    with pytest.raises(ValueError):
        pairs.validate_pair(*key, ref, m)


@pytest.mark.parametrize("field", ["theta", "base"])
def test_shared_loss_tolerance_is_inclusive_in_both_analyses(field):
    """Accept shared-loss drift through 1e-4 and reject the next larger float."""
    key = "example", 1, 2
    ref, m = synthetic_pair(key)
    loss = m["reads"][0]

    for delta in (1e-6, 1e-4):
        loss[field] = delta
        pairs.validate_pair(*key, ref, m)
        mass._check_pair(ref["A"], m, ref)

    loss[field] = nextafter(1e-4, inf)
    with pytest.raises(ValueError):
        pairs.validate_pair(*key, ref, m)
    with pytest.raises(ValueError):
        mass._check_pair(ref["A"], m, ref)


def test_reversal_requires_two_strict_resolved_signs():
    """Count both orders of opposite signs strictly outside the resolution band."""
    win = nextafter(tr.EPS, inf)
    values = (-win, -tr.EPS, 0.0, tr.EPS, win)
    rows = [dict(P=dict(proposed=p), M=dict(proposed=m)) for p, m in product(values, repeat=2)]

    selected = mass.reversals(rows)
    flips = [(r["P"]["proposed"], r["M"]["proposed"]) for r in selected]
    assert flips == [(-win, win), (win, -win)]


def test_capture_bounds_join_shuffled_keys_and_include_both_edges():
    """Compare a one-column projection with closed Gram bounds at its own checkpoint."""
    systems = [(1, 0.25), (2, 1), (1, 0.375), (2, 0.5), (1, 0.5)]
    expected = ["increased", "decreased", "overlap", "overlap", "overlap"]
    primary, alternative, reduced, refs = {}, {}, {}, {}

    for i, (gram, dot) in enumerate(systems):
        key = "example", i, 3
        ref, m = synthetic_pair(key)
        a = tr.Construction(ref["A"])
        batches = [dict(a.loss, full=i + 1.0) for _ in tr.BATCHES]

        primary[key] = tr.Checkpoint(key, a, batches)
        refs[pairs.label(*key)] = ref
        reduced[key] = dict(G=[[gram]], projections=dict(off=[dot]))
        alternative[key] = m

    shuffled = dict(reversed(list(alternative.items())))
    rows = mass.observations((primary, primary), shuffled, reduced, refs)
    assert [r["capture"]["change"] for r in rows] == expected
    assert [r["P_on_B"] for r in rows] == list(range(len(systems)))

    for row, (gram, dot) in zip(rows, systems, strict=True):
        bounds = row["capture"]
        assert bounds["P"] == dot**2 / gram
        assert (bounds["lower"], bounds["upper"]) == (0.125, 0.25)
        assert "M_on_B" not in row


def test_displayed_capture_interval_rounds_outwards():
    """The printed percentages must enclose the unrounded interval tightly."""
    from off_block_hessian.reporting.tables.transfer import _reversal_line

    bounds = dict(P=0.2, lower=0.12348, upper=0.23452)
    changes = dict(full=0.1, rest=-0.1, off=0.0)
    row = dict(key=("example", 1, 2), changes=changes, capture=bounds)
    line = _reversal_line(dict(row, P=dict(proposed=-0.1), M=dict(proposed=0.1)))

    low, high = map(float, re.findall(r"\d+\.\d+", line)[-2:])
    assert 0 <= 100 * bounds["lower"] - low < 0.01
    assert 0 <= high - 100 * bounds["upper"] < 0.01


@pytest.mark.parametrize("denominator,resolution", [(1, 1), (0, 0), (1, -1), (inf, 1)])
def test_action_must_be_finite_and_above_resolution(denominator, resolution):
    """Require finite squared action and a norm above a non-negative resolution."""
    ref, m = synthetic_pair(("example", 1, 2))
    coverage = m["geometry"]["coverage"]

    coverage.update(denominator=denominator, resolution_norm=resolution)
    reduced = dict(G=[[1]], projections=dict(off=[0.5]))
    with pytest.raises(ValueError):
        mass._capture(ref["A"], m, reduced)


def test_mass_partner_cannot_be_a_transfer_measurement():
    """Require phase A for the mass partner even when the snapshot and shared losses match."""
    key = "example", 1, 2
    ref, m = synthetic_pair(key)
    m["phase"] = "B"

    with pytest.raises(ValueError):
        pairs.validate_pair(*key, ref, m)
    with pytest.raises(ValueError):
        mass._check_pair(ref["A"], m, ref)


def test_single_primary_pair_cannot_supply_more_than_ten_columns():
    """Reject more than ten columns for one pair, even with a matching product ledger."""
    key = "example", 2, 3
    ref, m = synthetic_pair(key, eligible=1)
    p = ref["A"]

    rank = 2 * (1 + 4) + 1
    p["spectrum"] = [1.0] * rank
    p["control"]["rank"] = rank
    p["geometry"]["hvp"]["reduced"] = rank

    with pytest.raises(ValueError):
        pairs.validate_pair(*key, ref, m)
