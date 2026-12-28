"""Compare corrected and uncorrected steps during optimiser training."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from off_block_hessian.analysis import bootstrap, profiles_training
from off_block_hessian.analysis.bootstrap import N_BOOT, RNG_SEED, seed_number
from off_block_hessian.analysis.correlation import spearman_coupling_eps
from off_block_hessian.experiments.provenance import data_keys
from off_block_hessian.records.article import Record

SAFEGUARD_TESTS = profiles_training.REJECTIONS


def _median(values: Sequence[float]) -> float:
    """Return NaN as the median for a seed with an empty set of eligible observations."""
    return float(np.median(values)) if len(values) else math.nan


def gamma_records(payload: Record) -> tuple[list[float], int]:
    """Return the fraction of the Newton model gap closed and the number excluded.

    At each refresh, gamma = (m_kfac - m_overlay) / (m_kfac - m_newton).
    Keep gaps above 1e-8 times max(1, |m_newton|). Use the truncated Newton solve
    as a reference and retain values above one: the correction can improve on it.
    """
    records = payload["model_decrease"]
    # A missing correction is a malformed record, even if its gap is unresolved.
    for record in records:
        if "m_overlay" not in record:
            raise KeyError("m_overlay")

    values = profiles_training._gamma(records)
    return values.tolist(), len(records) - len(values)


def gap_closed(method: Record, *, n_boot: int = N_BOOT, seed: int = RNG_SEED) -> Record:
    """Estimate the median over eligible refreshes, resampling within each seed."""
    per_seed = {}
    skipped = 0

    for name, run in bootstrap.sorted_seeds(method["seeds"]):
        per_seed[name], excluded = gamma_records(run)
        skipped += excluded

    strata = [np.asarray(g, dtype=float) for g in per_seed.values() if g]
    medians = {name: _median(g) for name, g in per_seed.items()}
    result: Record = dict(median=math.nan, ci_low=math.nan, ci_high=math.nan)
    result.update(per_seed_median=medians, n_records=0, n_skipped=skipped)
    result.update(frac_above_one=math.nan, n_boot=n_boot)

    if not strata:
        return result
    pooled = np.concatenate(strata)
    result.update(median=float(np.median(pooled)), n_records=int(pooled.size))
    result["frac_above_one"] = float(np.mean(pooled > 1.0))

    draws = bootstrap.stratified_medians(strata, n_boot, seed)
    result["ci_low"], result["ci_high"] = bootstrap.percentile_ci(draws)
    return result


def _share(count: int, total: int) -> float:
    """Distinguish a zero event rate from the absence of trials."""
    return count / total if total else math.nan


def _loss_falls(record: Record) -> bool:
    """Require two finite losses to establish a strict fall after the base step."""
    before, after = record.get("loss_theta"), record.get("loss_d0")
    if before is None or after is None:
        return False
    return math.isfinite(before) and math.isfinite(after) and after < before


def validity_share(method: Record) -> Record:
    """Count positive base-step model changes among finite predictions.

    A positive prediction means a predicted increase. Among those steps, list
    the ones lacking two finite losses that establish a strict minibatch decrease.
    """
    per_seed = {}
    positive = total = 0
    exceptions = []

    for name, run in bootstrap.sorted_seeds(method["seeds"]):
        observed = increases = 0

        for record in run["model_decrease"]:
            prediction = record.get("m_kfac")
            if prediction is None or not math.isfinite(prediction):
                continue

            observed += 1
            if prediction > 0.0:
                increases += 1
                if not _loss_falls(record):
                    exceptions.append((name, int(record.get("step", -1))))

        per_seed[name] = _share(increases, observed)
        positive += increases
        total += observed

    shares = dict(per_seed=per_seed, pooled=_share(positive, total))
    return dict(shares, n_records=total, loss_not_falling=exceptions)


def nonfinite_record_steps(method: Record) -> dict[str, list[int]]:
    """List steps with a recorded non-finite pre-step loss, omitting unaffected seeds."""
    steps = {}
    for name, run in bootstrap.sorted_seeds(method["seeds"]):
        bad = []

        for record in run["model_decrease"]:
            if "loss_theta" in record and not math.isfinite(
                float(record["loss_theta"])
            ):
                bad.append(int(record["step"]))

        if bad:
            steps[name] = bad
    return steps


def reject_breakdown(method: Record) -> Record:
    """Pool first rejections by test, using all proposals as the denominator.

    All rejections reduce acceptance; per-test counts include only attributed rejections.
    """
    proposed = rejected = 0
    by_test = dict.fromkeys(SAFEGUARD_TESTS, 0)

    for _, run in bootstrap.sorted_seeds(method["seeds"]):
        safeguard = run["safeguard"]
        proposed += int(safeguard["n_proposed"])
        rejected += int(safeguard["n_reject"])

        for test, count in safeguard.get("n_reject_by", {}).items():
            by_test[test] = by_test.get(test, 0) + int(count)

    accepted = proposed - rejected
    result: Record = dict(n_proposed=proposed, n_accepted=accepted, n_reject=rejected)
    result.update(n_reject_by=by_test, accept_share=_share(accepted, proposed))
    result["reject_share_by"] = {k: _share(n, proposed) for k, n in by_test.items()}
    return result


def negative_curvature_share(method: Record) -> Record:
    """Pool truncated-CG stops on non-positive curvature across all logged solves.

    The recorded condition is pᵀAp ≤ 0, including zero curvature. Both counts
    come from runs that logged Newton solves.
    """
    solves = stops = 0

    for _, run in bootstrap.sorted_seeds(method["seeds"]):
        block = run.get("newton_cg") or {}
        solves += int(block.get("n_solves", 0))
        stops += int(block.get("n_negative_curvature", 0))

    return dict(
        n_solves=solves, n_negative_curvature=stops, share=_share(stops, solves)
    )


@dataclass(frozen=True)
class Payoff:
    """Methods, decision thresholds and resampling settings for the training test."""

    base: str = "kfac"
    overlay: str = "kfac+overlay"
    other_arms: tuple[str, ...] = ("ekfac+overlay",)

    min_gamma: float = 0.2
    acc_tolerance: float = 0.005
    max_p: float = 0.01

    n_boot: int = N_BOOT
    seed: int = RNG_SEED


def _epochs(payload: Record) -> float:
    """Assign infinite time to runs that finish short of their target."""
    value = payload["epochs_to_target"]
    return math.inf if value is None else float(value)


def _paired_training(study: Record, criterion: Payoff) -> Record:
    """Compare final accuracy and median time to target on the common seeds."""
    base, overlay = criterion.base, criterion.overlay
    left, right = study[base]["seeds"], study[overlay]["seeds"]
    common = sorted(left.keys() & right.keys(), key=seed_number)

    times = {base: _median([_epochs(left[s]) for s in common])}
    times[overlay] = _median([_epochs(right[s]) for s in common])
    delta = {s: right[s]["final_acc"] - left[s]["final_acc"] for s in common}
    worst = min(delta.values()) if delta else math.nan

    result = dict(epochs_to_target_median=times, final_acc_delta=delta)
    return dict(result, min_final_acc_delta=worst, n_seeds=len(common))


def _payoff_checks(result: Record, criterion: Payoff) -> dict[str, bool]:
    """Apply the four joint criteria to the primary correction only."""
    gap, rho = result["gap_closed"], result["spearman"]
    paired = bool(result["n_seeds"])
    times = result["epochs_to_target_median"]

    no_delay = paired and times[criterion.overlay] <= times[criterion.base]
    no_regression = paired and result["min_final_acc_delta"] >= -criterion.acc_tolerance

    checks = dict(gap_closed=gap["median"] >= criterion.min_gamma and gap["ci_low"] > 0)
    checks.update(epochs_to_target=no_delay, final_acc=no_regression)
    checks["spearman"] = rho["rho"] > 0.0 and rho["p"] < criterion.max_p
    return checks


_DEFAULT_PAYOFF = Payoff()


def training_payoff(study: Record, criterion: Payoff = _DEFAULT_PAYOFF) -> Record:
    """Test model-gap closure, speed, final accuracy and positive rank association.

    Gap closure needs a positive lower bound as well as a large enough median.
    Final accuracy may fall by at most the tolerance on each paired seed. Ranks
    for the other arms are descriptive only.
    """
    base, overlay = criterion.base, criterion.overlay
    missing = [method for method in (base, overlay) if method not in study]
    result: Record = {"pass": False, "missing": missing, "checks": {}}

    result.update(gap_closed=None, spearman=None, spearman_by_arm={})
    result.update(epochs_to_target_median={}, final_acc_delta={})
    result.update(min_final_acc_delta=math.nan, n_seeds=0)
    if missing:
        return result

    n_boot, seed = criterion.n_boot, criterion.seed
    result["gap_closed"] = gap_closed(study[overlay], n_boot=n_boot, seed=seed)
    arms = [overlay, *(m for m in criterion.other_arms if m != overlay and m in study)]

    correlations = {
        arm: spearman_coupling_eps(study[arm], n_boot=n_boot, seed=seed) for arm in arms
    }
    result.update(spearman=correlations[overlay], spearman_by_arm=correlations)

    result.update(_paired_training(study, criterion))
    result["checks"] = _payoff_checks(result, criterion)
    result["pass"] = all(result["checks"].values())
    return result


@dataclass(frozen=True)
class RefreshStability:
    """EKFAC methods and the strict upper bound on their failed refresh rate."""

    methods: Sequence[str] | None = None
    refresh_period: int = 10
    max_failed_ratio: float = 0.05


def _refresh_failures(run: Record, period: int) -> Record:
    """Infer refreshes from the step count and check validation losses for NaNs."""
    refreshes = run["n_steps"] / period
    failed = run["safeguard"]["n_refresh_failed"]
    ratio = failed / refreshes if refreshes > 0 else math.nan
    nan_loss = any(math.isnan(v) for v in run["val_loss"])

    return dict(failed_ratio=ratio, n_refresh_failed=failed, nan_in_val_loss=nan_loss)


_DEFAULT_STABILITY = RefreshStability()


def refresh_stability(
    study: Record, criterion: RefreshStability = _DEFAULT_STABILITY
) -> Record:
    """Require sub-threshold EKFAC failure rates and validation losses free of NaNs."""

    methods = criterion.methods
    if methods is None:
        methods = [m for m in data_keys(study) if m.startswith("ekfac")]

    missing = [m for m in methods if m not in study] if methods else ["ekfac"]
    result: Record = {"pass": False, "missing": missing, "methods": {}}
    result.update(max_failed_ratio=math.nan, any_nan_val_loss=False)
    result["refresh_period"] = criterion.refresh_period

    if missing:
        return result

    ratios = []
    any_nan = False
    for method in methods:
        failures: Record = {}
        result["methods"][method] = failures

        for name, run in bootstrap.sorted_seeds(study[method]["seeds"]):
            row = _refresh_failures(run, criterion.refresh_period)
            failures[name] = row
            ratios.append(row["failed_ratio"])
            any_nan = any_nan or row["nan_in_val_loss"]

    worst = max(ratios) if ratios else math.nan
    result.update(max_failed_ratio=worst, any_nan_val_loss=any_nan)
    result["pass"] = worst < criterion.max_failed_ratio and not any_nan
    return result


def damping_screen(positive_fraction: float, ratios: Sequence[float]) -> bool:
    """Apply the preliminary model check to the recorded reduction ratios.

    A ratio compares the actual loss decrease with the predicted decrease.
    A trial that fails the sign screen can be rejected before inspecting its ratios.
    """
    if not 0 <= positive_fraction <= 1:
        raise ValueError("Invalid fraction of positive base model scores")
    if positive_fraction > 0.2:
        return False

    if not len(ratios) or not all(math.isfinite(x) for x in ratios):
        raise ValueError("Finite reduction ratios are required after the sign check")
    return all(0.25 <= x <= 4 for x in ratios)
