"""Summarise training costs, correction decisions and model changes at refreshes."""

import math
from collections import Counter
from statistics import mean, median, pstdev

import numpy as np

from off_block_hessian.analysis.profiles_coupling import associations, pooled_action
from off_block_hessian.records.article import Record

CORRECTED = ("kfac+overlay", "ekfac+overlay")
COMPARISON = ("kfac", CORRECTED[0], "ekfac", CORRECTED[1])
METHODS = ("sgd", "adam", *COMPARISON, "newton_cg")
REJECTIONS = ("ratio", "model", "loss")


def training_cost(seeds: Record) -> Record:
    """Average per-run step costs; pool CG iterations and stop counts separately."""
    runs = seeds.values()
    accuracy = [100 * run["val_acc"][-1] for run in runs]
    result = dict(accuracy=mean(accuracy), sd=pstdev(accuracy))

    fields = dict(seconds="wall_sec_per_epoch", hvp_per_step="hvp_per_epoch")
    for name, field in fields.items():
        result[name] = mean(sum(run[field]) / run["n_steps"] for run in runs)

    # The Newton trajectory logs iterations only at diagnostics, but counts every solve.
    iterations = [r["n_hvp_newton"] for run in runs for r in run["model_decrease"]]
    solvers = [run["newton_cg"] for run in runs if "newton_cg" in run]
    solves = sum(block["n_solves"] for block in solvers)
    stops = sum(block["n_negative_curvature"] for block in solvers)

    cost = mean(iterations) if iterations else None
    rate = stops / solves if solves else None
    return dict(result, hvp_per_solve=cost, stop_rate=rate)


def _decisions(seeds: Record) -> Record:
    """Separate first failures at all updates from acceptance at refreshes only."""
    rejected: Counter[str] = Counter()
    proposed = refreshes = accepted = early = 0

    for run in seeds.values():
        counts = run["safeguard"]
        reasons = counts["n_reject_by"]

        if reasons.keys() != set(REJECTIONS) or min(reasons.values()) < 0:
            raise ValueError("Invalid first-failure counts")
        updates = counts["n_proposed"]
        if sum(reasons.values()) != counts["n_reject"] or updates != run["n_steps"]:
            raise ValueError("Inconsistent training proposal counts")

        rejected.update(reasons)
        proposed += updates

        records = run["model_decrease"]
        at_refresh = sum(r["accepted"] for r in records)
        total = updates - counts["n_reject"]
        if not 0 <= total - at_refresh <= updates - len(records):
            raise ValueError("Refresh counts disagree with all-update counts")

        refreshes += len(records)
        accepted += at_refresh
        early += sum(r["accepted"] for r in records[:3])

    total = proposed - rejected.total()
    result = dict(rejected=dict(rejected), proposed=proposed, accepted=total)
    result.update(at_refresh=accepted, between=total - accepted, refreshes=refreshes)
    return dict(result, first_three=early, acceptance=total / proposed)


def _changes(record: Record) -> tuple[float, float, float, float]:
    """Subtract the base step's score, penalty, undamped score and loss."""
    # Use unit damping for the K-FAC runs that omit per-proposal damping.
    damping = record.get("damping", 1.0)
    penalty = damping * (record["norm_d1"] ** 2 - record["norm_d0"] ** 2) / 2
    model = record["m_proposal"] - record["m_kfac"]
    loss = record["loss_d1"] - record["loss_d0"]

    changes = model, penalty, model - penalty, loss
    if damping < 0 or not all(map(math.isfinite, changes)):
        raise ValueError("Invalid training proposal measurements")
    return changes


def loss_rejections(records: list[Record]) -> Record:
    """Take separate medians on the subset rejected by the minibatch-loss test."""
    changes = []

    for r in records:
        accepted, failed = r["accepted"], r["rejected_by"]
        if failed is not None and failed not in REJECTIONS:
            raise ValueError(f"Unknown correction decision: {failed}")

        if not isinstance(accepted, bool) or accepted != (failed is None):
            raise ValueError("Inconsistent correction decision")
        if failed == "loss":
            changes.append(_changes(r))

    result = dict(count=len(changes), lower_q=sum(q < 0 for _, _, q, _ in changes))
    fields = ("delta_m", "delta_penalty", "delta_q", "delta_loss")

    medians = {
        k: median(x[i] for x in changes) if changes else None
        for i, k in enumerate(fields)
    }
    return {**result, **medians}


def _gamma(records: list[Record]) -> np.ndarray:
    """Measure the applied step's closure of a positive, resolved Newton gap."""
    values = []

    for r in records:
        gap = r["m_kfac"] - r["m_newton"]
        if gap > 1e-8 * max(1.0, abs(r["m_newton"])):
            values.append((r["m_kfac"] - r["m_overlay"]) / gap)

    return np.asarray(values)


def _gap_closure(seeds: Record) -> Record:
    """Bootstrap the pooled median by resampling eligible refreshes within seed."""
    strata = [_gamma(seeds[name]["model_decrease"]) for name in sorted(seeds)]
    values = np.concatenate(strata)
    if not values.size:
        raise ValueError("No eligible reference solves")

    rng = np.random.default_rng(0)
    medians = []
    batch = 200

    for _ in range(0, 10_000, batch):
        draws = [
            s[rng.integers(s.size, size=(batch, s.size))] for s in strata if s.size
        ]
        medians.extend(np.median(np.concatenate(draws, axis=1), axis=1))

    result = dict(eligible=values.size, median=float(np.median(values)))
    result.update(above_one=int((values > 1).sum()), zero=int((values == 0).sum()))
    return dict(result, interval=np.quantile(medians, [0.025, 0.975]).tolist())


def _correction(seeds: Record, method: str) -> Record:
    """Summarise each corrected trajectory using its complete directed-action records."""
    proposals, ranks = {}, {}
    refreshes, actions = [], []

    for name, run in sorted(seeds.items()):
        records = run["model_decrease"]
        pairs = run["cross_term"]

        if method == "ekfac+overlay" and any("damping" not in r for r in records):
            raise ValueError(f"Missing EKFAC damping for {name}")
        steps = [r["step"] for r in records]
        if steps != sorted(set(steps)) or steps != [r["step"] for r in pairs]:
            raise ValueError(f"Mismatched or duplicate refreshes for {method}/{name}")

        proposals[name] = loss_rejections(records)
        ranks[name] = associations(pairs)
        refreshes.extend(records)
        actions.extend(pairs)

    proposals["all"] = loss_rejections(refreshes)
    result: Record = dict(decisions=_decisions(seeds), rejections=proposals)
    result["correlations"] = ranks

    result.update(median_delta_q=median(_changes(r)[2] for r in refreshes))
    result.update(lower_model=sum(r["m_proposal"] < r["m_kfac"] for r in refreshes))
    return dict(result, gap=_gap_closure(seeds), pooled=pooled_action(actions))


def _newton_stops(seeds: Record) -> Record:
    """Bound the finite-state stop rate using the first non-finite loss in each run."""
    first_bad: dict[str, int] = {}
    stops = finite_limit = 0

    for name, run in seeds.items():
        block = run["newton_cg"]
        stops += block["n_negative_curvature"]

        if block["n_solves"] != run["n_steps"]:
            raise ValueError("Expected a Newton solve at every training step")

        for r in run["model_decrease"]:
            finite = math.isfinite(r["loss_theta"])
            if not finite:
                first_bad.setdefault(name, r["step"])

            if name in first_bad and (finite or r["newton_negative_curvature"]):
                raise ValueError("Cannot bound the non-finite tail of Newton solves")

        finite_limit += first_bad.get(name, block["n_solves"])

    return dict(first_nonfinite=first_bad, finite_stop_lower_bound=stops / finite_limit)


def training(study: Record) -> Record:
    """Report optimiser costs and the diagnostics specific to each trajectory."""
    result: Record = {}

    for method in METHODS:
        seeds = study[method]["seeds"]
        costs = training_cost(seeds)
        target = study[method]["target_acc"]

        reached = [max(r["val_acc"]) >= target for r in seeds.values()]
        costs["reached_target"] = sum(reached)

        if method in COMPARISON:
            records = [r for s in seeds.values() for r in s["model_decrease"]]
            costs["positive_base_share"] = mean(r["m_kfac"] > 0 for r in records)

        if method in CORRECTED:
            costs.update(_correction(seeds, method))
            base = study[method.split("+")[0]]["seeds"]

            costs["accuracy_delta_pp"] = {
                k: 100 * (r["val_acc"][-1] - base[k]["val_acc"][-1])
                for k, r in seeds.items()
            }

        if method.startswith("ekfac"):
            costs["max_failed_share"] = max(
                r["safeguard"]["n_refresh_failed"] / (r["n_steps"] / 10)
                for r in seeds.values()
            )

            losses = (x for r in seeds.values() for x in r["val_loss"])
            costs["nan_validation_loss"] = any(map(math.isnan, losses))

        if method == "newton_cg":
            costs.update(_newton_stops(seeds))
        result[method] = costs

    return result
