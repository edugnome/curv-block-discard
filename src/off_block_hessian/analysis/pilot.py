"""Endpoint interventions and loss contrasts for the residual components."""

import csv
import math
from io import StringIO
from pathlib import Path
from typing import NamedTuple

from off_block_hessian.records import causal_pilot
from off_block_hessian.records.article import Record, read_data, read_study

EPS = 1e-4
GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
DRAWS = {"primary": "P", "sensitivity": "S"}
Checkpoint = tuple[int, int]
Case = tuple[int, int, str]


def case(record: Record) -> Case:
    """Identify a construction within the initial series, independent of file order."""
    draw = record.get("drawset", record.get("draw"))
    return int(record["seed"]), int(record["step"]), DRAWS[str(draw)]


def csv_records(root: Path, name: str) -> list[Record]:
    """Read a pilot table in the order of its original observations."""
    text = read_data(root, f"pilot/{name}.csv").decode("utf-8-sig")
    return list(csv.DictReader(StringIO(text)))


class Effects(NamedTuple):
    """Loss changes from the same base step, before the acceptance test."""
    full: float
    off: float
    rest: float

    @property
    def conditional(self) -> float:
        """Effect of adding the off-block correction to the remainder."""
        return self.full - self.rest

    @property
    def interaction(self) -> float:
        """Difference between the conditional and isolated effects."""
        return self.conditional - self.off

    def events(self, eps: float = EPS) -> set[str]:
        """Apply the descriptive band to effects at their stored precision."""
        harm = self.off > eps
        gain = self.conditional < -eps
        change = harm and gain
        improved = self.full < -eps

        flags = dict(
            negative_interaction=self.interaction < -eps,
            isolated_harm=harm, conditional_gain=gain, sign_change=change,

            full_improves=change and improved,
            both_improve=change and improved and self.rest < -eps,
        )

        flags["only_full"] = improved and min(self.off, self.rest) > eps
        flags["only_full_weak"] = improved and min(self.off, self.rest) >= -eps
        return {name for name, occurred in flags.items() if occurred}


def gates(
    norm: float, base_norm: float, model: float, base_model: float,
    loss: float, base_loss: float,
) -> Record:
    """Test the complete displacement, damped model and loss in that order."""

    tests: Record = dict(ratio=norm <= 2 * base_norm, model=model <= base_model)
    tests["loss"] = loss <= base_loss
    reason = next((name for name, ok in tests.items() if not ok), None)
    return dict(tests, accepted=reason is None, rejected_by=reason)


class Contrast(NamedTuple):
    """Full minus remainder before and after each rejected step reverts to base."""
    raw: float
    applied: float
    decisions: str


def contrast(full: float, rest: float, full_ok: bool, rest_ok: bool) -> Contrast:
    """Apply fallback separately to changes measured relative to the base loss."""
    applied = (full if full_ok else 0.0) - (rest if rest_ok else 0.0)
    decisions = "".join("A" if ok else "R" for ok in (full_ok, rest_ok))
    return Contrast(full - rest, applied, decisions)


def action_fraction(
    projected_sq: float, action_sq: float, resolution: float, error: float,
) -> float | None:
    """Estimate projected energy only for a resolved action and checked basis."""

    if not (0 < action_sq < math.inf and 0 <= resolution < math.sqrt(action_sq)):
        return None
    if not 0 <= error <= 1e-4:
        return None

    ratio = projected_sq / action_sq
    return ratio if 0 <= ratio <= 1 + 1e-4 else None


def coverage(geometry: Record) -> float | None:
    """Recover the norm resolution from the two residual reconstruction checks."""
    checks = geometry["split_checks"]
    masked = checks["masked_sum"]
    error = masked["absolute_error"] + checks["off_receivers"]["absolute_error"]

    scale = 1e-3 * masked["component_norm_sum"]
    resolution = max(1e-6, error + scale + 1e-4 * checks["residual"]["component_norm_sum"])

    saved = geometry["coverage"]
    if not math.isclose(resolution, saved["resolution_norm"]):
        raise ValueError("Inconsistent off-block action resolution")

    return action_fraction(
        saved["numerator"], saved["denominator"], resolution, saved["orthonormality_error"],
    )


class Refresh(NamedTuple):
    """Endpoint slopes, refreshed-minus-original losses and fixed-branch gains."""
    predicted: float
    actual: float
    grid: float
    matched: float

    curvature: float
    both: float
    gain: float
    relu_gain: float
    pool_gain: float

    base_shift: float
    full_shift: float


def refresh(
    native: Record, fixed: Record, matched_original: float, matched_refresh: float,
) -> Refresh:
    """Compare refreshed proposals with a grid minimum and a matched direction."""

    candidates = native["candidates"]
    original = candidates["original"]
    points = (v["candidate"] for v in native["scale_control"])
    losses = [candidates[name]["loss"] for name in points]

    if not all(map(math.isfinite, losses)):
        raise ValueError("Non-finite grid loss")
    best = min(losses)

    slopes = native["comparison"]
    relu, pool = fixed["relu"], fixed["pool"]

    result = Refresh(
        predicted=slopes["predicted_endpoint_slope"], actual=slopes["endpoint_slope"],
        grid=candidates["gradient_refresh"]["loss"] - best,
        matched=matched_refresh - matched_original,

        curvature=candidates["curvature_refresh"]["loss"] - best,
        both=candidates["both_refresh"]["loss"] - best,
        gain=original["loss_d0"] - original["loss"],
        relu_gain=relu["loss_d0"] - relu["loss"],
        pool_gain=pool["loss_d0"] - pool["loss"],

        base_shift=relu["loss_d0"] - original["loss_d0"],
        full_shift=relu["loss"] - original["loss"],
    )
    if not all(map(math.isfinite, result)):
        raise ValueError("Non-finite endpoint measurement")

    return result


def refreshes(root: Path) -> dict[Checkpoint, Refresh]:
    """Join endpoint slopes to the shorter-length controls by checkpoint."""
    matched = csv_records(root, "gradient-refresh-norm")
    pairs = {(int(v["seed"]), int(v["step"])): v for v in matched}
    if len(pairs) != len(matched):
        raise ValueError("Duplicate matched gradient control")

    results = {}
    for record in read_study(root, "causal_pilot")["rows"]:
        key = record["seed"], record["step"]
        if key not in pairs:
            raise ValueError(f"Missing control or duplicate endpoint slopes: {key}")

        native = record["native"]
        pair = pairs.pop(key)

        target = min(float(pair[f"unit_{arm}_norm"]) for arm in ("original", "gradient_refresh"))
        if target <= 0:
            raise ValueError(f"Non-positive matched gradient length: {key}")

        for arm in ("original", "refresh"):
            if not math.isclose(float(pair[f"matched_{arm}_norm"]), target, rel_tol=1e-5):
                raise ValueError(f"Gradient control at the wrong length: {key}")

        if tuple(x["alpha"] for x in native["scale_control"]) != GRID:
            raise ValueError(f"Incomplete gradient scale grid: {key}")
        if native["candidates"]["original"]["loss_d0"] != float(pair["base_loss"]):
            raise ValueError(f"Gradient controls use a different base step: {key}")

        results[key] = refresh(
            native, record["interventions"],
            float(pair["matched_original_loss"]), float(pair["matched_refresh_loss"]),
        )

    if pairs:
        raise ValueError("Missing endpoint slopes for the matched gradient controls")
    return dict(sorted(results.items()))


def intervention_summary(records: dict[Checkpoint, Refresh]) -> Record:
    """Count preference reversals under gradient, curvature and branch interventions."""
    values = list(records.values())
    wins = [v for v in values if v.grid < -EPS]
    reversals = [v for v in values if v.gain * v.relu_gain < 0]

    result = dict(
        predicted_negative=sum(v.predicted < 0 for v in values),
        positive_slope=sum(v.actual > 0 for v in values),

        grid_improvements=len(wins),
        slope_reversals_among_improvements=sum(v.predicted * v.actual < 0 for v in wins),
    )

    result.update(
        matched_improvements=sum(v.matched < -EPS for v in values),
        grid_and_matched=sum(v.matched < -EPS for v in wins),

        curvature_improvements=sum(v.curvature < 0 for v in values),
        joint_refresh_improvements=sum(v.both < 0 for v in values),
    )

    result["relu_reversals"] = len(reversals)
    result["both_losses_higher"] = sum(min(v.base_shift, v.full_shift) > 0 for v in reversals)
    result["pool_reversals"] = sum(v.gain * v.pool_gain < 0 for v in values)
    return result


def hook_summary(records: list[Record], probes: dict[Checkpoint, Refresh]) -> Record:
    """Check losses and derivative errors with the measurement hooks enabled."""
    keys = {(v["seed"], v["step"]) for v in records}
    if not keys or len(keys) != len(records) or keys != probes.keys():
        raise ValueError("Hook controls cover different pilot checkpoints")

    count = 0
    maximum = 0.0

    for record in records:
        try:
            checked, error = causal_pilot.validated_hook(record)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid hook control at {record['seed']}/{record['step']}: {exc}") from exc

        count += checked
        maximum = max(maximum, error)
    return dict(checkpoints=len(keys), losses_checked=count, max_loss_error=maximum)


def _rank(gain: float, floor: float) -> int:
    """Classify gains inside the closed repeatability band as ties."""
    return 0 if abs(gain) <= floor else (1 if gain > 0 else -1)


def calibrated_preferences(bundle: Record) -> Record:
    """Use the pilot repeatability floor for both sides of each gain comparison."""
    rows = causal_pilot.validated_rows(bundle)
    floor = bundle["thresholds"]["gain_floor"]
    seeds = {row["seed"] for row in rows}
    wins = dict.fromkeys(causal_pilot.REFRESH, 0)

    flips = {"relu": 0, "pool": 0}
    slope = rejected = higher = 0
    for row in rows:
        native = row["native"]
        original = native["candidates"]["original"]

        rejected += original["original_gates"]["rejected_by"] == "loss"
        prediction = native["comparison"]["predicted_endpoint_slope"]
        slope += prediction * native["comparison"]["endpoint_slope"] < 0

        for name in wins:
            gain = native["candidates"][name]["actual_gain"]
            wins[name] += gain - native["best_scale_gain"] > floor

        raw = _rank(original["actual_gain"], floor)
        for branch in flips:
            fixed = row["interventions"][branch]
            changed = raw * _rank(fixed["actual_gain"], floor) == -1
            flips[branch] += changed

            if branch == "relu" and changed:
                left = fixed["loss_d0"] > original["loss_d0"]
                higher += left and fixed["loss"] > original["loss"]

    result = dict(states=len(rows), seeds=len(seeds), gain_floor=floor)
    result.update(loss_rejections=rejected, slope_reversals=slope, scale_wins=wins)
    return dict(result, reversals=flips, both_losses_higher=higher)
