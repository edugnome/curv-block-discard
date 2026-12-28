"""Summarise raw loss contrasts and safeguarded steps within each training seed."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from off_block_hessian.records import residual_candidates as residual
from off_block_hessian.records.article import Record
from off_block_hessian.records.residual_ablation import validated_ablation


def candidate_rows(bundle: Record) -> Iterator[Record]:
    """Yield each registered slot with joint, raw and applied outcomes."""
    yield from _candidates(validated_ablation(bundle))


def _candidates(states: list[Record]) -> Iterator[Record]:
    """Attach training state, draw and candidate identities to each measurement."""
    for state in states:
        for name, draw in state["result"]["drawsets"].items():
            arms = draw["measurements"]["arms"]

            for arm in residual.ARMS:
                for label in residual.labels(arm):
                    yield {
                        **arms[arm][label],

                        "seed": state["seed"],
                        "step": state["step"],
                        "drawset": name,

                        "arm": arm,
                        "candidate": label,
                        "state_status": state["status"],
                        "drawset_status": draw["status"],
                    }


def _common_baseline(data: dict[str, Record]) -> tuple[float, list[float]]:
    """Require the same three baseline observations for all arms in a contrast."""
    baseline = data["full"]["loss_d0"]
    repeats = data["full"]["loss_d0_repeats"]
    residual.require(len(repeats) == 3, "baseline repeat count")

    for value in repeats:
        residual.number(value, "baseline repeat")
    residual.number(baseline, "baseline")
    residual.require(repeats[0] == baseline, "baseline first repeat")

    for row in data.values():
        residual.require(
            row["loss_d0"] == baseline and row["loss_d0_repeats"] == repeats,
            "common baseline and repeats required",
        )

        residual.number(row["loss"], "candidate loss")
        values = row["loss_repeats"]
        residual.require(len(values) == 3, "candidate repeat count")

        for value in values:
            residual.number(value, "candidate repeat")
        residual.require(values[0] == row["loss"], "candidate first repeat")
    return baseline, repeats


def contrast_values(
    candidates: dict[str, Record], *, matched: bool = False
) -> Record:
    """Compute raw loss differences and their observed repeat extrema."""
    names = ("full", "rest") if matched else ("full", "off", "rest")
    keys = ("y",) if matched else ("x", "y", "j")

    rows = [candidates.get(name) for name in names]
    if any(row is None or row.get("raw_status") != "finite" for row in rows):
        return {
            "status": "technical_unavailable",
            **dict.fromkeys(keys),

            "envelopes": dict.fromkeys(keys),
        }
    data = {name: candidates[name] for name in names}

    baseline, repeats = _common_baseline(data)
    full, rest = data["full"], data["rest"]
    y = full["loss"] - rest["loss"]

    def bounds(row: Record) -> tuple[float, float]:
        """Return the smallest and largest measured repeat losses."""
        return min(row["loss_repeats"]), max(row["loss_repeats"])

    fl, fh = bounds(full)
    rl, rh = bounds(rest)
    envelopes = {"y": [fl - rh, fh - rl]}
    result: Record = {"status": "finite", "y": y, "envelopes": envelopes}

    if not matched:
        off = data["off"]
        ol, oh = bounds(off)
        bl, bh = min(repeats), max(repeats)
        x = off["loss"] - baseline

        # Match the producer's stored delta arithmetic and its binary rounding.
        j = (full["loss"] - baseline) - x - (rest["loss"] - baseline)
        envelopes.update(
            {"x": [ol - bh, oh - bl], "j": [fl - oh - rh + bl, fh - ol - rl + bh]}
        )
        result.update({"x": x, "j": j})

    for value in (result[key] for key in keys):
        residual.number(value, "contrast")
    return result


def _scale_contrast(identity: Record, measurements: Record, i: int, alpha: float) -> Record:
    """Reconcile the raw three-arm interaction with its stored value."""
    arms = measurements["arms"]
    label = f"alpha_{i}"

    candidates = {arm: arms[arm][label] for arm in residual.ARMS}
    values = contrast_values(candidates)
    stored = measurements.get("loss_interaction", {}).get(label)
    if values["status"] == "finite":
        residual.require(stored is not None, "missing loss interaction")

        assert stored is not None
        residual.require(stored["status"] == "finite", "loss interaction status")
        interaction = stored["delta_loss_full_minus_components"]
        residual.require(interaction == values["j"], "stored loss_interaction mismatch")

    elif stored is not None:
        residual.require(
            stored["status"] == "technical_unavailable",
            "unavailable interaction",
        )

    return {
        **identity,
        "type": "scale",

        "alpha": alpha,
        "candidates": {arm: label for arm in residual.ARMS},
        "raw_statuses": {
            arm: candidates[arm]["raw_status"] for arm in residual.ARMS
        },

        "delta_full": candidates["full"].get("raw_delta_loss"),
        "delta_rest": candidates["rest"].get("raw_delta_loss"),
        **values,
    }


def residual_contrast_rows(bundle: Record) -> Iterator[Record]:
    """Seven scale contrasts and one separate matched pair per state/draw."""
    for state in validated_ablation(bundle):
        for name in residual.DRAWS:
            draw = state["result"]["drawsets"][name]

            measurements = draw["measurements"]
            arms = measurements["arms"]
            identity = {
                "bundle": "residual_ablation_v2",
                "seed": state["seed"],

                "step": state["step"],
                "drawset": name,
                "state_status": state["status"],
                "drawset_status": draw["status"],
            }

            for i, alpha in enumerate(residual.GRID):
                yield _scale_contrast(identity, measurements, i, alpha)
            label = "matched_full__rest"

            candidates = {arm: arms[arm][label] for arm in ("full", "rest")}
            yield {
                **identity,

                "type": "matched_full_rest",
                "candidates": {arm: label for arm in candidates},
                "raw_statuses": {
                    arm: candidates[arm]["raw_status"] for arm in candidates
                },

                "norm_match_scales": {
                    arm: candidates[arm].get("norm_match_scale") for arm in candidates
                },
                **contrast_values(candidates, matched=True),
            }


_CONTRAST_COUNTS = (
    "total", "unavailable", "off_harm", "rest_harm", "full_harm",
    "full_improves", "full_over_rest", "off_harm_full_over_rest",
    "both_harm_full_improves", "j_negative",

    "matched_unavailable", "matched_reversal", "matched_persists",
    "matched_tie", "preference_full_harm",
)


def _contrast_counts(
    selected: list[Record], matched: dict[tuple[int, int, str], Record], draw: str,
) -> dict[str, int]:
    """Count strict scale preferences and their outcomes at matched norms."""
    counts = dict.fromkeys(_CONTRAST_COUNTS, 0)

    for row in selected:
        counts["total"] += 1
        if row["status"] != "finite":
            counts["unavailable"] += 1
            continue

        x, y = row["x"], row["y"]
        full, rest = row["delta_full"], row["delta_rest"]
        counts["off_harm"] += x > 0
        counts["rest_harm"] += rest > 0
        counts["full_harm"] += full > 0

        counts["full_improves"] += full < 0
        counts["full_over_rest"] += y < 0
        counts["off_harm_full_over_rest"] += x > 0 and y < 0
        counts["both_harm_full_improves"] += x > 0 and rest > 0 and full < 0
        counts["j_negative"] += row["j"] < 0

        if y < 0:
            counts["preference_full_harm"] += full > 0
            pair = matched[(row["seed"], row["step"], draw)]

            if pair["status"] != "finite":
                counts["matched_unavailable"] += 1
            elif pair["y"] > 0:
                counts["matched_reversal"] += 1

            elif pair["y"] < 0:
                counts["matched_persists"] += 1
            else:
                counts["matched_tie"] += 1
    return counts


def _contrast_index(rows: Iterable[Record]) -> dict[tuple[int, int, str], Record]:
    """Keep one observation per state and draw for a single comparison."""
    index: dict[tuple[int, int, str], Record] = {}

    for row in rows:
        key = row["seed"], row["step"], row["drawset"]
        residual.require(key not in index, f"duplicate {row['type']} contrast for {key}")
        index[key] = row
    return index


def summarise_contrasts(rows: list[Record]) -> Record:
    """Count unit-scale comparisons by draw and by seed, including unavailable pairs."""
    matched = _contrast_index(r for r in rows if r["type"] == "matched_full_rest")
    units = _contrast_index(r for r in rows if r["type"] == "scale" and r["alpha"] == 1)

    result: Record = {}
    for draw in residual.DRAWS:
        groups: Record = {}
        unit = [r for r in units.values() if r["drawset"] == draw]

        for seed in (*residual.SEEDS, None):
            selected = [r for r in unit if seed is None or r["seed"] == seed]
            counts = _contrast_counts(selected, matched, draw)

            groups[str(seed) if seed is not None else "all_states"] = counts
        result[draw] = groups
    return result


_OUTCOMES = (
    "improvement", "harm", "unresolved_preference", "technical_failure",
    "not_attempted", "strict_exact_ties", "technical_state",
)


def _tally(tally: Record, primary: Record, state: Record) -> None:
    """Count finite raw losses even when a state fails a technical check."""
    for arm, row in primary.items():
        if arm not in tally:
            tally[arm] = {kind: dict.fromkeys(_OUTCOMES, 0) for kind in ("raw", "applied")}

        for kind, prefix in (("raw", ""), ("applied", "applied_")):
            counts = tally[arm][kind]
            status = row[f"{kind}_status"]
            outcome = row[f"{prefix}interpretation"] if status == "finite" else status
            counts[outcome] += 1

            if status == "finite":
                counts["strict_exact_ties"] += row[f"{prefix}strict_sign"] == "exact_tie"
                counts["technical_state"] += state["status"] != "complete"


def _scale_minimum(arm: Record) -> Record:
    """Select a retrospective minimum only on a complete grid of raw losses."""
    scale = [arm[f"alpha_{i}"] for i in range(len(residual.GRID))]
    if not all(r["raw_status"] == "finite" for r in scale):
        return {"status": "unavailable_incomplete_raw_grid"}

    best = min(scale, key=lambda r: r["raw_delta_loss"])
    return {"status": "finite", "raw_delta_loss": best["raw_delta_loss"], "alpha": best["alpha"]}


def _matched_pair(arms: Record, pair: str) -> Record:
    """Compare finite raw losses, flagging zero and unavailable correction norms."""
    a, b = (arms[arm][f"matched_{pair}"] for arm in pair.split("__"))
    if a["raw_status"] != "finite" or b["raw_status"] != "finite":
        return {"status": "unavailable_raw_pair"}

    status = "finite"
    if a.get("near_zero_correction") is None or b.get("near_zero_correction") is None:
        status = "norm_unavailable"
    elif a["near_zero_correction"] or b["near_zero_correction"]:
        status = "near_zero_correction"

    return {
        "status": status,
        "left_minus_right": a["raw_delta_loss"] - b["raw_delta_loss"],

        "left": a["raw_delta_loss"],
        "right": b["raw_delta_loss"],
    }


def ablation_summary(bundle: Record) -> Record:
    """Group raw and applied outcomes by seed, draw and correction arm."""
    states = validated_ablation(bundle)
    rows = list(_candidates(states))
    summary: Record = {
        "states": len(states),

        "complete_states": sum(s["status"] == "complete" for s in states),
        "per_seed": {},
        "drawsets": [],
    }
    summary.update({key: residual.counts(rows, field) for key, field in residual.STATUS_FIELDS.items()})

    for state in states:
        for name in residual.DRAWS:
            draw = state["result"]["drawsets"][name]
            arms = draw["measurements"]["arms"]

            primary = {arm: arms[arm]["alpha_6"] for arm in residual.ARMS}
            seed_counts = summary["per_seed"].setdefault(str(state["seed"]), {})
            _tally(seed_counts.setdefault(name, {}), primary, state)
            scale_min = {arm: _scale_minimum(arms[arm]) for arm in residual.ARMS}
            matched = {pair: _matched_pair(arms, pair) for pair in residual.PAIRS}

            summary["drawsets"].append(
                {
                    "seed": state["seed"],

                    "step": state["step"],
                    "drawset": name,
                    "state_status": state["status"],
                    "drawset_status": draw["status"],
                    "primary": primary,

                    "coverage": draw.get("coverage"),
                    "scale_min": scale_min,
                    "matched": matched,
                }
            )

    summary["interpretation"] = (
        "Each training run reports finite raw losses, joint technical validity and applied outcomes separately. Scale minima describe the best measured points on the grid."
    )
    return summary
