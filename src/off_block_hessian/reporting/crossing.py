"""Summarise stage and layer crossings on the measured input batches."""

from off_block_hessian.records.article import Record
from off_block_hessian.records.crossing import validated_crossing


def crossing_summary(exp8_crossing_check: Record) -> Record:
    """Count resolved crossings and retain all cells and unmet width targets."""
    try:
        analysis = validated_crossing(exp8_crossing_check)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        context = str(exc)

        if context.startswith("crossing check:"):
            raise
        raise ValueError(f"crossing check: invalid measurement: {exc}") from exc

    cells = analysis["cells"]
    widths, unmet_s, unmet_family = [], [], []
    resolved = {"resnet18": 0, "plain_resnet18": 0}

    for cell in cells:
        resolved[cell["model"]] += cell["crossing"] == "resolved_crossing"
        for partition in ("stage", "layer"):
            record = cell["partitions"][partition]["S"]
            widths.append(record["half_width"])

            if not record["target_met"]:
                unmet_s.append({
                    "cell": cell["id"], "metric": f"S_{partition}",
                    "half_width": record["half_width"],
                })

        if not cell["DeltaS"]["target_met"]:
            unmet_family.append({
                "cell": cell["id"], "metric": "DeltaS",
                "half_width": cell["DeltaS"]["half_width"],
            })

    return {
        "cells": cells,
        "resolved": resolved,

        "critical_value": analysis["family"]["critical_value"],
        "S_half_width_range": [min(widths), max(widths)],
        "unmet_S": unmet_s,
        "unmet_family": unmet_s + unmet_family,
    }
