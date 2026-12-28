"""Relate block coupling to directed Hessian action along training trajectories."""

import math
from collections.abc import Iterator

import numpy as np
from scipy.stats import spearmanr

from off_block_hessian.records.article import Record

Pair = tuple[str, str]
Observation = tuple[float, float]


def _blocks(key: str) -> Pair:
    """Split an ordered off-diagonal block key into its receiver and source."""
    receiver, _, source = key.partition("->")
    if not receiver or not source or receiver == source or "->" in source:
        raise ValueError(f"Invalid off-diagonal pair: {key}")
    return receiver, source


def _ordered(pairs: Record) -> Iterator[Observation]:
    """Retain finite ordered measurements, including zero actions."""
    for values in pairs.values():
        c, e = values["coupling"], values["eps"]
        if math.isfinite(c) and math.isfinite(e):
            yield c, e


def _symmetric(pairs: Record) -> Iterator[Observation]:
    """Match both directions before taking the geometric mean of their actions."""
    for key, values in pairs.items():
        v, w = _blocks(key)
        reverse = pairs.get(f"{w}->{v}")

        if v > w or reverse is None:
            continue

        c, other = values["coupling"], reverse["coupling"]
        if math.isfinite(c) and math.isfinite(other):
            if not math.isclose(c, other, rel_tol=1e-12):
                raise ValueError(f"Asymmetric coupling for {key}")

        e, back = values["eps"], reverse["eps"]
        if all(math.isfinite(x) and x >= 0 for x in (c, other, e, back)):
            yield c, math.sqrt(e) * math.sqrt(back)


def _design(blocks: list[Pair]) -> np.ndarray:
    """Fit an intercept and separate categorical effects for the two block indices."""
    levels = sorted({group for pair in blocks for group in pair})[1:]

    indicators = [
        [group == level for group in pair for level in levels] for pair in blocks
    ]
    return np.column_stack((np.ones(len(blocks)), indicators))


def _residuals(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Remove additive effects and zero residuals consistent with round-off from an exact fit."""
    fitted = design @ np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - fitted

    tolerance = 64 * np.finfo(float).eps * max(1.0, np.max(np.abs(values)))
    if np.max(np.abs(residual)) <= tolerance:
        residual.fill(0)

    return residual


def _adjusted(pairs: Record) -> Iterator[Observation]:
    """Project both logs on the same positive cells of a single refresh."""
    blocks, logs = [], []

    for key, values in pairs.items():
        c, e = values["coupling"], values["eps"]
        if all(math.isfinite(x) and x > 0 for x in (c, e)):
            blocks.append(_blocks(key))
            logs.append((math.log(c), math.log(e)))

    if logs:
        design = _design(blocks)
        c_log, e_log = np.asarray(logs).T
        coupling = _residuals(design, c_log)
        action = _residuals(design, e_log)

        yield from zip(coupling, action, strict=True)


def associations(records: list[Record]) -> Record:
    """Pool ranks within one seed, independently of reference-solve eligibility."""
    result: Record = {}
    transforms = dict(ordered=_ordered, symmetric=_symmetric, adjusted=_adjusted)

    for name, transform in transforms.items():
        sample = [point for record in records for point in transform(record["pairs"])]
        result[f"n_{name}"] = len(sample)

        result[name] = None
        if len(sample) >= 3 and np.all(np.ptp(sample, axis=0) > 0):
            result[name] = float(spearmanr(sample).statistic)

    return result


def _explained_action(records: list[Record]) -> float | None:
    """Fit one receiver/source model to log action across all seeds and refreshes."""
    blocks, logs = [], []
    for record in records:
        for key, values in record["pairs"].items():
            e = values["eps"]

            if math.isfinite(e) and e > 0:
                blocks.append(_blocks(key))
                logs.append(math.log(e))

    if not logs or np.ptp(logs) == 0:
        return None
    residual = _residuals(_design(blocks), np.asarray(logs))
    return float(1 - np.mean(residual**2) / np.var(logs))


def _coupling_field(pairs: Record) -> list[float]:
    """Sort the complete undirected coupling field independently of measured actions."""
    blocks = {_blocks(k): v["coupling"] for k, v in pairs.items()}
    groups = {name for pair in blocks for name in pair}
    if len(blocks) != len(groups) * (len(groups) - 1) or len(groups) < 4:
        raise ValueError("Incomplete coupling field for fourth-place ranking")

    for (v, w), c in blocks.items():
        if not math.isfinite(c) or c < 0 or abs(c - blocks[w, v]) > 1e-12:
            raise ValueError(f"Invalid or asymmetric coupling for {v}, {w}")

    return sorted((c for (v, w), c in blocks.items() if v < w), reverse=True)


def pooled_action(records: list[Record]) -> Record:
    """Give the nominal ordered association and the weakest fourth-ranked coupling."""
    fields = [_coupling_field(record["pairs"]) for record in records]
    fourth = min(field[3] for field in fields)
    coupling = [c for field in fields for c in field]

    ordered = [point for record in records for point in _ordered(record["pairs"])]
    result: Record = dict(count=len(ordered), rho=None, nominal_p=None)
    if len(ordered) >= 3 and np.all(np.ptp(ordered, axis=0) > 0):
        rho, p = spearmanr(ordered)
        result.update(rho=float(rho), nominal_p=float(p))

    result.update(minimum=min(coupling), maximum=max(coupling))
    result.update(median=float(np.median(coupling)), minimum_fourth=fourth)
    result["explained_log_action"] = _explained_action(records)
    return result
