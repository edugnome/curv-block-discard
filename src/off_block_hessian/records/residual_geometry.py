"""Validate the native projection screen and the geometry of the saved factors."""

from __future__ import annotations

import math
from typing import Any

from .article import Record
from .residual_candidates import DRAWS, SEEDS, STEPS, TOLERANCES

_ROSTER = {(seed, step, draw) for seed in SEEDS for step in STEPS for draw in DRAWS}


def _number(value: Any, name: str) -> float:
    """Reject non-finite or non-numerical geometry values."""
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not numeric or not math.isfinite(value):
        raise ValueError(f"invalid geometry scalar: {name}")
    return float(value)


def _native_screen(native: Record) -> None:
    """Apply the native projection test before interpreting the action fraction."""
    error = _number(native["max_entry_error"], "native error")
    limit = TOLERANCES["grad_rtol"]
    expected = "resolved" if error <= limit else "nonorthogonal_basis"

    if error < 0 or native["status"] != expected:
        raise ValueError("inconsistent native screen")
    eta = native["eta_action"]

    if expected == "resolved":
        if not 0 <= _number(eta, "action fraction") <= 1 + limit:
            raise ValueError("invalid action fraction")
    elif eta is not None:
        raise ValueError("rejected screen cannot have an action fraction")


def gram_spectrum(gram: Record) -> tuple[float, float, float, float]:
    """Derive ‖G − I‖₂ and κ₂(G) from the extreme eigenvalues of a positive Gram."""
    low = _number(gram["gram_eigen_min"], "Gram minimum")
    high = _number(gram["gram_eigen_max"], "Gram maximum")
    if not 0 < low <= high:
        raise ValueError("expected a positive definite Gram matrix")

    return max(abs(low - 1), abs(high - 1)), low, high, high / low


def _check_gram(gram: Record, rank: int) -> None:
    """Reconcile derived scalars and bound the entrywise error of the FP64 Gram."""
    error, low, high, ratio = gram_spectrum(gram)
    spectral = _number(gram["gram_spectral_error"], "Gram spectral error")
    condition = _number(gram["gram_condition"], "Gram condition")

    if rank == 1 and low != high:
        raise ValueError("a one-column Gram has only one eigenvalue")
    if spectral < 0 or not math.isclose(spectral, error, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("inconsistent Gram spectral error")

    # Compact scalar tables may give the condition number to six decimal places.
    compact = "gram_max_entry_error" not in gram
    rounded = compact and condition == round(ratio, 6)
    if condition < 1 or not (rounded or math.isclose(condition, ratio, rel_tol=1e-12)):
        raise ValueError("inconsistent Gram condition number")

    if not compact:
        entry = _number(gram["gram_max_entry_error"], "Gram entry error")
        slack = 8 * rank * math.ulp(max(high, 1.0))
        if entry < 0 or not entry - slack <= error <= rank * entry + slack:
            raise ValueError("inconsistent Gram entry and spectral errors")


def _represented_factor(represented: Record) -> None:
    """Check the retained rank, Gram spectrum and relative map difference."""
    if represented["status"] != "available":
        raise ValueError("represented geometry unavailable")
    raw, retained = represented["raw_columns"], represented["retained_columns"]

    if type(raw) is not int or type(retained) is not int or not 0 < retained <= raw:
        raise ValueError("invalid represented geometry dimensions")
    _check_gram(represented, retained)

    if _number(represented["map_relative_difference"], "map difference") < 0:
        raise ValueError("invalid represented map difference")


def validated_basis(bundle: Record) -> list[Record]:
    """Order the complete geometry cohort by seed, step and draw."""
    rows = bundle["rows"]

    if not isinstance(rows, list) or len(rows) != len(_ROSTER):
        raise ValueError("invalid residual geometry roster")
    if {(r["seed"], r["step"], r["drawset"]) for r in rows} != _ROSTER:
        raise ValueError("invalid residual geometry roster")

    for row in rows:
        _native_screen(row["native_screen"])
        _represented_factor(row["represented_factor"])
    return sorted(rows, key=lambda r: (r["seed"], r["step"], r["drawset"] != "primary"))
