"""Test the independent order classifier and sign transitions on synthetic cases."""

from math import nextafter

from off_block_hessian.analysis import sensitivity_audit as audit
from off_block_hessian.analysis import sensitivity_summary as summary


def test_independent_order_resolves_only_two_strict_gaps() -> None:
    """Both differences must clear the closed band, in opposite directions, for an order."""
    band = 0.125
    gap = nextafter(band, 1.0)
    assert audit._order(gap, -gap, band) == "O"
    assert audit._order(-gap, gap, band) == "reverse"

    for resolved in (-gap, gap):
        assert audit._order(resolved, resolved, band) == "same"
        for tied in (-band, 0.0, band):
            assert audit._order(tied, resolved, band) == "tie"
            assert audit._order(resolved, tied, band) == "tie"


def test_empty_sign_matrix_has_no_agreement_rate() -> None:
    """An empty subgroup yields zero inversions and band changes, with an undefined agreement rate."""
    signs = [-1, 0, 1]
    result = summary.transitions([], signs)
    assert result["levels"] == signs
    assert result["matrix"] == [[0 for _ in signs] for _ in signs]

    assert result["n"] == result["agree"] == 0
    assert result["inversions"] == result["to_band"] == result["from_band"] == 0
    assert result["agreement"] is None
