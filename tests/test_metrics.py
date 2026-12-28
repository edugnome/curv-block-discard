"""Coupling bounds for positive semidefinite and indefinite matrices."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from off_block_hessian.hessian.metrics import coupling_from_norms


def _couplings(h: np.ndarray, sizes: list[int]) -> list[float]:
    """Compute one normalised coupling for every unordered pair of blocks."""
    edges = np.cumsum([0, *sizes])

    def norm(v: int, w: int) -> float:
        """Take a Frobenius norm from the dense matrix using the group offsets."""
        block = h[edges[v] : edges[v + 1], edges[w] : edges[w + 1]]
        return float(np.linalg.norm(block))

    pairs = combinations(range(len(sizes)), 2)
    return [coupling_from_norms(norm(v, w), norm(v, v), norm(w, w)) for v, w in pairs]


def test_coupling_is_at_most_one_for_a_positive_semi_definite_matrix() -> None:
    """Every Gram matrix obeys the bound, with equality for rank one."""
    rng = np.random.default_rng(0)
    sizes = [3, 5, 2, 4]

    for rows in (1, 2, 6, 14, 40):
        for _ in range(10):
            x = rng.standard_normal((rows, sum(sizes)))
            assert max(_couplings(x.T @ x, sizes)) <= 1.0 + 1e-12, rows

    u = rng.standard_normal(sum(sizes))
    ones = _couplings(np.outer(u, u), sizes)
    assert all(abs(c - 1.0) < 1e-12 for c in ones), ones


def test_coupling_exceeds_one_for_an_indefinite_matrix() -> None:
    """An indefinite block can exceed the bound until a shift makes it positive definite."""
    indefinite = np.array([[0.1, 1.0], [1.0, 0.1]])

    assert np.linalg.eigvalsh(indefinite).min() < 0.0
    (c,) = _couplings(indefinite, [1, 1])
    expected = indefinite[0, 1] / np.sqrt(np.prod(np.diag(indefinite)))
    assert c > 1 and abs(c - expected) < 1e-12

    shifted = indefinite + 0.95 * np.eye(2)
    assert np.linalg.eigvalsh(shifted).min() > 0.0
    (c_shifted,) = _couplings(shifted, [1, 1])
    assert c_shifted <= 1.0
