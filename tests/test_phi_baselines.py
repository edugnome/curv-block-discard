"""Block-size, diagonal-profile and rank-one references for the off-block fraction."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from off_block_hessian.experiments.phi import measure_phi
from off_block_hessian.hessian import n_eff, phi_null, phi_rank1, phi_sep
from off_block_hessian.hessian.phi_baselines import n_eff_squared_norms


def test_equal_blocks_give_one_minus_inverse_nb() -> None:
    """For n equal groups the diagonal blocks contain a fraction 1/n of all entries."""
    assert phi_null([1] * 6) == pytest.approx(1.0 - 1.0 / 6)
    assert phi_null([7] * 4) == pytest.approx(1.0 - 1.0 / 4)


def test_a_single_block_discards_nothing() -> None:
    """A single block covers the whole matrix."""
    assert phi_null([10]) == pytest.approx(0.0)


def test_empty_and_nonpositive_groups_are_rejected() -> None:
    """Each partition must contain at least one group, all of positive size."""
    with pytest.raises(ValueError):
        phi_null([])
    with pytest.raises(ValueError):
        phi_null([0, 5])


def test_unequal_blocks_match_direct_entry_count() -> None:
    """Count cross-group entries in an explicit mask for an uneven partition."""
    sizes = [1, 3, 7, 2]
    groups = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
    off_block = groups[:, None] != groups[None, :]
    assert phi_null(sizes) == pytest.approx(off_block.double().mean().item())


def test_phi_sep_of_equal_masses_gives_one_minus_inverse_nb() -> None:
    """Equal norms give the same bound at any scale, including named profiles."""
    assert phi_sep([3.0] * 6) == pytest.approx(1.0 - 1.0 / 6)
    assert phi_sep({"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}) == pytest.approx(0.75)


def test_phi_sep_matches_phi_null_when_a_is_proportional_to_p() -> None:
    """The two references agree when diagonal norms scale with group size."""
    sizes = [1, 2, 3, 5, 8, 13]
    for scale in (0.25, 1.0, 3.0):
        block_norms = [scale * p for p in sizes]
        assert phi_sep(block_norms) == pytest.approx(phi_null(sizes))


def test_phi_sep_exact_on_a_rank1_matrix() -> None:
    """A rank-one outer product attains the diagonal-profile bound."""
    torch.manual_seed(0)
    u = torch.randn(10, dtype=torch.float64)
    H = torch.outer(u, u)
    sizes = [3, 3, 4]

    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    block_norms = [
        float(H[s : s + n, s : s + n].norm())
        for s, n in zip(starts, sizes, strict=True)
    ]

    phi_direct = 1.0 - sum(a**2 for a in block_norms) / float(H.norm() ** 2)
    assert phi_sep(block_norms) == pytest.approx(phi_direct, abs=1e-12)


def test_phi_sep_empty_and_negative_are_rejected() -> None:
    """Require a non-empty profile of non-negative norms."""
    with pytest.raises(ValueError):
        phi_sep([])
    with pytest.raises(ValueError):
        phi_sep([-1.0, 2.0])


def test_n_eff_of_one_dominant_block_and_of_equal_blocks() -> None:
    """Concentration in one group and uniform mass give the two limiting counts."""
    assert n_eff([10.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert n_eff([2.0] * 5) == pytest.approx(5.0)


@pytest.mark.parametrize("scale", [1e-180, 1.0, 1e180])
def test_effective_count_matches_both_profile_references(scale: float) -> None:
    """An uneven profile and proportional group sizes give the same effective count."""
    sizes = [1, 2, 4]
    norms = {str(i): scale * p for i, p in enumerate(sizes)}

    weights = torch.tensor(sizes, dtype=torch.float64)
    shares = weights / weights.sum()
    count = 1.0 / shares.square().sum().item()
    assert n_eff(norms) == pytest.approx(count)
    assert n_eff(sizes) == pytest.approx(count)

    assert phi_sep(norms) == pytest.approx(1.0 - 1.0 / count)
    assert phi_null(sizes) == pytest.approx(1.0 - 1.0 / count)


def test_effective_count_of_squared_norms_uses_diagonal_mass() -> None:
    """Squared diagonal-block shares count groups by their share of ||D||²."""
    norms = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64)
    mass = norms.square() / norms.square().sum()
    expected = 1.0 / mass.square().sum().item()

    assert n_eff_squared_norms(norms.tolist()) == pytest.approx(expected)
    assert n_eff_squared_norms(norms.tolist()) != pytest.approx(n_eff(norms.tolist()))


@pytest.mark.parametrize("values", [[0.0, 0.0], [1.0, float("nan")], [float("inf")]])
def test_profile_requires_positive_finite_mass(values: list[float]) -> None:
    """Reject invalid total mass when computing the reference fraction or effective count."""
    with pytest.raises(ValueError):
        n_eff(values)

    with pytest.raises(ValueError):
        phi_sep(values)
    with pytest.raises(ValueError):
        n_eff_squared_norms(values)


def test_n_eff_empty_and_negative_are_rejected() -> None:
    """Effective block counts require a non-empty profile of non-negative norms."""
    with pytest.raises(ValueError):
        n_eff([])
    with pytest.raises(ValueError):
        n_eff([-1.0, 2.0])


def test_rank1_phi_of_an_evenly_spread_vector() -> None:
    """Equal vector mass in two groups leaves half the squared norm off block."""
    u = torch.tensor([1.0, 1.0, 1.0, 1.0])
    assert phi_rank1(u, [2, 2]) == pytest.approx(0.5)


def test_rank1_phi_of_a_vector_inside_one_group() -> None:
    """A direction supported on a single group has zero off-block mass."""
    u = torch.tensor([3.0, 4.0, 0.0, 0.0])
    assert phi_rank1(u, [2, 2]) == pytest.approx(0.0)


class _RankOneHessianModel(nn.Module):
    """A linear predictor with two parameter groups and a rank-one squared-loss Hessian."""

    def __init__(self, d1: int, d2: int) -> None:
        """Allocate separate bias-free weights for each set of features."""
        super().__init__()
        self.block1 = nn.Linear(d1, 1, bias=False)
        self.block2 = nn.Linear(d2, 1, bias=False)
        self._d1 = d1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Sum the contributions of the two feature blocks."""
        return self.block1(x[:, : self._d1]) + self.block2(x[:, self._d1 :])

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Preserve the order of the input slices in the parameter vector."""
        return {
            "block1": list(self.block1.parameters()),
            "block2": list(self.block2.parameters()),
        }


class _HalfSquaredLoss(nn.Module):
    """The half squared error has unit curvature in prediction space."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return half the sum of squared errors over the batch."""
        return 0.5 * (pred - target).pow(2).sum()


def test_rank1_phi_matches_the_estimator_on_a_rank_one_hessian() -> None:
    """Compare a block estimate with the formula for the recovered eigendirection."""
    torch.manual_seed(0)

    d1, d2 = 3, 5
    model = _RankOneHessianModel(d1, d2)
    model.eval()
    x = torch.randn(1, d1 + d2)
    y = torch.zeros(1, 1)

    out = measure_phi(model, x, y, _HalfSquaredLoss(), n_probes=20000, with_rank1=True)
    assert out["phi"] == pytest.approx(out["phi_rank1"], abs=0.02)


def test_with_rank1_false_leaves_the_report_unchanged() -> None:
    """Disabling the optional eigenvector calculation preserves the default block report."""
    d1, d2 = 3, 5
    model = _RankOneHessianModel(d1, d2)

    model.eval()
    x = torch.randn(1, d1 + d2)
    y = torch.zeros(1, 1)
    loss_fn = _HalfSquaredLoss()

    torch.manual_seed(3)
    baseline = measure_phi(model, x, y, loss_fn, n_probes=50)
    torch.manual_seed(3)
    explicit = measure_phi(model, x, y, loss_fn, n_probes=50, with_rank1=False)

    assert explicit == baseline
    assert "phi_rank1" not in explicit


def test_generator_passthrough_is_independent_of_the_global_rng_position() -> None:
    """An explicit generator isolates the estimate from other random draws."""
    d1, d2 = 3, 5
    model = _RankOneHessianModel(d1, d2)

    model.eval()
    x = torch.randn(1, d1 + d2)
    y = torch.zeros(1, 1)
    loss_fn = _HalfSquaredLoss()

    torch.manual_seed(1)
    gen1 = torch.Generator().manual_seed(123)
    out1 = measure_phi(model, x, y, loss_fn, n_probes=20, generator=gen1)

    torch.manual_seed(999)
    gen2 = torch.Generator().manual_seed(123)
    out2 = measure_phi(model, x, y, loss_fn, n_probes=20, generator=gen2)

    assert out1 == out2
