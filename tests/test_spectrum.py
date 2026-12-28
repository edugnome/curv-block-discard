"""Compare matrix-free eigenvalue, norm and conditioning estimates with dense spectra."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import pytest
import torch
from torch import Tensor

from off_block_hessian.hessian import spectrum as sp

_DEVICE = torch.device("cpu")
_LAMBDAS = [1e-2, 1e-1]
_N_ITER = 500


def _dense_symmetric(eigs: Tensor, seed: int) -> Tensor:
    """Rotate the prescribed diagonal in FP64, then store a dense FP32 operator."""
    gen = torch.Generator().manual_seed(seed)
    n = eigs.numel()
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return (q @ torch.diag(eigs.to(torch.float64)) @ q.T).to(torch.float32)


def _hvp_of(a: Tensor) -> Callable[[Tensor], Tensor]:
    """Expose the dense reference to the estimator through matrix-vector products alone."""
    return lambda z: a @ z


def _gen(seed: int = 0) -> torch.Generator:
    """Start each stochastic calculation from a local generator."""
    return torch.Generator(device=_DEVICE).manual_seed(seed)


def _assert_rel(est: float, true: float, tol: float, what: str) -> None:
    """Bound the error relative to the reference, with a floor at zero."""
    assert abs(est - true) <= tol * max(abs(true), 1e-12), f"{what}: {est} != {true}"


_SPECTRA = {
    "indefinite": torch.linspace(-1.0, 2.0, 40),
    "psd": torch.linspace(0.1, 3.0, 40),
    "negative_definite": torch.linspace(-3.0, -0.1, 40),
}

_SPECTRA["symmetric"] = torch.linspace(-2.0, 2.0, 40)


def test_power_iterations_match_eigvalsh() -> None:
    """Both algebraic extremes and the spectral norm agree with dense diagonalisation."""

    for name, eigs in _SPECTRA.items():
        a = _dense_symmetric(eigs, seed=1)
        true = torch.linalg.eigvalsh(a.double())
        hvp = _hvp_of(a)
        n = a.shape[0]

        sigma = sp.spectral_norm_power(hvp, n, _N_ITER, _DEVICE, generator=_gen())
        _assert_rel(sigma, true.abs().max().item(), 1e-3, f"{name}: sigma")

        lam_max = sp.lambda_max_power(
            hvp, n, _N_ITER, _DEVICE, shift=sigma, generator=_gen()
        )
        _assert_rel(lam_max, true.max().item(), 1e-3, f"{name}: lambda_max")

        lam_min = sp.lambda_min_power(
            hvp, n, _N_ITER, _DEVICE, shift=sigma, generator=_gen()
        )
        _assert_rel(lam_min, true.min().item(), 1e-3, f"{name}: lambda_min")

        s, mx, mn = sp.extreme_eigenvalues(hvp, n, _N_ITER, _DEVICE, generator=_gen())
        _assert_rel(s, true.abs().max().item(), 1e-3, f"{name}: sigma (combined)")
        _assert_rel(mx, true.max().item(), 1e-3, f"{name}: lambda_max (combined)")
        _assert_rel(mn, true.min().item(), 1e-3, f"{name}: lambda_min (combined)")


def test_large_shifts_preserve_extreme_eigenvalues() -> None:
    """Sufficient positive shifts recover the same extremes after convergence."""
    a = _dense_symmetric(_SPECTRA["indefinite"], seed=2)
    true = torch.linalg.eigvalsh(a.double())
    n = a.shape[0]

    for shift in (2.0, 5.0, 20.0):
        mx = sp.lambda_max_power(
            _hvp_of(a), n, _N_ITER * 4, _DEVICE, shift=shift, generator=_gen()
        )

        mn = sp.lambda_min_power(
            _hvp_of(a), n, _N_ITER * 4, _DEVICE, shift=shift, generator=_gen()
        )
        _assert_rel(mx, true.max().item(), 1e-3, f"shift {shift}: lambda_max")
        _assert_rel(mn, true.min().item(), 1e-3, f"shift {shift}: lambda_min")


def test_power_iteration_on_zero_operator() -> None:
    """A vanishing first product gives zero curvature and preserves a unit iterate."""
    zero = torch.zeros(6, 6)

    assert sp.spectral_norm_power(_hvp_of(zero), 6, 5, _DEVICE, generator=_gen()) == 0.0
    sigma, mx, mn = sp.extreme_eigenvalues(
        _hvp_of(zero), 6, 5, _DEVICE, generator=_gen()
    )

    assert sigma == 0.0 and mx == 0.0 and mn == 0.0
    lam, v = sp.lambda_max_eigenpair(
        _hvp_of(zero), 6, 5, _DEVICE, shift=0.0, generator=_gen()
    )
    assert lam == 0.0 and math.isclose(v.norm().item(), 1.0, rel_tol=1e-6)


def test_lambda_max_eigenpair_returns_the_top_eigenvector() -> None:
    """Check the Rayleigh quotient and residual of the estimated top eigenvector."""
    for name, eigs in _SPECTRA.items():
        a = _dense_symmetric(eigs, seed=4)

        true = torch.linalg.eigvalsh(a.double())
        n = a.shape[0]
        sigma = sp.spectral_norm_power(
            _hvp_of(a), n, _N_ITER, _DEVICE, generator=_gen()
        )

        lam, v = sp.lambda_max_eigenpair(
            _hvp_of(a), n, _N_ITER, _DEVICE, shift=sigma, generator=_gen()
        )

        assert lam == sp.lambda_max_power(
            _hvp_of(a), n, _N_ITER, _DEVICE, shift=sigma, generator=_gen()
        ), f"{name}: the two power estimates must agree"
        assert math.isclose(v.norm().item(), 1.0, rel_tol=1e-5), f"{name}: unit"

        _assert_rel(v.dot(a @ v).item(), true.max().item(), 1e-3, f"{name}: v.Av")
        residual = (a @ v - true.max().item() * v).norm().item()
        assert residual <= 1e-2 * true.abs().max().item(), f"{name}: A v = lambda v"


def test_hutchinson_exact_on_diagonal_and_close_on_dense() -> None:
    """The squared norm estimate is exact on a diagonal and converges on a dense matrix."""
    diag = torch.tensor([3.0, -1.0, 0.5, 0.0, 2.0])
    a = torch.diag(diag)
    est = sp.hutchinson_frob_sq(_hvp_of(a), 5, 3, _DEVICE, generator=_gen())
    assert math.isclose(est, (diag**2).sum().item(), rel_tol=1e-5), est

    dense = _dense_symmetric(_SPECTRA["indefinite"], seed=3)
    true = (dense**2).sum().item()
    est = sp.hutchinson_frob_sq(_hvp_of(dense), 40, 4000, _DEVICE, generator=_gen())
    assert abs(est - true) <= 0.1 * true, f"{est} vs {true}"


def test_damping_keys_round_trip() -> None:
    """The numeric keys recover the damping values used in the computation."""
    dampings = [*_LAMBDAS, 1.0, 0.125]
    result = sp.conditioning_from_extremes(2.0, 1.0, 2.0, 5.0, dampings)
    assert [float(key) for key in result["kappa"]] == dampings

    for damping in dampings:
        ratio = result["kappa"][sp.lambda_key(damping)]
        assert ratio == pytest.approx((2.0 + damping) / (1.0 + damping))


def test_conditioning_from_extremes_kappa_rule_and_stable_rank() -> None:
    """Non-positive shifted minima give infinity, while zero norm leaves rank undefined."""
    low, high = map(sp.lambda_key, _LAMBDAS)
    rec = sp.conditioning_from_extremes(2.0, -0.05, 2.0, 8.0, _LAMBDAS)

    assert math.isinf(rec["kappa"][low]), "lambda_min + 0.01 < 0 -> inf"
    assert math.isclose(rec["kappa"][high], 2.1 / 0.05), "damped ratio"
    assert math.isclose(rec["stable_rank"], 8.0 / 4.0), "||A||_F^2 / ||A||_2^2"
    assert rec["lambda_max"] == rec["sigma"] == 2.0
    assert rec["lambda_min"] == -0.05 and rec["frob_sq"] == 8.0

    boundary = sp.conditioning_from_extremes(1.0, -0.01, 1.0, 1.0, _LAMBDAS)
    assert math.isinf(boundary["kappa"][low]), "lambda_min + lambda == 0 -> inf"
    assert math.isclose(boundary["kappa"][high], 1.1 / 0.09)

    psd = sp.conditioning_from_extremes(3.0, 0.5, 3.0, 12.0, _LAMBDAS)
    assert math.isclose(psd["kappa"][low], 3.01 / 0.51)
    assert math.isclose(psd["kappa"][high], 3.1 / 0.6)

    zero = sp.conditioning_from_extremes(0.0, 0.0, 0.0, 0.0, _LAMBDAS)
    assert math.isnan(zero["stable_rank"]), "D undefined for a zero operator"
    assert math.isclose(zero["kappa"][high], 1.0)


def test_conditioning_from_spectrum() -> None:
    """Count negative eigenvalues relative to spectral scale and reject empty spectra."""
    low, high = map(sp.lambda_key, _LAMBDAS)
    eigs = torch.tensor([-1.0, 0.0, 0.5, 2.0])
    rec = sp.conditioning_from_spectrum(eigs, _LAMBDAS)

    assert rec["lambda_max"] == 2.0 and rec["lambda_min"] == -1.0
    assert rec["sigma"] == 2.0 and math.isclose(rec["frob_sq"], 5.25)
    assert math.isclose(rec["stable_rank"], 5.25 / 4.0)
    assert math.isclose(rec["neg_frac"], 0.25)
    assert math.isinf(rec["kappa"][low]) and math.isinf(rec["kappa"][high])

    for negative, expected in [(-1e-12, 0.0), (-1e-6, 0.5)]:
        pair = torch.tensor([negative, 1.0])
        assert sp.conditioning_from_spectrum(pair, _LAMBDAS)["neg_frac"] == expected

    assert sp.conditioning_from_spectrum(torch.zeros(3), _LAMBDAS)["neg_frac"] == 0.0
    with pytest.raises(ValueError):
        sp.conditioning_from_spectrum(torch.zeros(0), _LAMBDAS)


def _conditioning(a: Tensor, n_iter: int, n_probes: int) -> dict:
    """Use a fixed start and probe generator for each dense operator."""

    inputs = _hvp_of(a), a.shape[0], _LAMBDAS
    return sp.matrix_free_conditioning(
        *inputs, n_iter=n_iter, n_probes=n_probes, device=_DEVICE, generator=_gen()
    )


def test_matrix_free_matches_exact_on_dense_operator() -> None:
    """Compare the available matrix-free diagnostics with their dense equivalents."""
    for name in ("psd", "indefinite"):
        a = _dense_symmetric(_SPECTRA[name], seed=4)

        exact = sp.conditioning_from_spectrum(
            torch.linalg.eigvalsh(a.double()), _LAMBDAS
        )
        est = _conditioning(a, n_iter=_N_ITER, n_probes=4000)

        assert "neg_frac" not in est, "the spectrum is never formed"
        for key in ("lambda_max", "lambda_min", "sigma"):
            _assert_rel(est[key], exact[key], 1e-3, f"{name}: {key}")
        for lam in _LAMBDAS:
            k = sp.lambda_key(lam)

            if math.isinf(exact["kappa"][k]):
                assert math.isinf(est["kappa"][k]), f"{name}: kappa_{k} must be inf"
            else:
                _assert_rel(est["kappa"][k], exact["kappa"][k], 1e-2, f"kappa_{k}")
        _assert_rel(est["stable_rank"], exact["stable_rank"], 0.1, f"{name}: D")


_BIG = 200
_LANCZOS_SEED = 5
_RITZ_TOL = 2e-2

_LANCZOS_SPECTRA = {
    "psd_bulk": torch.linspace(0.01, 5.0, _BIG),
    "negative_dominant": torch.linspace(-50.0, 1.0, _BIG),
}

_LANCZOS_SPECTRA["near_zero_bulk"] = torch.cat(
    [torch.linspace(-1e-4, 1e-4, _BIG - 2), torch.tensor([1.0, -500.0])]
)

_LANCZOS_SPECTRA["degenerate_top"] = torch.cat(
    [torch.linspace(-1.0, 2.0, _BIG - 2), torch.tensor([3.0, 3.0 - 1e-6])]
)


def _rayleigh_of(a: Tensor, v: Tensor) -> float:
    """Measure the directional curvature directly with the dense operator."""
    return v.dot(a @ v).item() / v.dot(v).item()


def _eigenvectors(a: Tensor) -> Tensor:
    """Diagonalise the reference in FP64 and return directions in the operator dtype."""
    return torch.linalg.eigh(a.double()).eigenvectors.to(torch.float32)


def test_extreme_ritz_matches_eigvalsh_on_reference_spectra() -> None:
    """Both Ritz extremes approximate the dense ones from inside the spectral range."""
    for name, eigs in _LANCZOS_SPECTRA.items():
        a = _dense_symmetric(eigs, seed=_LANCZOS_SEED)
        true = torch.linalg.eigvalsh(a.double())

        ritz = sp.extreme_ritz(
            _hvp_of(a), _BIG, sp.DEFAULT_LANCZOS_ITER, _DEVICE, generator=_gen()
        )
        _assert_rel(ritz.lambda_max, true.max().item(), _RITZ_TOL, f"{name}: max")
        _assert_rel(ritz.lambda_min, true.min().item(), _RITZ_TOL, f"{name}: min")

        _assert_rel(ritz.sigma, true.abs().max().item(), _RITZ_TOL, f"{name}: sigma")
        assert ritz.converged, f"{name}: 60 steps resolve both ends"
        assert ritz.n_iter_used == sp.DEFAULT_LANCZOS_ITER, name
        assert ritz.n_hvp == sp.DEFAULT_LANCZOS_ITER, f"{name}: one HVP per step"
        assert ritz.eigenvector is None, f"{name}: no vector unless asked"

        slack = max(ritz.residual_max, ritz.residual_min, 1e-5 * ritz.sigma)
        assert ritz.ritz_max <= true.max().item() + slack, f"{name}: max from below"
        assert ritz.ritz_min >= true.min().item() - slack, f"{name}: min from above"


def test_lanczos_resolves_positive_extreme_with_near_zero_bulk() -> None:
    """A large shift slows power iteration when most eigenvalues are near zero."""
    a = _dense_symmetric(_LANCZOS_SPECTRA["near_zero_bulk"], seed=_LANCZOS_SEED)
    true = torch.linalg.eigvalsh(a.double())
    true_max, true_min = true.max().item(), true.min().item()
    hvp = _hvp_of(a)

    lanczos = sp.extreme_ritz(
        hvp, _BIG, sp.DEFAULT_LANCZOS_ITER, _DEVICE, generator=_gen()
    )

    _assert_rel(lanczos.lambda_max, true_max, _RITZ_TOL, "Lanczos lambda_max")
    _assert_rel(lanczos.lambda_min, true_min, _RITZ_TOL, "Lanczos lambda_min")
    lanczos_err = abs(lanczos.lambda_max - true_max) / abs(true_max)

    sigma = sp.spectral_norm_power(hvp, _BIG, 20, _DEVICE, generator=_gen())
    power_max = sp.lambda_max_power(
        hvp, _BIG, 20, _DEVICE, shift=sigma, generator=_gen()
    )

    power_min = sp.lambda_min_power(
        hvp, _BIG, 20, _DEVICE, shift=sigma, generator=_gen()
    )
    _assert_rel(sigma, abs(true_min), 1e-3, "sigma: the dominant end is found")
    _assert_rel(power_min, true_min, 1e-3, "lambda_min: the dominant end is found")

    assert power_max <= 1e-2 * true_max, (power_max, true_max)
    power_err = abs(power_max - true_max) / abs(true_max)

    assert power_err >= 50 * max(lanczos_err, 1e-6), (power_err, lanczos_err)

    vectors = _eigenvectors(a)
    mixed = 0.3 * vectors[:, -1] + math.sqrt(1.0 - 0.09) * vectors[:, _BIG // 2]
    measured = _rayleigh_of(a, mixed)
    assert measured > power_max, "the shifted iteration misses a measured curvature"
    assert lanczos.lambda_max >= measured, "Lanczos respects the bound"


def test_candidate_floor_never_below_a_supplied_direction() -> None:
    """Candidate quotients bound the reported extremes even in a short Lanczos run."""
    a = _dense_symmetric(_LANCZOS_SPECTRA["near_zero_bulk"], seed=_LANCZOS_SEED)

    hvp = _hvp_of(a)
    vectors = _eigenvectors(a)
    mixed = 0.3 * vectors[:, -1] + math.sqrt(1.0 - 0.09) * vectors[:, _BIG // 2]
    bottom = vectors[:, 0]
    up, down = _rayleigh_of(a, mixed), _rayleigh_of(a, bottom)

    estimate = partial(
        sp.extreme_ritz, candidates=[mixed, bottom], with_eigenvector=True
    )
    for n_iter in (1, 2, 3, 8):
        ritz = estimate(hvp, _BIG, n_iter, _DEVICE, generator=_gen())

        assert ritz.lambda_max >= up - 1e-6, (n_iter, ritz.lambda_max, up)
        assert ritz.lambda_min <= down + 1e-6, (n_iter, ritz.lambda_min, down)
        assert ritz.quotients == pytest.approx((up, down), rel=1e-6)

        assert ritz.lambda_max >= ritz.ritz_max and ritz.lambda_min <= ritz.ritz_min
        assert ritz.sigma == max(abs(ritz.lambda_max), abs(ritz.lambda_min))
        assert ritz.n_hvp >= ritz.n_iter_used + 2
        vec = ritz.eigenvector

        assert vec is not None and math.isclose(vec.norm().item(), 1.0, rel_tol=1e-5)
        slack = max(ritz.residual_max, 1e-4 * abs(ritz.lambda_max))
        assert _rayleigh_of(a, vec) >= ritz.lambda_max - slack, n_iter
        assert ritz.eigenvector_quotient is not None
        assert ritz.lambda_max >= ritz.eigenvector_quotient, n_iter


def test_extreme_ritz_reports_convergence_only_when_the_residual_is_small() -> None:
    """An unresolved extreme prevents the joint convergence flag."""
    for name in ("psd_bulk", "negative_dominant", "degenerate_top"):
        a = _dense_symmetric(_LANCZOS_SPECTRA[name], seed=_LANCZOS_SEED)
        capped = sp.extreme_ritz(_hvp_of(a), _BIG, 3, _DEVICE, generator=_gen())
        assert capped.n_iter_used == 3, name

        assert not capped.converged, f"{name}: 3 steps cannot resolve this"
        assert capped.residual_max > 0.0 and capped.residual_min > 0.0, name
        assert sp.extreme_ritz(
            _hvp_of(a), _BIG, sp.DEFAULT_LANCZOS_ITER, _DEVICE, generator=_gen()
        ).converged, name


def test_top_ritz_vector_is_reconstructed_by_a_second_pass() -> None:
    """Compare reconstructed and refined Rayleigh quotients with the top Ritz value."""
    for name, eigs in _LANCZOS_SPECTRA.items():
        a = _dense_symmetric(eigs, seed=_LANCZOS_SEED)

        inputs = _hvp_of(a), _BIG, sp.DEFAULT_LANCZOS_ITER, _DEVICE
        ritz = sp.extreme_ritz(*inputs, generator=_gen(), with_eigenvector=True)

        vec = ritz.eigenvector
        assert vec is not None
        assert math.isclose(vec.norm().item(), 1.0, rel_tol=1e-5), f"{name}: unit"
        quotient = _rayleigh_of(a, vec)
        slack = max(ritz.residual_max, 1e-4 * ritz.sigma)

        assert quotient >= ritz.ritz_max - slack, (name, quotient, ritz.ritz_max)
        _assert_rel(quotient, ritz.ritz_max, _RITZ_TOL, f"{name}: v^T A v = theta_1")
        assert ritz.n_hvp == 2 * sp.DEFAULT_LANCZOS_ITER + sp.DEFAULT_RITZ_REFINE, (
            f"{name}: replay, refinement and the final Rayleigh quotient"
        )

        assert ritz.eigenvector_quotient is not None
        assert math.isclose(ritz.eigenvector_quotient, quotient, rel_tol=1e-5), name
        assert ritz.lambda_max >= ritz.eigenvector_quotient, f"{name}: exact floor"

        bare = sp.extreme_ritz(
            *inputs, generator=_gen(), with_eigenvector=True, n_refine=0
        )

        assert bare.n_hvp == 2 * sp.DEFAULT_LANCZOS_ITER, f"{name}: no refinement"
        assert bare.eigenvector is not None
        assert quotient >= _rayleigh_of(a, bare.eigenvector) - slack, name
        assert ritz.lambda_max >= bare.lambda_max, name


@pytest.mark.parametrize("n, outlier, seed, refine", [(16, -100, 12, 0), (64, -1e4, 6, 10)])
def test_ritz_direction_with_a_large_negative_outlier(
    n: int, outlier: float, seed: int, refine: int
) -> None:
    """Resolve the positive end in FP32, measuring the returned direction in FP64."""

    diagonal = torch.linspace(-1.0, 1.0, n, dtype=torch.float32)
    diagonal[0] = outlier
    generator = _gen(seed)
    start = torch.randn(n, generator=generator) if not refine else None

    ritz = sp.extreme_ritz(
        diagonal.mul, n, 60, _DEVICE, start=start, generator=generator,
        with_eigenvector=True, n_refine=refine,
    )

    reference = _gen(seed)
    torch.randn(n, generator=reference)
    assert torch.equal(generator.get_state(), reference.get_state())
    assert ritz.converged and ritz.eigenvector is not None

    top = diagonal.max().item()
    assert ritz.ritz_max == pytest.approx(top, abs=1e-3)
    assert ritz.lambda_max == pytest.approx(top, abs=2e-3)
    assert ritz.lambda_min == pytest.approx(outlier, rel=1e-5)
    assert ritz.sigma == pytest.approx(abs(outlier), rel=1e-5)

    v = ritz.eigenvector.double()
    assert v.norm().item() == pytest.approx(1.0, rel=1e-6)
    quotient = (v @ (diagonal * v) / (v @ v)).item()

    assert ritz.eigenvector_quotient == pytest.approx(quotient, abs=1e-6)
    assert quotient == pytest.approx(top, abs=1e-3)
    assert ((diagonal - top) * v).norm().item() < 0.02


@pytest.mark.parametrize("scale", [1e-25, 1e-8, 1.0, 1e25])
def test_candidate_direction_is_independent_of_scale(scale: float) -> None:
    """Recover the missing negative maximum even at extreme candidate scales."""
    diagonal = torch.tensor([-3.0, -1.0, -5.0])
    start, best, bottom = torch.eye(3)

    ritz = sp.extreme_ritz(
        diagonal.mul, 3, 3, _DEVICE, start=start,
        candidates=[scale * best, bottom], with_eigenvector=True, n_refine=0,
    )

    assert ritz.quotients == pytest.approx((-1.0, -5.0))
    assert (ritz.lambda_max, ritz.lambda_min, ritz.sigma) == (-1.0, -5.0, 5.0)
    assert ritz.eigenvector is not None
    torch.testing.assert_close(ritz.eigenvector.abs(), best)
    assert ritz.eigenvector_quotient == pytest.approx(-1.0)


@pytest.mark.parametrize("entry", [0.0, math.nan, math.inf])
def test_undefined_lanczos_directions_are_rejected(entry: float) -> None:
    """Reject zero and non-finite vectors as Lanczos starts and Ritz candidates."""
    diagonal = torch.tensor([-1.0, -2.0])
    invalid = torch.tensor([entry, 0.0])

    args = diagonal.mul, 2, 2, _DEVICE
    with pytest.raises(ValueError):
        sp.lanczos_tridiagonal(*args, start=invalid)
    with pytest.raises(ValueError):
        sp.extreme_ritz(*args, start=invalid)

    with pytest.raises(ValueError):
        sp.extreme_ritz(
            *args, start=torch.ones(2), candidates=[invalid], with_eigenvector=True
        )


@pytest.mark.parametrize("eigenvalue", [-2.0, 0.0, 1.0])
def test_ritz_breakdown_counts_actual_products(eigenvalue: float) -> None:
    """Breakdown in either pass or the shifted iteration leaves a valid unit vector."""
    calls = 0

    def apply(v: Tensor) -> Tensor:
        """Return the input itself for the identity operator."""
        nonlocal calls
        calls += 1
        return v if eigenvalue == 1.0 else eigenvalue * v

    ritz = sp.extreme_ritz(
        apply, 3, 3, _DEVICE, start=torch.tensor([0.0, 2.0, 0.0]),
        with_eigenvector=True, n_refine=5,
    )

    assert ritz.n_iter_used == 1 and ritz.converged
    assert ritz.n_hvp == calls
    assert ritz.lambda_max == ritz.lambda_min == eigenvalue
    assert ritz.eigenvector is not None and ritz.eigenvector.norm().item() == 1.0
    assert ritz.eigenvector_quotient == eigenvalue


def test_lanczos_tridiagonal_coefficients_start_and_breakdown() -> None:
    """Check FP64 coefficients, fixed starts, iteration limits and early termination.

    Use FP64 vectors to limit rounding error and resolve the vanishing
    recurrence residual in an exact invariant subspace.
    """
    a = _dense_symmetric(_LANCZOS_SPECTRA["psd_bulk"], seed=_LANCZOS_SEED)
    alpha, beta, used = sp.lanczos_tridiagonal(
        _hvp_of(a), _BIG, 12, _DEVICE, generator=_gen()
    )

    assert used == 12 and alpha.shape == beta.shape == (12,)
    assert alpha.dtype == beta.dtype == torch.float64
    assert (beta > 0).all(), "no breakdown on a full-rank bulk"

    start = _fixed_unit(_BIG)
    first = sp.lanczos_tridiagonal(_hvp_of(a), _BIG, 6, _DEVICE, start=start)
    second = sp.lanczos_tridiagonal(_hvp_of(a), _BIG, 6, _DEVICE, start=start)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])

    _, _, used = sp.lanczos_tridiagonal(
        _hvp_of(a), _BIG, 10 * _BIG, _DEVICE, generator=_gen()
    )
    assert used <= _BIG, "never more steps than the dimension"

    a64 = torch.diag(torch.linspace(-2.0, 4.0, 50, dtype=torch.float64))

    unit = torch.zeros(50, dtype=torch.float64)
    unit[-1] = 1.0
    alpha, beta, used = sp.lanczos_tridiagonal(
        _hvp_of(a64), 50, 20, _DEVICE, start=unit
    )

    assert used == 1, "breakdown at the first step"
    _assert_rel(alpha[0].item(), 4.0, 1e-12, "alpha_1 = the eigenvalue")
    assert beta[0].item() <= 1e-12

    v = _fixed_unit(50, seed=7).to(torch.float64)

    rank_one = 3.0 * torch.outer(v, v)
    q1 = _fixed_unit(50, seed=8).to(torch.float64)
    alpha, beta, used = sp.lanczos_tridiagonal(
        _hvp_of(rank_one), 50, 20, _DEVICE, start=q1
    )

    assert used == 2, f"a rank-one Krylov space is 2-dimensional, not {used}"
    ritz = sp.extreme_ritz(
        _hvp_of(rank_one), 50, 20, _DEVICE, generator=_gen(), start=q1
    )

    assert ritz.n_iter_used == 2 and ritz.converged, "an exact invariant subspace"
    _assert_rel(ritz.lambda_max, 3.0, 1e-6, "rank-one lambda_max")
    assert abs(ritz.lambda_min) <= 1e-6, "and 0 on the orthogonal complement"

    zero = torch.zeros(6, 6)
    ritz = sp.extreme_ritz(_hvp_of(zero), 6, 5, _DEVICE, generator=_gen())
    assert (ritz.lambda_max, ritz.lambda_min, ritz.sigma) == (0.0, 0.0, 0.0)
    assert ritz.n_iter_used == 1 and ritz.n_hvp == 1 and ritz.converged


def _fixed_unit(dim: int, seed: int = 11) -> Tensor:
    """Generate a reproducible FP32 direction for the recurrence."""
    v = torch.randn(dim, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


def test_extreme_eigenvalues_and_matrix_free_run_on_lanczos() -> None:
    """Compare the public summaries with the same Ritz estimates and the dense spectrum."""
    a = _dense_symmetric(_LANCZOS_SPECTRA["near_zero_bulk"], seed=_LANCZOS_SEED)
    ritz = sp.extreme_ritz(_hvp_of(a), _BIG, 40, _DEVICE, generator=_gen())

    assert sp.extreme_eigenvalues(_hvp_of(a), _BIG, 40, _DEVICE, generator=_gen()) == (
        ritz.sigma,
        ritz.lambda_max,
        ritz.lambda_min,
    )

    est = _conditioning(a, n_iter=40, n_probes=8)
    exact = sp.conditioning_from_spectrum(torch.linalg.eigvalsh(a.double()), _LAMBDAS)

    for key in ("lambda_max", "lambda_min", "sigma"):
        _assert_rel(est[key], exact[key], _RITZ_TOL, key)
    assert est["n_iter_used"] == 40 and est["converged"] is True
    assert est["residual_max"] >= 0.0 and est["residual_min"] >= 0.0
    assert "neg_frac" not in est
