"""Compare reduced corrections and safeguards with dense random quadratics."""

import math
from dataclasses import dataclass
from itertools import combinations

import pytest
import torch
from torch import Generator, Tensor

from off_block_hessian.corrections import CoupleFacOptimizer, CoupleFacOverlay
from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.safeguard import TrustRegionSafeguard

_DTYPE = torch.float64
_DAMPING = float(CoupleFacOverlay().damping)
Ranges = dict[str, slice]
Example = tuple[Tensor, Tensor, Ranges]
Pair = tuple[str, str]


def _spd(n: int, gen: Generator) -> Tensor:
    """Draw a positive definite diagonal block with eigenvalues at least one."""
    a = torch.randn(n, n, dtype=_DTYPE, generator=gen)
    return a @ a.T / n + torch.eye(n, dtype=_DTYPE)


def _build_quadratic(
    sizes: list[int], coupling_scale: float, gen: Generator, *, make_pd: bool = True
) -> Example:
    """Draw a symmetric block Hessian, optionally shifting it to positive definiteness."""

    p = sum(sizes)
    h = torch.zeros(p, p, dtype=_DTYPE)
    ranges: Ranges = {}
    offset = 0

    for i, size in enumerate(sizes):
        sl = slice(offset, offset + size)
        ranges[str(i)] = sl
        h[sl, sl] = _spd(size, gen)
        offset += size

    for i, j in combinations(range(len(sizes)), 2):
        a, b = ranges[str(i)], ranges[str(j)]
        block = torch.randn(sizes[i], sizes[j], dtype=_DTYPE, generator=gen)
        h[a, b] = coupling_scale * block
        h[b, a] = h[a, b].T

    h = 0.5 * (h + h.T)
    if make_pd:
        lo = torch.linalg.eigvalsh(h)[0].item()
        if lo <= 1e-3:
            h = h + (1e-3 - lo) * torch.eye(p, dtype=_DTYPE)

    g = torch.randn(p, dtype=_DTYPE, generator=gen)
    return g, h, ranges


@dataclass
class _ExactKFAC:
    """Provide exact block Newton solves as a stand-in for the Fisher preconditioner."""

    _h: Tensor
    _ranges: Ranges

    def base_direction(self, grad: Tensor) -> Tensor:
        """Solve the independent diagonal blocks of the quadratic."""
        d0 = torch.zeros_like(grad)
        for sl in self._ranges.values():
            d0[sl] = torch.linalg.solve(self._h[sl, sl], -grad[sl])
        return d0

    def block_ranges(self) -> Ranges:
        """Use the block partition used to generate the Hessian."""
        return self._ranges


@dataclass
class _Products:
    """Count Hessian products to check when proposals incur extra work."""

    h: Tensor
    calls: int = 0

    def __call__(self, vector: Tensor) -> Tensor:
        """Apply the full matrix once."""
        self.calls += 1
        return self.h @ vector


def _hvp_of(h: Tensor) -> _Products:
    """Expose the dense matrix as a fresh product oracle."""
    return _Products(h)


def _model(g: Tensor, h: Tensor, d: Tensor, damping: float = _DAMPING) -> float:
    """Evaluate the damped quadratic directly at the supplied step."""
    return (g.dot(d) + 0.5 * d.dot(h @ d) + 0.5 * damping * d.dot(d)).item()


def _coupling(h: Tensor, ranges: Ranges) -> dict[tuple[str, str], float]:
    """Normalise cross-block Frobenius norms by the two diagonal blocks."""
    result = {}

    for i, j in combinations(ranges, 2):
        a, b = ranges[i], ranges[j]
        scale = (h[a, a].norm().item() * h[b, b].norm().item()) ** 0.5
        result[i, j] = h[a, b].norm().item() / scale

    return result


def test_no_harm_random_quadratics() -> None:
    """Bound the model change and step length for either sign of curvature."""
    for seed in range(20):
        gen = torch.Generator().manual_seed(seed)
        g, h, ranges = _build_quadratic([4, 5, 3], 0.3, gen, make_pd=(seed % 2 == 0))
        opt = CoupleFacOptimizer(provider=_ExactKFAC(h, ranges), tau=0.0)

        d0 = opt.provider.base_direction(g)
        d = opt.compute_direction(
            g, _hvp_of(h), _coupling(h, ranges), refresh=True, generator=gen
        ).direction

        bound = max(1.0, opt.tr_ratio) * d0.norm().item()
        assert _model(g, h, d) <= _model(g, h, d0) + 1e-7
        assert d.norm().item() <= bound + 1e-9


def test_overlay_strict_benefit() -> None:
    """On coupled positive definite problems the proposal improves the model."""
    for seed in range(10):
        gen = torch.Generator().manual_seed(100 + seed)
        g, h, ranges = _build_quadratic([5, 5], 0.7, gen)
        hvp = _hvp_of(h)

        provider = _ExactKFAC(h, ranges)
        overlay = CoupleFacOverlay(rank=2, n_power_iter=12)
        coupling = _coupling(h, ranges)
        selected = overlay.select(coupling, tau=0.0)
        d0 = provider.base_direction(g)

        draws = torch.Generator().manual_seed(3)
        subspace = overlay.build(d0, hvp, ranges, selected, generator=draws)
        d1 = overlay.correct(g, d0, hvp(d0), subspace)

        eye = torch.eye(h.shape[0], dtype=_DTYPE)
        optimum = torch.linalg.solve(h + _DAMPING * eye, -g)
        m1 = _model(g, h, d1)
        assert m1 < _model(g, h, d0) - 1e-6
        assert m1 >= _model(g, h, optimum) - 1e-7

        opt = CoupleFacOptimizer(provider=provider, overlay=overlay, tau=0.0)
        decision = opt.compute_direction(
            g, hvp, coupling, refresh=True, generator=draws.manual_seed(3)
        ).decision

        inside = d1.norm().item() <= opt.tr_ratio * d0.norm().item()
        assert decision.accepted == inside
        assert torch.allclose(decision.direction, d1 if inside else d0, atol=1e-12)


def test_safeguard_rejects_harmful_and_far_steps() -> None:
    """A mirror step fails the model test, a long step the cheaper norm test."""
    gen = torch.Generator().manual_seed(7)
    g, h, ranges = _build_quadratic([4, 4], 0.5, gen)
    hvp = _hvp_of(h)
    sg = TrustRegionSafeguard()

    d0 = _ExactKFAC(h, ranges).base_direction(g)
    hd0 = h @ d0
    harmful = -d0
    assert _model(g, h, harmful) > _model(g, h, d0)

    verdict = sg.accept(g, d0, harmful, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING)
    assert torch.equal(verdict.direction, d0) and not verdict.accepted
    assert abs(verdict.m1 - _model(g, h, harmful)) < 1e-9 and hvp.calls == 1

    far = 3.0 * d0
    verdict = sg.accept(g, d0, far, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING)
    assert torch.equal(verdict.direction, d0) and not verdict.accepted
    assert math.isnan(verdict.m1) and hvp.calls == 1
    assert abs(verdict.norm_d1 - 3.0 * verdict.norm_d0) < 1e-9


def test_safeguard_tiny_ratio_rejects_every_distinct_proposal() -> None:
    """Bypass the norm limit only for the base tensor itself; test that a copy is rejected."""
    gen = torch.Generator().manual_seed(8)
    g, h, ranges = _build_quadratic([4, 4], 0.5, gen)
    hvp = _hvp_of(h)
    sg = TrustRegionSafeguard()

    d0 = _ExactKFAC(h, ranges).base_direction(g)
    hd0 = h @ d0
    for d1 in (0.5 * d0, d0.clone(), 3.0 * d0, torch.linalg.solve(h, -g)):
        verdict = sg.accept(g, d0, d1, hvp, hd0=hd0, tr_ratio=1e-6, damping=_DAMPING)

        assert not verdict.accepted and math.isnan(verdict.m1)
        assert torch.equal(verdict.direction, d0)
    assert hvp.calls == 0

    verdict = sg.accept(g, d0, d0, hvp, hd0=hd0, tr_ratio=1e-6, damping=_DAMPING)
    assert verdict.accepted and verdict.m1 == verdict.m0 and hvp.calls == 0


def test_decision_reports_exact_model_values() -> None:
    """Both reported lengths and model values agree with the dense quadratic."""
    gen = torch.Generator().manual_seed(12)
    g, h, ranges = _build_quadratic([4, 4, 4], 0.2, gen)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=12)
    opt = CoupleFacOptimizer(provider=_ExactKFAC(h, ranges), overlay=overlay, tau=0.0)

    coupling = _coupling(h, ranges)
    d0 = opt.provider.base_direction(g)
    report = opt.compute_direction(g, _hvp_of(h), coupling, refresh=True, generator=gen)
    decision = report.decision

    assert torch.equal(report.d0, d0)
    assert report.n_selected_pairs == len(coupling)
    assert abs(decision.m0 - _model(g, h, d0)) < 1e-6
    assert abs(decision.norm_d0 - d0.norm().item()) < 1e-9

    assert decision.norm_d1 <= opt.tr_ratio * decision.norm_d0
    assert decision.accepted == (decision.m1 <= decision.m0 + opt.safeguard.tol)
    assert decision.accepted

    d1 = report.direction
    assert abs(decision.m1 - _model(g, h, d1)) < 1e-6
    assert abs(decision.norm_d1 - d1.norm().item()) < 1e-9
    assert torch.equal(decision.direction, d1)


def test_decision_outside_trust_ratio_skips_m1() -> None:
    """Reject by length before evaluating a proposal, including on cache reuse."""
    gen = torch.Generator().manual_seed(13)
    g, h, ranges = _build_quadratic([4, 4, 4], 0.7, gen)
    hvp = _hvp_of(h)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=4)

    opt = CoupleFacOptimizer(_ExactKFAC(h, ranges), overlay, tau=0.0, tr_ratio=1.0)

    d0 = opt.provider.base_direction(g)
    report = opt.compute_direction(
        g, hvp, _coupling(h, ranges), refresh=True, generator=gen
    )
    decision = report.decision

    assert not decision.accepted and math.isnan(decision.m1)
    assert decision.norm_d1 > opt.tr_ratio * decision.norm_d0
    assert torch.equal(report.direction, d0) and torch.equal(decision.direction, d0)
    assert abs(decision.m0 - _model(g, h, d0)) < 1e-6

    hvp.calls = 0
    report = opt.compute_direction(g, hvp, {}, refresh=False)
    assert hvp.calls == 1 and not report.decision.accepted
    assert math.isnan(report.decision.m1)


def test_empty_selection_accepts_trivially_on_one_hvp() -> None:
    """Accept the base step with one Hessian product when the pair selection is empty."""
    gen = torch.Generator().manual_seed(14)
    g, h, ranges = _build_quadratic([4, 4, 4], 0.7, gen)
    hvp = _hvp_of(h)
    opt = CoupleFacOptimizer(provider=_ExactKFAC(h, ranges), tau=math.inf)

    d0 = opt.provider.base_direction(g)
    coupling = _coupling(h, ranges)
    report = opt.compute_direction(g, hvp, coupling, refresh=True, generator=gen)
    decision = report.decision

    assert hvp.calls == 1 and report.n_selected_pairs == 0
    assert decision.accepted and decision.m1 == decision.m0
    assert abs(decision.m0 - _model(g, h, d0)) < 1e-6
    assert torch.equal(report.direction, d0) and decision.norm_d1 == decision.norm_d0


def test_select_threshold_and_cap() -> None:
    """Filter strictly above threshold and keep the strongest pairs in stable order."""
    overlay = CoupleFacOverlay(max_pairs=2)
    first, second, third = ("0", "1"), ("0", "2"), ("1", "2")
    coupling = {first: 0.9, second: 0.05, third: 0.5}

    assert overlay.select(coupling, tau=0.1) == [first, third]
    assert overlay.select(coupling, tau=coupling[third]) == [first]
    coupling[second] = coupling[third]
    assert overlay.select(coupling, tau=0) == [first, second]


def _dense_correction(
    g: Tensor, h: Tensor, d0: Tensor, sub: OverlaySubspace, damping: float
) -> Tensor:
    """Compute the full action of a dense spectral inverse on the damped residual."""

    residual = g + h @ d0 + damping * d0
    u, lam, vecs = sub.basis, sub.eigenvalues, sub.eigenvectors
    curvature = lam.abs() + damping
    h_sf_inv = vecs @ torch.diag(1.0 / curvature) @ vecs.T
    return d0 - u @ (h_sf_inv @ (u.T @ residual))


def test_build_and_correct_match_closed_form() -> None:
    """On a positive reduced Hessian, the absolute-value solve equals damped Newton."""
    gen = torch.Generator().manual_seed(31)
    g, h, ranges = _build_quadratic([4, 5, 3], 0.7, gen)
    hvp = _hvp_of(h)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=6)

    d0 = _ExactKFAC(h, ranges).base_direction(g)
    hd0 = hvp(d0)
    selected = overlay.select(_coupling(h, ranges), tau=0.0)
    sub = overlay.build(d0, hvp, ranges, selected, generator=gen)
    assert sub is not None and sub.pairs == tuple(selected)

    u, lam, vecs = sub.basis, sub.eigenvalues, sub.eigenvectors
    k = u.shape[1]
    eye = torch.eye(k, dtype=_DTYPE)
    assert 1 <= k <= len(selected) * (2 + 2 * overlay.rank)
    assert torch.allclose(u.T @ u, eye, atol=1e-10)

    assert lam.shape == (k,) and vecs.shape == (k, k)
    assert torch.all(lam[:-1] <= lam[1:])
    assert torch.allclose(vecs.T @ vecs, eye, atol=1e-10)
    assert torch.allclose(sub.reduced, u.T @ h @ u, atol=1e-10)
    assert torch.allclose(sub.reduced, sub.reduced.T, atol=1e-12)

    d1 = overlay.correct(g, d0, hd0, sub)
    expected = _dense_correction(g, h, d0, sub, float(overlay.damping))
    assert torch.allclose(d1, expected, atol=1e-8)
    assert overlay.correct(g, d0, hd0, None) is d0
    assert overlay.build(d0, hvp, ranges, [], generator=gen) is None

    residual = g + hd0 + float(overlay.damping) * d0
    assert lam.min().item() > 0
    damped = sub.reduced + float(overlay.damping) * eye
    newton = d0 - u @ torch.linalg.solve(damped, u.T @ residual)
    assert torch.allclose(d1, newton, atol=1e-8)


def _reference_columns(
    overlay: CoupleFacOverlay, system: Example, selected: list[Pair], gen: Generator
) -> Tensor:
    """Construct the same column spans with dense powers of each cross block."""

    d0, h, ranges = system
    eye = torch.eye(d0.numel(), dtype=_DTYPE)
    cols: list[Tensor] = []

    for v, w in selected:
        a, b = ranges[v], ranges[w]
        block = h[a, b]
        rank = min(overlay.rank, *block.shape)
        omega = torch.randn(block.shape[1], rank, dtype=_DTYPE, generator=gen)

        # Intermediate QR steps preserve the span generated by the dense power iteration.
        power = torch.linalg.matrix_power(block.T @ block, overlay.n_power_iter)
        right, _ = torch.linalg.qr(power @ omega)
        left, _ = torch.linalg.qr(block @ right)

        cols.extend((eye[:, a] @ d0[a, None], eye[:, b] @ d0[b, None]))
        cols.extend((eye[:, a] @ left, eye[:, b] @ right))
    return torch.cat(cols, dim=1)


def _exact_basis(columns: Tensor) -> Tensor:
    """Extract the range of the dense column stack using its singular values."""
    u, s, _ = torch.linalg.svd(columns, full_matrices=False)
    return u[:, s > 1e-8 * s[0]]


def test_factored_build_matches_dense_projection() -> None:
    """Repeated blocks preserve the projector, reduced spectrum and correction."""
    gen = torch.Generator().manual_seed(77)
    g, h, ranges = _build_quadratic([6, 5, 4], 0.8, gen)
    hvp = _hvp_of(h)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=5)

    d0 = _ExactKFAC(h, ranges).base_direction(g)
    hd0 = hvp(d0)
    selected = overlay.select(_coupling(h, ranges), tau=0.0)
    assert len(selected) == math.comb(len(ranges), 2)

    draws = torch.Generator().manual_seed(5)
    sub = overlay.build(d0, hvp, ranges, selected, generator=draws)

    columns = _reference_columns(
        overlay, (d0, h, ranges), selected, draws.manual_seed(5)
    )
    q_ref = _exact_basis(columns)
    assert q_ref.shape[1] < columns.shape[1]

    assert sub is not None
    u = sub.basis
    k = u.shape[1]
    assert k == q_ref.shape[1]
    assert torch.allclose(u.T @ u, torch.eye(k, dtype=_DTYPE), atol=1e-10)

    h_ref = q_ref.T @ h @ q_ref
    assert torch.allclose(u @ u.T, q_ref @ q_ref.T, atol=1e-5)
    assert torch.allclose(sub.eigenvalues, torch.linalg.eigvalsh(h_ref), atol=1e-5)
    assert torch.allclose(sub.reduced, u.T @ h @ u, atol=1e-8)

    d1 = overlay.correct(g, d0, hd0, sub)
    values, vectors = torch.linalg.eigh(h_ref)
    raw = ((slice(0, d0.numel()), q_ref),)
    eye = torch.eye(k, dtype=_DTYPE)
    dense = OverlaySubspace(tuple(selected), raw, eye, d0.numel(), values, vectors)

    assert torch.allclose(dense.basis, q_ref)
    ref = _dense_correction(g, h, d0, dense, float(overlay.damping))
    assert torch.allclose(d1, ref, atol=1e-5)


def test_null_columns_do_not_change_the_span() -> None:
    """Discard repeated and zero columns but retain a separate non-zero block."""
    from off_block_hessian.corrections.overlay import _lift, _orthonormalizing_transform

    a = torch.randn(5, dtype=_DTYPE, generator=torch.Generator().manual_seed(1))
    b = torch.randn(5, dtype=_DTYPE, generator=torch.Generator().manual_seed(2))
    c = torch.randn(4, dtype=_DTYPE, generator=torch.Generator().manual_seed(3))
    block = torch.stack([a, a.clone(), b, torch.zeros_like(a)], 1)
    raw = ((slice(0, 5), block), (slice(5, 9), c[:, None]))

    stack = torch.block_diag(block, c[:, None])
    q_stack = _exact_basis(stack)
    transform = _orthonormalizing_transform(raw)
    assert transform is not None
    assert transform.shape == (stack.shape[1], q_stack.shape[1])

    basis = torch.stack([_lift(raw, col, len(stack)) for col in transform.T], dim=1)
    eye = torch.eye(q_stack.shape[1], dtype=_DTYPE)
    assert torch.allclose(basis.T @ basis, eye, atol=1e-10)
    assert torch.allclose(basis @ basis.T, q_stack @ q_stack.T, atol=1e-8)

    empty = ((slice(0, 5), torch.zeros(5, 2, dtype=_DTYPE)),)
    assert _orthonormalizing_transform(empty) is None


def test_saddle_free_correction_on_indefinite_reduced_hessian() -> None:
    """Absolute curvature reverses the plain Newton sign on negative modes."""
    gen = torch.Generator().manual_seed(42)
    g, h, ranges = _build_quadratic([4, 4], 2.0, gen, make_pd=False)
    hvp = _hvp_of(h)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=8)

    provider = _ExactKFAC(h, ranges)
    coupling = _coupling(h, ranges)
    d0 = provider.base_direction(g)
    hd0 = hvp(d0)
    selected = overlay.select(coupling, tau=0.0)

    draws = torch.Generator().manual_seed(3)
    sub = overlay.build(d0, hvp, ranges, selected, generator=draws)
    assert sub is not None
    u, lam, vecs = sub.basis, sub.eigenvalues, sub.eigenvectors

    damping = float(overlay.damping)
    negative = lam < 0
    assert negative.any() and (lam[negative] + damping < 0).all()

    residual = g + hd0 + damping * d0
    u_r = u.T @ residual
    delta = overlay.correct(g, d0, hd0, sub) - d0
    c = u.T @ delta

    assert torch.allclose(u @ c, delta, atol=1e-10)
    assert c.norm().item() <= u_r.norm().item() / damping * (1 + 1e-12)
    coef_c, coef_r = vecs.T @ c, vecs.T @ u_r
    assert (coef_r[negative].abs() > 1e-6).all()
    assert (coef_c[negative] * coef_r[negative] < 0).all()

    assert torch.allclose(coef_c, -coef_r / (lam.abs() + damping), atol=1e-10)
    eye = torch.eye(u.shape[1], dtype=_DTYPE)
    plain = torch.linalg.solve(sub.reduced + damping * eye, -u_r)
    coef_plain = vecs.T @ plain
    assert (coef_plain[negative] * coef_r[negative] > 0).all()

    opt = CoupleFacOptimizer(provider=provider, overlay=overlay, tau=0.0)
    d = opt.compute_direction(
        g, hvp, coupling, refresh=True, generator=draws.manual_seed(3)
    ).direction

    assert _model(g, h, d) <= _model(g, h, d0) + 1e-7
    assert d.norm().item() <= max(1.0, opt.tr_ratio) * d0.norm().item() + 1e-9


def test_stale_subspaces_reuse_closed_form_and_no_harm() -> None:
    """Use the new residual in the previous basis while block score refresh is disabled."""
    gen = torch.Generator().manual_seed(32)
    g1, h, ranges = _build_quadratic([4, 4, 4], 0.7, gen)
    g2 = torch.randn(g1.numel(), dtype=_DTYPE, generator=gen)
    hvp = _hvp_of(h)

    provider = _ExactKFAC(h, ranges)
    overlay = CoupleFacOverlay(rank=2, n_power_iter=6)
    coupling = _coupling(h, ranges)
    selected = overlay.select(coupling, tau=0.0)

    d0_1 = provider.base_direction(g1)
    draws = torch.Generator().manual_seed(3)
    sub = overlay.build(d0_1, hvp, ranges, selected, generator=draws)
    assert sub is not None

    d0_2 = provider.base_direction(g2)
    expected = _dense_correction(g2, h, d0_2, sub, float(overlay.damping))
    d1 = overlay.correct(g2, d0_2, hvp(d0_2), sub)
    assert torch.allclose(d1, expected, atol=1e-8)
    assert not torch.allclose(d1, d0_2)

    opt = CoupleFacOptimizer(provider=provider, overlay=overlay, tau=0.0)

    opt.compute_direction(
        g1, hvp, coupling, refresh=True, generator=draws.manual_seed(3)
    )
    report = opt.compute_direction(g2, hvp, {}, refresh=False)
    decision = report.decision

    assert report.n_selected_pairs == len(sub.pairs) == len(coupling)
    assert abs(decision.norm_d1 - expected.norm().item()) < 1e-8
    assert not decision.accepted or decision.m1 <= decision.m0 + opt.safeguard.tol
    assert _model(g2, h, report.direction) <= _model(g2, h, d0_2) + 1e-7


def test_refresh_cadence_hvp_costs() -> None:
    """Count pair iterations, joint basis columns and only the model tests reached."""
    gen = torch.Generator().manual_seed(33)
    g, h, ranges = _build_quadratic([4, 5, 3], 0.7, gen)
    hvp = _hvp_of(h)

    rank, n_it = 2, 3
    overlay = CoupleFacOverlay(rank=rank, n_power_iter=n_it)
    opt = CoupleFacOptimizer(provider=_ExactKFAC(h, ranges), overlay=overlay, tau=0.0)
    coupling = _coupling(h, ranges)
    sizes = {name: sl.stop - sl.start for name, sl in ranges.items()}

    evaluated: list[bool] = []
    for t in range(5):
        grad = torch.randn(g.numel(), dtype=_DTYPE, generator=gen)
        hvp.calls = 0
        opt.tr_ratio = 1e6 if t % 2 else 2.0

        refresh = t % 2 == 0
        report = opt.compute_direction(
            grad, hvp, coupling, refresh=refresh, generator=gen
        )

        assert report.n_selected_pairs == len(coupling)
        assert opt._subspace is not None

        build = opt._subspace.basis.shape[1]
        for v, w in opt._subspace.pairs:
            r = min(rank, sizes[v], sizes[w])
            build += 2 * n_it * r + r

        decision = report.decision
        inside = decision.norm_d1 <= opt.tr_ratio * decision.norm_d0
        assert inside == math.isfinite(decision.m1)
        evaluated.append(inside)
        assert hvp.calls == 1 + (build if refresh else 0) + int(inside)

    assert any(evaluated) and not all(evaluated)


def test_step_applies_accepted_direction() -> None:
    """Apply exactly the reported direction in the supplied parameter order."""
    gen = torch.Generator().manual_seed(11)
    g, h, ranges = _build_quadratic([4, 5], 0.7, gen)
    lr = 0.5

    params = [
        torch.nn.Parameter(torch.randn(4, dtype=_DTYPE, generator=gen)),
        torch.nn.Parameter(torch.randn(5, dtype=_DTYPE, generator=gen)),
    ]

    overlay = CoupleFacOverlay(rank=2, n_power_iter=12)
    provider = _ExactKFAC(h, ranges)
    opt = CoupleFacOptimizer(provider, overlay, params=params, lr=lr, tau=0.0)
    coupling = _coupling(h, ranges)
    hvp = _hvp_of(h)

    # Replay the same basis draw when comparing direction choice and application.
    draws = torch.Generator().manual_seed(3)
    expected = opt.compute_direction(g, hvp, coupling, refresh=True, generator=draws)
    before = [p.detach().clone() for p in params]
    step = opt.step(g, hvp, coupling, refresh=True, generator=draws.manual_seed(3))
    assert torch.allclose(step.direction, expected.direction)

    for p, p0, rows in zip(params, before, ranges.values(), strict=True):
        delta = lr * expected.direction[rows].view_as(p)
        assert torch.allclose(p.detach() - p0, delta, atol=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, torch.finfo(_DTYPE).max])
def test_nonfinite_displacement_never_updates_a_parameter_prefix(bad: float) -> None:
    """Detect an invalid last block, including scaling overflow, before writing any block."""
    params = [torch.nn.Parameter(torch.zeros(1, dtype=_DTYPE)) for _ in range(2)]
    ranges = {"a": slice(0, 1), "b": slice(1, 2)}

    provider = _ExactKFAC(torch.eye(2, dtype=_DTYPE), ranges)
    opt = CoupleFacOptimizer(provider, params=params, lr=2.0)
    with pytest.raises(FloatingPointError):
        opt.apply(torch.tensor([0.5, bad], dtype=_DTYPE))
    assert all(p.item() == 0.0 for p in params)


def test_step_requires_params() -> None:
    """A request to apply a direction requires actual model parameters."""
    gen = torch.Generator().manual_seed(5)
    g, h, ranges = _build_quadratic([3, 3], 0.3, gen)
    opt = CoupleFacOptimizer(provider=_ExactKFAC(h, ranges), tau=0.0)

    with pytest.raises(RuntimeError):
        opt.step(g, _hvp_of(h), _coupling(h, ranges), refresh=True)


def test_equal_norm_model_and_loss_pass_all_gates() -> None:
    """A different direction may attain the same finite value at each boundary."""
    d0, d1 = torch.eye(2, dtype=_DTYPE)
    g = -(d0 + d1)
    hvp = _hvp_of(torch.eye(2, dtype=_DTYPE))

    verdict = TrustRegionSafeguard().accept(
        g, d0, d1, hvp, hd0=d0, tr_ratio=1.0, damping=1.0, loss_at=lambda d: d.sum().item()
    )
    assert verdict.accepted and torch.equal(verdict.direction, d1)
    assert verdict.loss_d0 == verdict.loss_d1 == 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("gate", ["ratio", "model", "loss"])
def test_nonfinite_proposal_stops_at_first_failed_gate(gate: str, bad: float) -> None:
    """Stop at the first non-finite gate value and fall back to the finite base step."""
    g = torch.ones(1, dtype=_DTYPE)
    d0 = -g

    d1 = bad * g if gate == "ratio" else 0.5 * d0
    hvp = _hvp_of(g.new_tensor([[bad if gate == "model" else 1.0]]))
    trials: list[float] = []

    def loss(d: Tensor) -> float:
        """Only the proposed step has an invalid trial loss."""
        trials.append(d.item())
        return bad if d is d1 else 0.5

    verdict = TrustRegionSafeguard().accept(
        g, d0, d1, hvp, hd0=d0, tr_ratio=2.0, damping=1.0, loss_at=loss
    )
    assert not verdict.accepted and verdict.rejected_by == gate
    assert torch.equal(verdict.direction, d0)

    assert hvp.calls == int(gate != "ratio")
    assert trials == ([d0.item(), d1.item()] if gate == "loss" else [])
    assert math.isfinite(verdict.m1) == (gate == "loss")
    assert not math.isfinite(verdict.loss_d1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_base_loss_aborts_before_proposal_loss(bad: float) -> None:
    """Abort at a non-finite base loss before evaluating the proposed step’s loss."""
    g = torch.ones(1, dtype=_DTYPE)
    d0 = -g
    trials: list[float] = []

    def loss(d: Tensor) -> float:
        """Track which trial steps were evaluated."""
        trials.append(d.item())
        return bad if d is d0 else 0.5

    with pytest.raises(FloatingPointError):
        TrustRegionSafeguard().accept(
            g, d0, 0.5 * d0, torch.clone, hd0=d0, tr_ratio=2.0, damping=1.0, loss_at=loss
        )
    assert trials == [d0.item()]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_base_model_precludes_even_an_unchanged_step(bad: float) -> None:
    """Reject a non-finite base model for both the unchanged step and a distinct proposal."""
    g = torch.ones(1, dtype=_DTYPE)
    d0 = -g
    hvp = _hvp_of(torch.eye(1, dtype=_DTYPE))

    for d1 in (d0, 0.5 * d0):
        with pytest.raises(FloatingPointError):
            TrustRegionSafeguard().accept(
                g, d0, d1, hvp, hd0=bad * d0, tr_ratio=2.0, damping=1.0
            )

    assert hvp.calls == 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_gate_settings_cannot_bypass_comparisons(bad: float) -> None:
    """Raise ValueError for non-finite tolerance, norm limit or damping."""
    g = torch.ones(1, dtype=_DTYPE)
    d0 = -g
    hvp = _hvp_of(torch.eye(1, dtype=_DTYPE))

    for tol, ratio, damping in ((bad, 2.0, 1.0), (0.0, bad, 1.0), (0.0, 2.0, bad)):
        with pytest.raises(ValueError):
            TrustRegionSafeguard(tol).accept(
                g, d0, 0.5 * d0, hvp, hd0=d0, tr_ratio=ratio, damping=damping
            )

    assert hvp.calls == 0


@pytest.mark.parametrize("source", ["direction", "product"])
def test_invalid_base_stops_before_subspace_refresh(source: str) -> None:
    """Preserve the basis RNG and parameters if the base direction or its HVP fails."""
    h = torch.eye(2, dtype=_DTYPE)
    g = torch.ones(2, dtype=_DTYPE)
    p = torch.nn.Parameter(torch.zeros_like(g))

    ranges = {"a": slice(0, 1), "b": slice(1, 2)}
    opt = CoupleFacOptimizer(_ExactKFAC(h, ranges), params=[p])
    hvp = _hvp_of(h.clone())

    if source == "direction":
        h[0, 0] = math.nan
    else:
        hvp.h[0, 0] = math.nan

    gen = torch.Generator().manual_seed(7)
    initial = gen.get_state()

    with pytest.raises(FloatingPointError):
        opt.step(g, hvp, {("a", "b"): 0.5}, refresh=True, generator=gen)
    assert torch.equal(p, torch.zeros_like(g))
    assert torch.equal(gen.get_state(), initial)
    assert hvp.calls == int(source == "product")


@pytest.mark.parametrize("invalid_base", [False, True])
def test_step_applies_only_a_valid_fallback(invalid_base: bool) -> None:
    """Apply a base step with finite loss or raise with parameters unchanged."""
    h = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=_DTYPE)
    g = torch.ones(2, dtype=_DTYPE)
    p = torch.nn.Parameter(torch.zeros_like(g))

    ranges = {"a": slice(0, 1), "b": slice(1, 2)}
    opt = CoupleFacOptimizer(_ExactKFAC(h, ranges), params=[p])
    coupling = _coupling(h, ranges)
    gen = torch.Generator().manual_seed(7)

    def loss(d: Tensor) -> float:
        """The proposed step is invalid; the base is the diagonal Newton step."""
        return 0.0 if not invalid_base and torch.equal(d, -g) else math.nan

    if invalid_base:
        with pytest.raises(FloatingPointError):
            opt.step(g, h.mv, coupling, refresh=True, generator=gen, loss_at=loss)
        assert torch.equal(p, torch.zeros_like(g))

    else:
        report = opt.step(g, h.mv, coupling, refresh=True, generator=gen, loss_at=loss)
        assert report.decision.rejected_by == "loss"
        assert torch.equal(p, -g)


def test_loss_gate_decides_after_ratio_and_model() -> None:
    """Check both minibatch losses only after the norm and model tests pass."""
    gen = torch.Generator().manual_seed(15)
    g, h, ranges = _build_quadratic([4, 4, 4], 0.7, gen)
    sg = TrustRegionSafeguard()
    d0 = _ExactKFAC(h, ranges).base_direction(g)

    hd0 = h @ d0
    hvp = _hvp_of(h)
    grad_m = g + hd0 + _DAMPING * d0
    unit = -grad_m / grad_m.norm()

    # Bound the exact line-search step to keep the proposal within the trust region.
    curv = unit.dot(h @ unit) + _DAMPING
    step = min((grad_m.norm() / curv).item(), 0.5 * d0.norm().item())
    d1 = d0 + step * unit
    assert _model(g, h, d1) < _model(g, h, d0) and d1.norm() <= 1.5 * d0.norm()
    evaluated: list[Tensor] = []

    def loss_up(direction: Tensor) -> float:
        """Record each call and assign a higher loss to the proposed step."""
        evaluated.append(direction)
        return 1.0 if direction is d1 else 0.5

    def loss_down(direction: Tensor) -> float:
        """Assign a lower loss to the same proposal."""
        return 0.2 if direction is d1 else 0.5

    verdict = sg.accept(
        g, d0, d1, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING, loss_at=loss_up
    )
    assert not verdict.accepted and verdict.rejected_by == "loss"
    assert torch.equal(verdict.direction, d0)

    assert (verdict.loss_d0, verdict.loss_d1) == (0.5, 1.0) and len(evaluated) == 2
    verdict = sg.accept(
        g, d0, d1, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING, loss_at=loss_down
    )

    assert verdict.accepted and verdict.rejected_by is None
    assert (verdict.loss_d0, verdict.loss_d1) == (0.5, 0.2)

    evaluated.clear()
    verdict = sg.accept(
        g, d0, 3 * d0, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING, loss_at=loss_up
    )
    assert verdict.rejected_by == "ratio" and math.isnan(verdict.loss_d0)

    assert evaluated == []
    verdict = sg.accept(g, d0, d1, hvp, hd0=hd0, tr_ratio=2.0, damping=_DAMPING)
    assert verdict.accepted and math.isnan(verdict.loss_d1)
