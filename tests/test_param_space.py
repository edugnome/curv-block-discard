"""Check parameter-block measurements against independent dense second derivatives."""

from __future__ import annotations

import torch
import torch.nn as nn

from off_block_hessian.hessian.param_space import ParamBlockEstimator


class _TinyGroupedMLP(nn.Module):
    """A smooth three-group classifier small enough for a dense Hessian."""

    def __init__(self, d_in: int = 5, d_h: int = 4, d_out: int = 3) -> None:
        """Include both weights and biases in every affine layer."""
        super().__init__()

        self.fc1 = nn.Linear(d_in, d_h)
        self.fc2 = nn.Linear(d_h, d_h)
        self.head = nn.Linear(d_h, d_out)
        self.act = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use smooth hidden activations with second derivatives defined everywhere."""
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        return self.head(h)

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Treat each affine layer as a separate block in forward order."""

        return {
            name: list(module.parameters())
            for name, module in self.named_children()
            if isinstance(module, nn.Linear)
        }


def _make_data(*, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a labelled minibatch for the default classifier."""
    x = torch.randn(8, 5, device=device)
    y = torch.randint(0, 3, (8,), device=device)
    return x, y


def _exact_param_hessian(
    model: _TinyGroupedMLP, loss_fn: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, dict[str, tuple[int, int]]]:
    """Differentiate every gradient coordinate and record the block offsets and sizes."""

    groups = model.get_param_groups()
    names = list(groups)
    params = [p for name in names for p in groups[name]]

    ranges: dict[str, tuple[int, int]] = {}
    offset = 0

    for name in names:
        size = sum(p.numel() for p in groups[name])
        ranges[name] = (offset, size)
        offset += size
    total = offset

    loss = loss_fn(model(x), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g = torch.cat([gi.reshape(-1) for gi in grads])

    hess = g.new_zeros(total, total)
    for i in range(total):
        row = torch.autograd.grad(g[i], params, retain_graph=True, allow_unused=True)

        entries = [
            (r if r is not None else torch.zeros_like(p)).reshape(-1)
            for r, p in zip(row, params, strict=True)
        ]
        hess[i] = torch.cat(entries)

    return hess.detach(), ranges


def _block_frob(
    hess: torch.Tensor, ranges: dict[str, tuple[int, int]], v: str, w: str
) -> float:
    """Take the Frobenius norm of one rectangular slice of the dense reference."""

    ov, sv = ranges[v]
    ow, sw = ranges[w]
    block = hess[ov : ov + sv, ow : ow + sw]
    return torch.linalg.norm(block, ord="fro").item()


def _exact_phi(
    hess: torch.Tensor, ranges: dict[str, tuple[int, int]], names: list[str]
) -> float:
    """Compute the off-block share by subtracting the dense diagonal contribution."""
    full_sq = (hess**2).sum().item()
    diag_sq = sum(_block_frob(hess, ranges, n, n) ** 2 for n in names)

    return 1.0 - diag_sq / full_sq


def _problem(
    seed: int,
) -> tuple[_TinyGroupedMLP, nn.Module, torch.Tensor, torch.Tensor]:
    """Use a deterministic CPU model and minibatch for the dense reference."""
    torch.manual_seed(seed)

    model = _TinyGroupedMLP().eval()
    x, y = _make_data(device=torch.device("cpu"))
    return model, nn.CrossEntropyLoss(), x, y


def test_cross_block_frob_vs_exact() -> None:
    """A probe supported in w recovers the norm of the cross block with v."""
    model, loss_fn, x, y = _problem(0)
    hess, ranges = _exact_param_hessian(model, loss_fn, x, y)
    est = ParamBlockEstimator(model, loss_fn, n_probes=6000)

    for v, w in [("fc1", "fc2"), ("fc1", "head"), ("fc2", "head")]:
        exact = _block_frob(hess, ranges, v, w)
        approx = est.estimate_block_frob_norm(x, y, v, w)
        rel = abs(exact - approx) / (exact + 1e-12)

        assert rel < 0.1, (
            f"||H_{v},{w}||_F mismatch: exact={exact:.4f} "
            f"approx={approx:.4f} rel={rel:.3f}"
        )


def test_phi_vs_exact() -> None:
    """Independent full and diagonal probes recover the dense off-block fraction."""
    model, loss_fn, x, y = _problem(1)

    hess, ranges = _exact_param_hessian(model, loss_fn, x, y)
    names = list(model.get_param_groups())
    phi_exact = _exact_phi(hess, ranges, names)

    est = ParamBlockEstimator(model, loss_fn, n_probes=8000)
    phi_approx = est.estimate_phi(x, y)

    assert abs(phi_exact - phi_approx) < 0.04, (
        f"Phi mismatch: exact={phi_exact:.4f} approx={phi_approx:.4f}"
    )


def test_block_symmetry() -> None:
    """Transposed blocks have equal Frobenius norms up to probe noise."""
    model, loss_fn, x, y = _problem(2)

    est = ParamBlockEstimator(model, loss_fn, n_probes=6000)
    r_vw = est.estimate_block_frob_norm(x, y, "fc1", "head")
    r_wv = est.estimate_block_frob_norm(x, y, "head", "fc1")
    rel = abs(r_vw - r_wv) / (r_vw + 1e-12)
    assert rel < 0.12, f"symmetry broken: {r_vw:.4f} vs {r_wv:.4f}"


def test_curvature_grad_and_hvp_exact() -> None:
    """The detached gradient and product use the same group order as the dense Hessian."""
    model, loss_fn, x, y = _problem(3)

    hess, _ = _exact_param_hessian(model, loss_fn, x, y)
    total = hess.shape[0]

    groups = model.get_param_groups()
    params = [p for name in groups for p in groups[name]]

    loss = loss_fn(model(x), y)
    g_exact = torch.cat(
        [g.reshape(-1) for g in torch.autograd.grad(loss, params)]
    ).detach()

    cur = ParamBlockEstimator(model, loss_fn).curvature(x, y)

    assert not cur.flat_grad.requires_grad, "flat_grad must be detached"
    assert cur.flat_grad.numel() == total, "flat_grad must span all parameters"
    assert torch.allclose(cur.flat_grad, g_exact, atol=1e-6), "flat_grad mismatch"

    for seed in range(3):
        gen = torch.Generator().manual_seed(100 + seed)
        v = torch.randn(total, generator=gen)

        assert torch.allclose(cur.hvp(v), hess @ v, rtol=1e-3, atol=1e-4), (
            f"hvp(v) != H v (probe {seed})"
        )


def test_curvature_coupling_matches_exact() -> None:
    """Deferred coupling covers every unordered pair with the dense normalisation."""
    model, loss_fn, x, y = _problem(4)

    hess, ranges = _exact_param_hessian(model, loss_fn, x, y)
    names = list(model.get_param_groups())
    expected_pairs = [(v, w) for i, v in enumerate(names) for w in names[i + 1 :]]

    est = ParamBlockEstimator(model, loss_fn, n_probes=8000)
    coupling = est.curvature(x, y).coupling()

    assert list(coupling) == expected_pairs
    _check_coupling(hess, ranges, coupling)


def _check_coupling(
    hess: torch.Tensor,
    ranges: dict[str, tuple[int, int]],
    coupling: dict[tuple[str, str], float],
) -> None:
    """Compute each normalised coupling from the corresponding dense slices."""

    for (v, w), estimate in coupling.items():
        r_vv = _block_frob(hess, ranges, v, v)
        r_ww = _block_frob(hess, ranges, w, w)
        exact = _block_frob(hess, ranges, v, w) / (r_vv * r_ww) ** 0.5

        rel = abs(exact - estimate) / (exact + 1e-12)
        assert rel < 0.12, (v, w, exact, estimate)


def test_phi_report_matches_exact() -> None:
    """The complete block report agrees with dense norms, couplings and Phi."""
    model, loss_fn, x, y = _problem(5)

    hess, ranges = _exact_param_hessian(model, loss_fn, x, y)
    names = list(model.get_param_groups())
    expected_pairs = [(v, w) for i, v in enumerate(names) for w in names[i + 1 :]]

    est = ParamBlockEstimator(model, loss_fn, n_probes=8000)
    report = est.estimate_phi_report(x, y)

    phi_exact = _exact_phi(hess, ranges, names)
    assert abs(phi_exact - report.phi) < 0.04, (
        f"Phi mismatch: exact={phi_exact:.4f} report={report.phi:.4f}"
    )

    assert list(report.diag_frob.keys()) == names, (
        f"diag_frob order wrong: {list(report.diag_frob.keys())} != {names}"
    )
    for v in names:
        exact = _block_frob(hess, ranges, v, v)

        rel = abs(exact - report.diag_frob[v]) / (exact + 1e-12)
        assert rel < 0.1, (
            f"||H_{v},{v}||_F mismatch: exact={exact:.4f} "
            f"report={report.diag_frob[v]:.4f} rel={rel:.3f}"
        )

    assert list(report.coupling) == expected_pairs
    _check_coupling(hess, ranges, report.coupling)
