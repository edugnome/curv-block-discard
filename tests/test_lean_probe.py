"""Full Hessian probes streamed one tensor at a time: memory, accuracy and gradient state."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch.profiler import ProfilerActivity, profile

from off_block_hessian.hessian import memory, param_space
from off_block_hessian.hessian._estimators import rademacher_batch, rademacher_signs
from off_block_hessian.hessian.param_space import ParamBlockEstimator, _LeanFullProbe
from tests import test_param_space as dense

_CPU = torch.device("cpu")
_LOSS = nn.CrossEntropyLoss()


class _WideMLP(nn.Module):
    """A classifier whose weights occupy more memory than the minibatch activations."""

    def __init__(self, d: int = 512, depth: int = 4) -> None:
        """Use square hidden layers so each contributes a similar share of the weights."""
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])
        self.head = nn.Linear(d, 10)

    def forward(self, x: Tensor) -> Tensor:
        """Apply smooth hidden layers followed by a linear classifier."""
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return self.head(x)

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Keep weights and bias together in each parameter group."""
        groups = {f"fc{i}": list(m.parameters()) for i, m in enumerate(self.layers)}
        groups["head"] = list(self.head.parameters())
        return groups


def _graph(
    model: nn.Module, x: Tensor, y: Tensor
) -> tuple[list[nn.Parameter], list[Tensor]]:
    """Retain a cross-entropy gradient graph for repeated Hessian products."""
    params = list(model.parameters())
    loss = _LOSS(model(x), y)

    return params, list(torch.autograd.grad(loss, params, create_graph=True))


def _batched_full_probe(params: list[nn.Parameter], grads: list[Tensor]) -> float:
    """Measure a dense baseline that holds the gradient, probe and product together."""
    flat_grad = torch.cat([g.reshape(-1) for g in grads])

    probes = rademacher_batch(1, flat_grad.numel(), flat_grad.device)
    # The leading axis counts Hessian probes; here it contains a single full probe.
    out = torch.autograd.grad(
        flat_grad, params, grad_outputs=probes, is_grads_batched=True, retain_graph=True
    )
    total = torch.zeros((), device=flat_grad.device)

    for g in out:
        if g is not None:
            total = total + (g**2).sum()
    return total.item()


def _lean_full_probe(
    params: list[nn.Parameter], grads: list[Tensor], seed: int = 0
) -> float:
    """Apply one streamed probe with a separate seed for each gradient tensor."""

    with _LeanFullProbe(params, grads, params[0].device) as probe:
        gen = torch.Generator().manual_seed(seed)
        seeds = torch.randint(0, 2**62, (probe.n_slices,), generator=gen).tolist()
        return probe(seeds).item()


def _param_bytes(params: list[nn.Parameter]) -> int:
    """Calculate the size in bytes of a complete parameter vector."""
    return sum(p.numel() * p.element_size() for p in params)


def _cpu_peak_bytes(fn: Callable[[], object]) -> int:
    """Replay CPU allocation events to find the transient peak above resident memory."""
    from torch.profiler._memory_profiler import Action

    activities = [ProfilerActivity.CPU]
    with profile(
        activities=activities, profile_memory=True, record_shapes=True, with_stack=True
    ) as prof:
        fn()

    running = peak = 0

    for _, action, _, nbytes in prof._memory_profile().timeline:
        if action == Action.CREATE:
            running += nbytes
        elif action == Action.DESTROY:
            running -= nbytes

        peak = max(peak, running)
    return peak


def test_full_probe_peak_is_about_one_parameter_vector_on_cpu() -> None:
    """The streamed CPU computation uses less than half the dense peak memory."""
    torch.manual_seed(0)

    model = _WideMLP()
    x = torch.randn(32, 512)
    y = torch.randint(0, 10, (32,))
    params, grads = _graph(model, x, y)
    p_bytes = _param_bytes(params)

    batched = _cpu_peak_bytes(lambda: _batched_full_probe(params, grads)) / p_bytes
    lean = _cpu_peak_bytes(lambda: _lean_full_probe(params, grads)) / p_bytes
    assert batched >= 3.0, f"baseline should hold cat + probe + grads: {batched:.2f} P"
    assert lean <= 1.5, f"lean probe holds more than one P-vector: {lean:.2f} P"
    assert lean < batched / 2, f"lean {lean:.2f} P vs batched {batched:.2f} P"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_full_probe_peak_is_about_one_parameter_vector_on_cuda() -> None:
    """The streamed CUDA computation uses less than half the dense peak memory."""
    device = torch.device("cuda")
    torch.manual_seed(0)

    model = _WideMLP(d=1024, depth=6).to(device)
    x = torch.randn(64, 1024, device=device)
    y = torch.randint(0, 10, (64,), device=device)
    params, grads = _graph(model, x, y)
    p_bytes = _param_bytes(params)

    def cuda_peak(fn: Callable[[], object]) -> int:
        """Synchronise the device before reading the transient peak."""
        torch.cuda.synchronize(device)

        with memory.measure_peak(device) as peak:
            fn()
            torch.cuda.synchronize(device)
        return peak[0]

    batched = cuda_peak(lambda: _batched_full_probe(params, grads)) / p_bytes
    lean = cuda_peak(lambda: _lean_full_probe(params, grads)) / p_bytes
    assert batched >= 3.0, f"baseline should hold cat + probe + grads: {batched:.2f} P"
    assert lean <= 1.5, f"lean probe holds more than one P-vector: {lean:.2f} P"
    assert lean < batched / 2, f"lean {lean:.2f} P vs batched {batched:.2f} P"


def test_lean_probe_equals_the_dense_hessian_action_for_given_seeds() -> None:
    """For the same signs, streaming and dense multiplication give the same squared norm."""
    torch.manual_seed(1)

    model = dense._TinyGroupedMLP().eval()
    x, y = dense._make_data(device=_CPU)
    hess, _ = dense._exact_param_hessian(model, _LOSS, x, y)
    params, grads = _graph(model, x, y)

    seeds = list(range(11, 11 + len(grads)))

    with _LeanFullProbe(params, grads, _CPU) as probe:
        assert probe.n_slices == len(grads)
        got = probe(seeds).item()
        with pytest.raises(ValueError):
            probe(seeds[:-1])

    slices = []
    for g, seed in zip(grads, seeds, strict=True):
        gen = torch.Generator().manual_seed(seed)
        slices.append(rademacher_signs(tuple(g.shape), _CPU, gen).reshape(-1))

    z = torch.cat(slices)
    want = ((hess @ z) ** 2).sum().item()
    assert got == pytest.approx(want, rel=1e-4)


def test_full_frob_sq_matches_the_exact_frobenius_norm() -> None:
    """Averaging full products estimates the squared Frobenius norm."""
    torch.manual_seed(2)

    model = dense._TinyGroupedMLP().eval()
    x, y = dense._make_data(device=_CPU)
    hess, _ = dense._exact_param_hessian(model, _LOSS, x, y)
    exact = (hess**2).sum().item()

    approx = ParamBlockEstimator(model, _LOSS, n_probes=3000).estimate_full_frob_sq(
        x, y
    )
    assert abs(approx - exact) / exact < 0.1, f"exact={exact:.4f} approx={approx:.4f}"


def test_streamed_probe_restores_gradients_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted probe restores the original gradient buffer for subsequent backpropagation."""

    model, loss, x, y = dense._problem(3)
    parameter = next(model.parameters())
    saved = torch.ones_like(parameter)
    parameter.grad = saved
    expected = torch.autograd.grad(loss(model(x), y), parameter)[0]

    def fail_slice(*args: object) -> Tensor:
        """Interrupt the second backward pass when it requests a Rademacher slice."""
        raise torch.cuda.OutOfMemoryError

    monkeypatch.setattr(param_space, "rademacher_signs", fail_slice)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ParamBlockEstimator(model, loss, n_probes=1).estimate_full_frob_sq(x, y)

    assert parameter.grad is saved
    loss(model(x), y).backward()
    torch.testing.assert_close(parameter.grad, torch.ones_like(saved) + expected)


def test_a_seed_fixes_the_full_estimate() -> None:
    """The default generator and a separate generator both give reproducible streams."""
    torch.manual_seed(4)
    model = dense._TinyGroupedMLP().eval()
    x, y = dense._make_data(device=_CPU)

    def run(generator: torch.Generator | None) -> float:
        """Use the supplied generator only for the full probes."""
        est = ParamBlockEstimator(model, _LOSS, n_probes=4, generator=generator)
        return est.estimate_full_frob_sq(x, y)

    a = run(torch.Generator().manual_seed(7))
    assert a == run(torch.Generator().manual_seed(7)), "same seed, same estimate"
    assert a != run(torch.Generator().manual_seed(8)), "different seed, different draw"

    torch.manual_seed(9)
    d = run(None)
    torch.manual_seed(9)
    assert d == run(None), "the global RNG path is seedable too"


def test_phi_report_block_entries_are_untouched_by_the_full_probe() -> None:
    """Changing how the denominator is measured leaves all sampled block scores intact."""
    torch.manual_seed(5)

    model = dense._TinyGroupedMLP().eval()
    x, y = dense._make_data(device=_CPU)
    names = list(model.get_param_groups())
    pairs = [(v, w) for i, v in enumerate(names) for w in names[i + 1 :]]
    est = ParamBlockEstimator(model, _LOSS, n_probes=3000)

    torch.manual_seed(6)
    decomposed = est.estimate_phi_report(x, y)
    torch.manual_seed(6)
    probed = est.estimate_phi_report(x, y, coupling_pairs=pairs)

    assert probed.diag_frob == decomposed.diag_frob, "diagonal norms must be unchanged"
    assert probed.coupling == decomposed.coupling, "coupling field must be unchanged"
    assert abs(probed.phi - decomposed.phi) < 0.05, (probed.phi, decomposed.phi)


def test_empty_coupling_pairs_use_full_norm() -> None:
    """An empty pair set still needs full probes to estimate the off-block fraction."""
    torch.manual_seed(9)
    model = dense._TinyGroupedMLP().eval()
    x, y = dense._make_data(device=_CPU)
    est = ParamBlockEstimator(model, _LOSS, n_probes=8000)

    hess, ranges = dense._exact_param_hessian(model, _LOSS, x, y)
    exact = dense._exact_phi(hess, ranges, list(model.get_param_groups()))

    torch.manual_seed(10)
    report = est.estimate_phi_report(x, y, coupling_pairs=[])
    assert report.coupling == {}, "an empty subset must measure no coupling pair"
    assert report.offdiag_sq == {}
    assert abs(report.phi - exact) < 0.05

    torch.manual_seed(10)
    phi_only = est.estimate_phi(x, y)
    assert abs(report.phi - phi_only) < 0.05, (report.phi, phi_only)


def test_streamed_probe_preserves_graph_gradients_and_user_hook() -> None:
    """Reuse the retained Hessian graph and accumulate the next training gradient."""
    model, loss, x, y = dense._problem(7)
    params, grads = _graph(model, x, y)
    vector = [torch.randn_like(g) for g in grads]
    expected = torch.autograd.grad(grads, params, vector, retain_graph=True)

    saved = [torch.full_like(p, 3.0) if i % 2 == 0 else None for i, p in enumerate(params)]
    for p, initial in zip(params, saved, strict=True):
        p.grad = initial

    seen: list[Tensor] = []
    with params[0].register_hook(seen.append):
        _lean_full_probe(params, grads)
        for p, initial in zip(params, saved, strict=True):
            assert p.grad is initial

        repeated = torch.autograd.grad(grads, params, vector)
        torch.testing.assert_close(repeated, expected)
        seen.clear()
        loss(model(x), y).backward()

    torch.testing.assert_close(seen, [grads[0]])
    for i, (p, grad) in enumerate(zip(params, grads, strict=True)):
        initial_value = 3.0 if i % 2 == 0 else 0.0
        torch.testing.assert_close(p.grad, grad + initial_value)


def test_constant_gradients_contribute_no_curvature() -> None:
    """A linear loss in the parameters has zero Hessian even with non-zero gradients."""

    class _Linear(nn.Module):
        """A single dot product suffices to give a constant parameter gradient."""

        def __init__(self) -> None:
            """Allocate a single parameter vector."""
            super().__init__()
            self.w = nn.Parameter(torch.randn(4))

        def forward(self, x: Tensor) -> Tensor:
            """Return one scalar per example."""
            return x @ self.w

        def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
            """Put all coordinates in a single group."""
            return {"w": [self.w]}

    torch.manual_seed(8)
    model = _Linear()
    x = torch.randn(6, 4)
    est = ParamBlockEstimator(model, lambda out, _y: out.sum(), n_probes=3)
    assert est.estimate_full_frob_sq(x, x) == 0.0, "g is constant in w, so H = 0"
