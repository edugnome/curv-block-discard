"""K-FAC and EKFAC directions on small networks with known parameter layouts."""

import pytest
import torch
from torch import Tensor, nn

from off_block_hessian.corrections import CoupleFacOptimizer, Damping
from off_block_hessian.corrections.kfac_adapter import (
    CurvlinopsEKFACProvider,
    CurvlinopsKFACProvider,
)

_DTYPE = torch.float64
_PROVIDERS = (CurvlinopsKFACProvider, CurvlinopsEKFACProvider)
Provider = type[CurvlinopsKFACProvider] | type[CurvlinopsEKFACProvider]
Groups = dict[str, list[nn.Parameter]]


class _SingleLinear(nn.Module):
    """Bias-free least squares, where the Gauss–Newton matrix equals the Hessian."""

    def __init__(self) -> None:
        """Use fewer input features than observations for a full-rank system."""
        super().__init__()
        self.lin = nn.Linear(4, 3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Predict three responses with the shared weight matrix."""
        return self.lin(x)

    def get_param_groups(self) -> Groups:
        """Place the sole parameter in a single block."""
        return {"lin": list(self.lin.parameters())}


class _ResidualMLP(nn.Module):
    """Two residual branches feeding a linear classifier."""

    def __init__(self) -> None:
        """Keep the input width across both skips."""
        super().__init__()
        self.fc1 = nn.Linear(5, 5)
        self.fc2 = nn.Linear(5, 5)
        self.head = nn.Linear(5, 3)

    def forward(self, x: Tensor) -> Tensor:
        """Run both residual blocks, including the identity paths."""
        h = torch.tanh(self.fc1(x)) + x
        h = torch.tanh(self.fc2(h)) + h
        return self.head(h)

    def get_param_groups(self) -> Groups:
        """Keep each bias with its layer's weight matrix."""
        return {name: list(layer.parameters()) for name, layer in self.named_children()}


class _ConvBNNet(nn.Module):
    """A BatchNorm group between two groups with Kronecker factors."""

    def __init__(self) -> None:
        """Use bias-free layers so only BatchNorm contributes an offset."""
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(3)
        self.head = nn.Linear(3 * 4 * 4, 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Add the unnormalised activations before the linear head."""
        z = self.conv(x)
        z = self.bn(z) + z
        return self.head(z.flatten(1))

    def get_param_groups(self) -> Groups:
        """Isolate the BatchNorm scale and offset in the middle block."""
        return {name: list(layer.parameters()) for name, layer in self.named_children()}


def _params_in_order(groups: Groups) -> list[nn.Parameter]:
    """Flatten the parameter lists in group order."""
    return [p for params in groups.values() for p in params]


def _flat_grad(loss: Tensor, groups: Groups) -> Tensor:
    """Differentiate in the provider's group-major parameter layout."""
    grads = torch.autograd.grad(loss, _params_in_order(groups))
    return torch.cat([g.reshape(-1) for g in grads])


def _exact_param_hessian(loss: Tensor, groups: Groups) -> Tensor:
    """Form the full parameter Hessian by differentiating each gradient entry."""
    params = _params_in_order(groups)
    g = torch.autograd.grad(loss, params, create_graph=True)
    gflat = torch.cat([gi.reshape(-1) for gi in g])
    h = torch.zeros(gflat.numel(), gflat.numel(), dtype=_DTYPE)

    for i, element in enumerate(gflat):
        row = torch.autograd.grad(element, params, retain_graph=True)
        h[i] = torch.cat([r.reshape(-1) for r in row])
    return h.detach()


def _check_ranges(groups: Groups, ranges: dict[str, slice]) -> None:
    """Every group must start where the previous group ended."""
    assert list(ranges) == list(groups)
    offset = 0

    for name, params in groups.items():
        size = sum(p.numel() for p in params)
        assert ranges[name] == slice(offset, offset + size)
        offset += size
    assert offset == sum(p.numel() for p in _params_in_order(groups))


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_linear_least_squares_limit(provider: Provider) -> None:
    """Both damped steps approach the exact Gauss–Newton step as damping vanishes."""
    torch.manual_seed(0)
    model = _SingleLinear().double()
    loss_fn = nn.MSELoss()

    x = torch.randn(6, 4, dtype=_DTYPE)
    target = torch.randn(6, 3, dtype=_DTYPE)
    groups = model.get_param_groups()

    g = _flat_grad(loss_fn(model(x), target), groups)
    ggn = _exact_param_hessian(loss_fn(model(x), target), groups)
    expected = torch.linalg.solve(ggn, -g)

    fitted = provider(model, loss_fn, damping=1e-8).update(x, target)
    assert torch.allclose(fitted.base_direction(g), expected, atol=1e-6)


def test_residual_mlp_is_architecture_agnostic() -> None:
    """Skip connections preserve the group layout and give a finite curved step."""
    torch.manual_seed(0)
    model = _ResidualMLP().double()
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(8, 5, dtype=_DTYPE)
    y = torch.randint(0, 3, (8,))
    groups = model.get_param_groups()
    g = _flat_grad(loss_fn(model(x), y), groups)

    provider = CurvlinopsKFACProvider(model, loss_fn, damping=1e-1).update(x, y)
    d0 = provider.base_direction(g)
    assert d0.shape == g.shape
    assert torch.isfinite(d0).all()
    assert not torch.allclose(d0, -g)

    _check_ranges(groups, provider.block_ranges())
    assert sum(p.numel() for p in _params_in_order(groups)) == g.numel()


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_unsupported_params_get_identity_fallback(provider: Provider) -> None:
    """Precondition the convolution and head but leave BatchNorm on −g."""
    torch.manual_seed(0)
    model = _ConvBNNet().double().eval()
    loss_fn = nn.MSELoss()

    x = torch.randn(8, 3, 4, 4, dtype=_DTYPE)
    target = torch.randn(8, 2, dtype=_DTYPE)
    g = _flat_grad(loss_fn(model(x), target), model.get_param_groups())

    fitted = provider(model, loss_fn, damping=1e-2).update(x, target)
    d0 = fitted.base_direction(g)
    ranges = fitted.block_ranges()
    assert torch.isfinite(d0).all()

    bn = ranges["bn"]
    assert torch.allclose(d0[bn], -g[bn], atol=1e-12)
    for group in (ranges["conv"], ranges["head"]):
        assert not torch.allclose(d0[group], -g[group])


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_block_ranges_partition(provider: Provider) -> None:
    """The flat layout is available before the first curvature measurement."""
    model = _ResidualMLP().double()
    fitted = provider(model, nn.CrossEntropyLoss())
    _check_ranges(model.get_param_groups(), fitted.block_ranges())


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_base_direction_requires_update(provider: Provider) -> None:
    """Raise an error if the base direction is requested before the first update."""
    model = _ResidualMLP().double()
    fitted = provider(model, nn.CrossEntropyLoss())
    size = sum(p.numel() for p in model.parameters())

    with pytest.raises(RuntimeError):
        fitted.base_direction(torch.zeros(size, dtype=_DTYPE))


def test_optimizer_with_real_kfac_backend() -> None:
    """Check both the curved base step and its correction on a dense MLP model."""
    from tests.test_corrections import _coupling

    torch.manual_seed(0)
    model = _ResidualMLP().double()
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(8, 5, dtype=_DTYPE)
    y = torch.randint(0, 3, (8,))
    groups = model.get_param_groups()
    g = _flat_grad(loss_fn(model(x), y), groups)
    h = _exact_param_hessian(loss_fn(model(x), y), groups)

    provider = CurvlinopsKFACProvider(model, loss_fn, damping=1e-1).update(x, y)
    _check_ranges(groups, provider.block_ranges())
    coupling = _coupling(h, provider.block_ranges())
    opt = CoupleFacOptimizer(provider=provider, tau=0.0)
    gen = torch.Generator().manual_seed(0)

    report = opt.compute_direction(
        g, lambda u: h @ u, coupling, refresh=True, generator=gen
    )
    d, d0 = report.direction, provider.base_direction(g)
    torch.testing.assert_close(report.d0, d0)

    m0 = (g.dot(d0) + 0.5 * d0.dot(h @ d0)).item()
    md = (g.dot(d) + 0.5 * d.dot(h @ d)).item()

    assert md <= m0 + 1e-7
    assert report.decision.m0 == pytest.approx(
        m0 + 0.5 * float(opt.overlay.damping) * d0.dot(d0).item()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ekfac_preserves_batchnorm_and_dtype(dtype: torch.dtype) -> None:
    """Read running statistics during collection, then restore training mode."""
    torch.manual_seed(0)
    model = _ConvBNNet().to(dtype=dtype).train()
    loss_fn = nn.MSELoss()

    x = torch.randn(8, 3, 4, 4, dtype=dtype)
    target = torch.randn(8, 2, dtype=dtype)
    groups = model.get_param_groups()
    g = _flat_grad(loss_fn(model(x), target), groups)

    running_mean = torch.as_tensor(model.bn.running_mean).clone()
    fitted = CurvlinopsEKFACProvider(model, loss_fn, damping=1e-2).update(x, target)
    assert model.training and model.bn.training
    assert torch.equal(torch.as_tensor(model.bn.running_mean), running_mean)
    assert fitted.n_refreshes == 1 and fitted.n_refresh_failed == 0

    d0 = fitted.base_direction(g)
    assert d0.dtype == dtype and torch.isfinite(d0).all()

    ranges = fitted.block_ranges()
    assert not torch.allclose(d0[ranges["conv"]], -g[ranges["conv"]])
    assert torch.allclose(d0[ranges["bn"]], -g[ranges["bn"]], atol=1e-12)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("fail", [True, False])
def test_ekfac_restores_mixed_modes(training: bool, fail: bool) -> None:
    """An eigenbasis refresh must leave each module in its own mode, even on failure."""
    model = _ConvBNNet().double().train(training)
    model.bn.train(not training)

    modes = [module.training for module in model.modules()]
    mean = torch.as_tensor(model.bn.running_mean).clone()
    x = torch.randn(8, 3, 4, 4, dtype=_DTYPE)
    target = torch.randn(8, 2, dtype=_DTYPE)

    def check_eval(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        """Observe the collection mode before any batch statistics can change."""
        assert not any(part.training for part in module.modules())
        if fail:
            raise torch.linalg.LinAlgError

    fitted = CurvlinopsEKFACProvider(model, nn.MSELoss())
    with model.register_forward_pre_hook(check_eval):
        fitted.update(x, target)

    assert fitted.n_refreshes == int(not fail)
    assert fitted.n_refresh_failed == int(fail)
    assert [module.training for module in model.modules()] == modes
    assert torch.equal(torch.as_tensor(model.bn.running_mean), mean)


@pytest.mark.parametrize("provider", _PROVIDERS)
@pytest.mark.parametrize("period", [2, 3])
def test_refresh_reads_current_damping(provider: Provider, period: int) -> None:
    """With fixed data and gradient, only a refresh can change the inverse action."""
    torch.manual_seed(0)

    model = _ResidualMLP().double()
    loss_fn = nn.CrossEntropyLoss()

    x = torch.randn(8, 5, dtype=_DTYPE)
    y = torch.randint(0, 3, (8,))
    g = _flat_grad(loss_fn(model(x), y), model.get_param_groups())
    damping = Damping(0.1)
    fitted = provider(model, loss_fn, damping=damping, refresh_period=period)

    previous = None
    for update in range(2 * period + 1):
        fitted.update(x, y)
        direction = fitted.base_direction(g)
        assert torch.isfinite(direction).all()

        if previous is not None:
            changed = not torch.allclose(direction, previous)
            assert changed == (update % period == 0)
        assert fitted.n_refreshes == 1 + update // period

        previous = direction
        damping.update(-1.0, 0.0)
    if isinstance(fitted, CurvlinopsEKFACProvider):
        assert fitted.n_refresh_failed == 0
