"""Probe streams, memory limits and nested peak measurements."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from off_block_hessian.corrections.overlay import CoupleFacOverlay
from off_block_hessian.hessian import memory, param_space
from off_block_hessian.hessian._estimators import _rademacher, rademacher_batch
from off_block_hessian.hessian.param_space import ParamBlockEstimator
from tests import test_param_space as dense

_GIB = 2**30
_CPU = torch.device("cpu")
_LOSS = nn.CrossEntropyLoss()


def _estimator(
    n_probes: int,
) -> tuple[ParamBlockEstimator, dense._TinyGroupedMLP, Tensor, Tensor]:
    """Use a smooth model whose parameter Hessian fits in memory."""

    model, _, x, y = dense._problem(0)
    return ParamBlockEstimator(model, _LOSS, n_probes=n_probes), model, x, y


def test_cuda_chunk_uses_total_device_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed share of device capacity bounds the batch, even on a shared card."""
    size = 24 * _GIB
    properties = SimpleNamespace(total_memory=size)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)

    n = 30
    est, _, _, _ = _estimator(n_probes=n)
    cuda = torch.device("cuda")
    budget = int(size * param_space._PROBE_MEM_FRACTION)

    assert est._probe_chunk(_GIB, 10**6, cuda) == budget // _GIB
    assert est._probe_chunk(budget + 1, 10**6, cuda) == 1
    assert est._probe_chunk(1, 10**6, cuda) == n
    assert est._probe_chunk(0, 10**6, cuda) == n


def test_cpu_chunk_uses_the_element_budget() -> None:
    """The CPU uses the vector element budget even when the peak counter is large."""
    n = 30
    est, _, _, _ = _estimator(n_probes=n)
    budget = param_space._PROBE_ELEM_BUDGET

    assert est._probe_chunk(10**12, budget // 4, _CPU) == 4
    assert est._probe_chunk(10**12, 2 * budget, _CPU) == 1
    assert est._probe_chunk(10**12, 1, _CPU) == n


def _record_probes(
    monkeypatch: pytest.MonkeyPatch, capacity: int | None = None, *, persistent: bool = False,
) -> tuple[list[Tensor], list[Tensor]]:
    """Record draws and products under a transient or persistent memory limit."""

    grad = torch.autograd.grad
    draws: list[Tensor] = []
    accepted: list[Tensor] = []
    rejected_width = 0

    def draw(*args: Any, **kwargs: Any) -> Tensor:
        """Retain the original batch boundaries as well as the signs."""
        probes = rademacher_batch(*args, **kwargs)
        draws.append(probes.clone())
        return probes

    def limited_grad(*args: Any, **kwargs: Any) -> tuple[Tensor, ...]:
        """Simulate a memory limit after random numbers have been consumed."""
        nonlocal rejected_width
        if kwargs.get("is_grads_batched"):
            probes = kwargs["grad_outputs"]

            over_limit = capacity is not None and len(probes) > capacity
            if over_limit and (persistent or len(probes) != rejected_width):
                rejected_width = len(probes)
                raise torch.cuda.OutOfMemoryError

            rejected_width = 0
            accepted.append(probes.clone())

        return grad(*args, **kwargs)

    monkeypatch.setattr(param_space, "rademacher_batch", draw)
    monkeypatch.setattr(torch.autograd, "grad", limited_grad)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return draws, accepted


def test_first_probe_calibrates_then_the_rest_is_batched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibrate with one probe before combining the remaining products."""

    n = 8
    est, _, x, y = _estimator(n_probes=n)
    _, accepted = _record_probes(monkeypatch)
    est.estimate_diag_frob_sq(x, y, "fc1")

    assert len(accepted[0]) == 1
    assert sum(map(len, accepted)) == n
    assert any(len(batch) > 1 for batch in accepted)


@pytest.mark.parametrize("dedicated", [True, False])
def test_retry_preserves_draws_and_generator_position(
    monkeypatch: pytest.MonkeyPatch, dedicated: bool
) -> None:
    """Retries reuse the original probe signs and preserve the subsequent generator stream."""

    n, batch_size, capacity = 14, 5, 2
    _, model, x, y = _estimator(n)
    monkeypatch.setattr(ParamBlockEstimator, "_probe_chunk", lambda *_: batch_size)

    def run(limit: int | None) -> tuple[list[Tensor], Tensor, Tensor, float]:
        """Measure the same block from the same random state with a given limit."""
        rng = torch.Generator() if dedicated else torch.default_generator
        rng.manual_seed(17)
        est = ParamBlockEstimator(model, _LOSS, n, generator=rng if dedicated else None)

        with monkeypatch.context() as patch:
            draws, accepted = _record_probes(patch, limit)
            result = est.estimate_diag_frob_sq(x, y, "fc1")

        if limit is not None:
            assert max(map(len, draws)) > limit
            assert [len(rows) for rows in accepted] == [len(rows) for rows in draws]

        return draws, torch.cat(accepted), rng.get_state(), result

    baseline, probes, state, estimate = run(None)
    retried, used, after, actual = run(capacity)

    assert torch.equal(used, probes)
    assert torch.equal(after, state)
    assert all(torch.equal(a, b) for a, b in zip(baseline, retried, strict=True))
    assert actual == estimate


def test_incomplete_draw_aborts_the_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Abort the estimate when a probe draw fails partway through."""
    est, _, x, y = _estimator(n_probes=6)

    def incomplete_draw(*args: Any, **kwargs: Any) -> Tensor:
        """Fail after drawing the bits, before the probes reach the estimator."""
        probes = rademacher_batch(*args, **kwargs)
        if len(probes) > 1:
            raise torch.cuda.OutOfMemoryError
        return probes

    monkeypatch.setattr(param_space, "rademacher_batch", incomplete_draw)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        est.estimate_diag_frob_sq(x, y, "fc1")


def test_retried_estimate_agrees_with_dense_hessian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying a product must count every probe once in the squared norm."""

    n, capacity = 8000, 2048
    est, model, x, y = _estimator(n_probes=n)
    model, x = model.double(), x.double()
    _, accepted = _record_probes(monkeypatch, capacity)

    torch.manual_seed(1)
    approx = est.estimate_diag_frob_sq(x, y, "fc1")
    assert max(map(len, accepted)) > capacity and sum(map(len, accepted)) == n

    hess, ranges = dense._exact_param_hessian(model, _LOSS, x, y)
    start, width = ranges["fc1"]
    block = slice(start, start + width)
    products = hess[block, block] @ torch.cat(accepted).double().T

    assert approx == pytest.approx(products.square().sum().item() / n, rel=1e-12)
    exact = dense._block_frob(hess, ranges, "fc1", "fc1") ** 2
    assert abs(exact - approx) / exact < 0.1


class _PermutedBlocks(nn.Module):
    """Two cross blocks with identical exact masses and different FP32 reduction orders."""

    def __init__(self) -> None:
        """Give each of three groups the same diagonal Hessian."""
        super().__init__()
        self.parts = nn.ParameterList(nn.Parameter(torch.ones(4)) for _ in range(3))

    def get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Assign one parameter vector to each group."""
        return {str(i): [p] for i, p in enumerate(self.parts)}

    def forward(self, weights: Tensor) -> Tensor:
        """Reverse the cross-block diagonal for the second pair."""
        a, b, c = self.parts
        diag = (a.square() + b.square() + c.square()).sum() / 2
        return diag + a @ (weights * b + weights.flip(0) * c)


def test_product_retry_keeps_both_rankings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identical signs are insufficient if the order of summation also changes."""
    weights = torch.rand(4, generator=torch.Generator().manual_seed(0))
    model = _PermutedBlocks()
    overlay = CoupleFacOverlay(max_pairs=1)

    def run() -> param_space.PhiReport:
        """Rank both scores on a fixed sequence of independent probes."""
        gen = torch.Generator().manual_seed(17)
        estimator = ParamBlockEstimator(model, lambda out, y: out, 10, generator=gen)
        return estimator.estimate_phi_report(weights, weights)

    baseline = run()
    _record_probes(monkeypatch, capacity=1)
    retried = run()
    assert overlay.select_mass(retried.offdiag_sq) == overlay.select_mass(baseline.offdiag_sq)
    assert overlay.select(retried.coupling, 0) == overlay.select(baseline.coupling, 0)

    assert retried == baseline


def test_persistent_limit_aborts_before_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    """A persistent allocation failure aborts coupling evaluation before ranking."""
    estimator, _, x, y = _estimator(n_probes=7)
    curvature = estimator.curvature(x, y)
    draws, accepted = _record_probes(monkeypatch, capacity=1, persistent=True)

    with pytest.raises(torch.cuda.OutOfMemoryError):
        curvature.coupling()
    assert len(accepted) == 1 and len(draws) == 2
    assert torch.equal(accepted[0], draws[0])


def test_failed_backward_that_consumes_randomness_aborts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Abort after a failed backward pass advances the probe generator."""
    _, model, x, y = _estimator(n_probes=6)
    rng = torch.Generator().manual_seed(41)
    estimator = ParamBlockEstimator(model, _LOSS, 6, generator=rng)

    grad = torch.autograd.grad
    interrupted = False

    def fail_after_random_draw(*args: Any, **kwargs: Any) -> tuple[Tensor, ...]:
        """Advance the probe stream before reporting a failed allocation."""
        nonlocal interrupted
        batched = kwargs.get("is_grads_batched") and len(kwargs["grad_outputs"]) > 1

        if batched and not interrupted:
            interrupted = True
            torch.rand(1, generator=rng)
            raise torch.cuda.OutOfMemoryError
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", fail_after_random_draw)
    with pytest.raises(RuntimeError):
        estimator.estimate_phi_report(x, y)


@pytest.mark.parametrize("new_estimator", [False, True])
def test_recalibration_cannot_silently_change_a_paired_draw(
    monkeypatch: pytest.MonkeyPatch, new_estimator: bool,
) -> None:
    """Compare request boundaries even on a backend where adjacent calls share a stream."""

    estimator, model, x, y = _estimator(n_probes=8)
    start = torch.get_rng_state()
    estimator.estimate_phi_report(x, y)
    if new_estimator:
        estimator = ParamBlockEstimator(model, _LOSS, 8, probe_layout=estimator.probe_layout)

    torch.set_rng_state(start)
    monkeypatch.setattr(ParamBlockEstimator, "_probe_chunk", lambda *_: 2)
    draws, _ = _record_probes(monkeypatch)
    with pytest.raises(RuntimeError):
        estimator.estimate_phi_report(x, y)

    assert [len(rows) for rows in draws] == [1]


@pytest.mark.parametrize("report", [False, True])
def test_independent_minibatches_can_recalibrate(
    monkeypatch: pytest.MonkeyPatch, report: bool,
) -> None:
    """An estimator can serve new draws on batches with different activation footprints."""

    estimator, _, x, y = _estimator(n_probes=8)

    def measure(rows: int) -> None:
        """Use a fresh graph for a single norm or for the whole report."""
        if report:
            estimator.estimate_phi_report(x[:rows], y[:rows])
        else:
            estimator.estimate_diag_frob_sq(x[:rows], y[:rows], "fc1")

    measure(len(x))
    monkeypatch.setattr(ParamBlockEstimator, "_probe_chunk", lambda *_: 2)
    draws, _ = _record_probes(monkeypatch)
    measure(4)
    assert max(map(len, draws)) == 2


def test_paired_layout_replays_shape_sensitive_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-call RNG cost makes even a width-preserving change of boundaries visible."""
    estimator, model, x, y = _estimator(n_probes=8)
    start = torch.get_rng_state()
    draws: list[Tensor] = []

    def draw(n: int, width: int, device: torch.device, rng: torch.Generator | None) -> Tensor:
        """Simulate a random backend where every call also consumes padding bits."""
        torch.rand(1, generator=rng)
        signs = rademacher_batch(n, width, device, rng)
        draws.append(signs)
        return signs

    monkeypatch.setattr(param_space, "rademacher_batch", draw)
    monkeypatch.setattr(ParamBlockEstimator, "_probe_chunk", lambda *_: 3)
    expected = estimator.estimate_phi_report(x, y)
    after = torch.get_rng_state()
    baseline = torch.cat([z.flatten() for z in draws])

    draws.clear()
    torch.set_rng_state(start)
    replay = ParamBlockEstimator(model, _LOSS, 8, probe_layout=estimator.probe_layout)
    assert replay.estimate_phi_report(x, y) == expected

    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(baseline, torch.cat([z.flatten() for z in draws]))
    with pytest.raises(RuntimeError):
        replay.estimate_phi_report(x, y, coupling_pairs=reversed(expected.coupling))


def test_measure_peak_is_a_no_op_off_cuda() -> None:
    """CPU allocations are outside the CUDA accounting window."""
    with memory.measure_peak(_CPU) as peak:
        torch.zeros(1000)

    assert peak == [0]
    assert memory.run_peak_allocated(_CPU) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_peak_reports_the_body_and_keeps_the_run_peak() -> None:
    """Measure only the peak above resident memory and retain the process peak separately."""
    device = torch.device("cuda")
    big = torch.empty(64 * 2**20, dtype=torch.uint8, device=device)
    torch.cuda.synchronize(device)

    before = torch.cuda.max_memory_allocated(device)
    with memory.measure_peak(device) as peak:
        torch.empty(16 * 2**20, dtype=torch.uint8, device=device)

    assert 16 * 2**20 <= peak[0] < 17 * 2**20
    assert memory.run_peak_allocated(device) >= before
    del big


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_measure_peak_windows_nest() -> None:
    """The outer measurement includes a larger transient in a nested window."""
    device = torch.device("cuda")

    with memory.measure_peak(device) as outer:
        with memory.measure_peak(device) as inner:
            torch.empty(48 * 2**20, dtype=torch.uint8, device=device)
        torch.empty(16 * 2**20, dtype=torch.uint8, device=device)

    assert 48 * 2**20 <= inner[0] < 49 * 2**20
    assert outer[0] >= inner[0]


def test_rademacher_draw_is_float_signs_from_a_seeded_generator() -> None:
    """Seeded draws give repeatable, approximately balanced unit signs."""
    gen = torch.Generator().manual_seed(7)
    z = rademacher_batch(4, 1000, _CPU, gen)

    assert z.dtype == torch.float32 and z.shape == (4, 1000)
    assert set(z.unique().tolist()) == {-1.0, 1.0}
    assert abs(z.mean().item()) < 0.1

    again = rademacher_batch(4, 1000, _CPU, torch.Generator().manual_seed(7))
    assert torch.equal(z, again)
    single = _rademacher(1000, _CPU, torch.Generator().manual_seed(7))
    assert single.shape == (1000,) and set(single.unique().tolist()) == {-1.0, 1.0}
