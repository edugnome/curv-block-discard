"""Estimate how much of a loss Hessian lies outside a parameter partition.

For groups v and w, differentiate the scalar product of the gradient in w
with a probe z with respect to the parameters in v. This yields the matrix-free product
H_vw z. The mean squared product norm estimates ||H_vw||_F².

Phi is the off-block share of ||H||_F² for these groups. K-FAC approximates
blocks of the Fisher matrix and may use a different partition, so its
approximation error is a separate quantity.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import Parameter
from torch.utils.hooks import RemovableHandle

from ._estimators import HVPClosure, rademacher_batch, rademacher_signs
from .memory import measure_peak
from .metrics import coupling_from_norms
from .types import LayerID
from .types import PhiReport as PhiReport

_EPS = 1e-12
_SEED_HIGH = 2**62
_PROBE_MEM_FRACTION = 0.25
_PROBE_ELEM_BUDGET = 1 << 25


class ParamGroupedModel(Protocol):
    """A model with an ordered partition of its trainable parameters."""

    def __call__(self, x: Tensor) -> Tensor:
        """Return the predictions used by the loss."""
        ...

    def get_param_groups(self) -> dict[LayerID, list[Parameter]]:
        """List each trainable parameter once, in the order used for flat vectors."""
        ...


@dataclass(frozen=True)
class ParamCurvature:
    """Loss, detached gradient and Hessian actions from a single forward pass.

    The gradient and HVP use group order, which must also match the step and
    preconditioner. The closures retain the gradient graph until released.
    Call either ``coupling`` or ``block_report`` to sample the blocks; each
    call draws new probes. The latter also returns the unnormalised scores.
    After either call, ``probe_layout()`` gives the latest draw shapes.
    """

    loss: float
    flat_grad: Tensor
    hvp: HVPClosure
    coupling: Callable[[], dict[tuple[LayerID, LayerID], float]]
    block_report: Callable[[], PhiReport] | None = None

    probe_layout: Callable[[], dict[_Pair, BlockDraws]] | None = None


@dataclass
class _ParamGraph:
    """First derivatives grouped by parameter block, with their graph retained."""

    names: list[LayerID]
    params: dict[LayerID, list[Parameter]]
    grads: dict[LayerID, list[Tensor]]
    dims: dict[LayerID, int]

    device: torch.device
    loss: float
    record_layout: bool = False

    @property
    def all_params(self) -> list[Parameter]:
        """Return the tensors in the order of the flat parameter vector."""
        return [p for name in self.names for p in self.params[name]]

    @property
    def all_grads(self) -> list[Tensor]:
        """Match each derivative to its entry in ``all_params``."""
        return [g for name in self.names for g in self.grads[name]]

    @property
    def total_dim(self) -> int:
        """Count scalar coordinates across all groups."""
        return sum(self.dims[name] for name in self.names)


def _has_graph(value: Tensor) -> bool:
    """Require gradient recording before interpreting an absent derivative graph."""
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("Hessian products require gradient recording")
    return value.requires_grad


def _derivatives(
    scalar: Tensor, params: list[Parameter], *, create_graph: bool = False,
) -> list[Tensor]:
    """Keep disconnected coordinates in place, including a wholly constant scalar."""
    if not _has_graph(scalar):
        return [torch.zeros_like(p) for p in params]

    grads = torch.autograd.grad(
        scalar, params, retain_graph=True, create_graph=create_graph, allow_unused=True
    )

    return [
        g if g is not None else torch.zeros_like(p)
        for p, g in zip(params, grads, strict=True)
    ]


class _LeanFullProbe:
    """Evaluate ||H z||² using parameter-wise probe slices and squared norms.

    Each gradient hook adds its Rademacher slice to the incoming cotangent.
    A hook on each parameter adds the squared norm of its product slice to
    the total and clears the gradient. Seeds are assigned in parameter order,
    independently of the order in which autograd visits the hooks.
    """

    def __init__(
        self, params: list[Parameter], grads: list[Tensor], device: torch.device
    ) -> None:
        """Omit constant first derivatives: their Hessian columns vanish."""

        self._params = params
        self._grads = [g for g in grads if g.requires_grad]
        self._device = device
        self._seeds: list[int] = []
        self._total = torch.zeros((), device=device)

        self._handles: list[RemovableHandle] = []
        self._stashed: list[Tensor | None] = []

    @property
    def n_slices(self) -> int:
        """Return the number of independent seeds needed for one product."""
        return len(self._grads)

    def __enter__(self) -> _LeanFullProbe:
        """Save any accumulated gradients before installing the temporary hooks."""
        self._stashed = [p.grad for p in self._params]

        try:
            self._install_hooks()
        except BaseException:
            self.__exit__()
            raise

        return self

    def _install_hooks(self) -> None:
        """Track each handle immediately so partial installation can be undone."""
        for p in self._params:
            p.grad = None
            self._handles.append(p.register_post_accumulate_grad_hook(self._drain))

        for i, g in enumerate(self._grads):
            self._handles.append(g.register_hook(self._injector(i, g)))

    def __exit__(self, *exc: object) -> None:
        """Remove the hooks and restore the original gradient objects."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

        for p, g in zip(self._params, self._stashed, strict=True):
            p.grad = g

    def __call__(self, seeds: list[int]) -> Tensor:
        """Sum the squared product norms for the specified probe slices."""
        if len(seeds) != self.n_slices:
            raise ValueError(f"expected {self.n_slices} seeds, got {len(seeds)}")

        self._seeds = seeds
        self._total = torch.zeros((), device=self._device)
        if self._grads:
            # Expanded scalars let the hooks supply one slice at a time.
            zeros = [g.new_zeros(()).expand(g.shape) for g in self._grads]

            torch.autograd.backward(
                self._grads, grad_tensors=zeros, inputs=self._params, retain_graph=True
            )
        return self._total

    def _drain(self, p: Tensor) -> None:
        """Square the slice norm in its own dtype, then add its FP32 value."""
        g = p.grad
        if g is not None:
            with torch.no_grad():
                self._total = self._total + torch.linalg.vector_norm(g).square().float()

            p.grad = None

    def _injector(self, index: int, g: Tensor) -> Callable[[Tensor], Tensor]:
        """Bind the probe seed index and the gradient's shape and dtype as metadata."""
        shape, dtype = tuple(g.shape), g.dtype

        def inject(incoming: Tensor) -> Tensor:
            """Keep contributions from other roots sharing or feeding this node."""
            gen = torch.Generator(device=self._device).manual_seed(self._seeds[index])
            signs = rademacher_signs(shape, self._device, gen, dtype)
            return signs.add_(incoming)

        return inject


def _probe_state(device: torch.device, generator: torch.Generator | None) -> Tensor | None:
    """Copy the current RNG state for the next draw, leaving the stream in place."""
    if generator is not None:
        return generator.get_state()

    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "cpu":
        return torch.get_rng_state()
    return None


@dataclass(frozen=True)
class BlockDraws:
    """One calibration row, then batches of at most ``batch`` rows until ``count``."""

    device: torch.device
    width: int
    count: int
    batch: int


_Pair = tuple[LayerID, LayerID]


@dataclass
class _BatchedBlock:
    """A retained gradient in one group and the parameters of the output group."""

    flat_grad: Tensor
    out_params: list[Parameter]
    generator: torch.Generator | None = None

    def products(self, probes: Tensor) -> tuple[Tensor | None, ...]:
        """Return one batch of products per output tensor, or None if disconnected."""
        if not _has_graph(self.flat_grad):
            return (None,) * len(self.out_params)

        return torch.autograd.grad(
            self.flat_grad, self.out_params, grad_outputs=probes,
            retain_graph=True, allow_unused=True, is_grads_batched=True,
        )

    @staticmethod
    def add_squares(
        total: Tensor, grads: tuple[Tensor | None, ...], count: int
    ) -> Tensor:
        """Accumulate in parameter order, leaving the input total intact on failure."""

        for g in grads:
            if g is not None:
                total = total + (g.reshape(count, -1) ** 2).sum()
        return total

    def _check_stream(self, before: Tensor | None) -> None:
        """Only a failed product that left the generator untouched may run again."""
        after = _probe_state(self.flat_grad.device, self.generator)
        if before is None or after is None or not torch.equal(before, after):
            raise RuntimeError("Cannot verify the probe stream after a failed product")

    def accumulate(self, total: Tensor, probes: Tensor) -> Tensor:
        """Retry the original batch once, keeping the draw and reduction intact.

        Even with the same signs, a smaller batch can change the products and
        the rounding of their sum, reversing the order of nearly tied pairs.
        """
        before = _probe_state(probes.device, self.generator)

        try:
            return self.add_squares(total, self.products(probes), len(probes))
        except torch.cuda.OutOfMemoryError:
            self._check_stream(before)

        # The exception traceback can keep buffers from the failed backward pass alive.
        if probes.is_cuda:
            torch.cuda.empty_cache()

        try:
            return self.add_squares(total, self.products(probes), len(probes))
        except torch.cuda.OutOfMemoryError as error:
            reason = f"Cannot replay {len(probes)} probes without changing the product or reduction order"
            raise torch.cuda.OutOfMemoryError(reason) from error


class ParamBlockEstimator:
    """Estimate parameter-block norms with Rademacher probes on the model device.

    The optional generator supplies both block probes and per-tensor seeds
    for full products. Otherwise draws use the device's default generator.
    Replaying the last report from the same RNG state requires the same
    calibrated draw shapes. For a paired report on a new estimator, pass
    the first estimator's ``probe_layout`` and start the same generator
    stream. On CUDA, both the stream and the shapes determine the draws.
    """

    def __init__(
        self, model: ParamGroupedModel, loss_fn: Callable[[Tensor, Tensor], Tensor],
        n_probes: int = 30, *, generator: torch.Generator | None = None,
        probe_layout: Mapping[_Pair, BlockDraws] | None = None,
    ) -> None:
        """Use ``n_probes`` independent vectors for each estimated squared norm."""

        self._model = model
        self._loss_fn = loss_fn
        self._n_probes = n_probes
        self._generator = generator

        self._fixed_layout = probe_layout is not None
        self._probe_layout = dict(probe_layout) if probe_layout is not None else {}
        self._report_start: Tensor | None = None

    @property
    def probe_layout(self) -> dict[_Pair, BlockDraws]:
        """Copy the last report's calibrated request shapes, in order of first use."""
        return self._probe_layout.copy()

    def _replaying(self, device: torch.device) -> bool:
        """Reuse a fixed layout or the last calibration when rewinding the stream."""
        if self._fixed_layout:
            return True

        previous = self._report_start
        current = _probe_state(device, self._generator)
        if previous is not None and current is not None and torch.equal(current, previous):
            return True

        self._report_start = current
        self._probe_layout.clear()
        return False

    def _check_draws(self, pair: _Pair, draws: BlockDraws) -> None:
        """Reject incompatible calibration before the first variable-sized draw."""
        if self._fixed_layout and pair not in self._probe_layout:
            raise RuntimeError(f"Missing probe layout for block {pair}")

        expected = self._probe_layout.setdefault(pair, draws)
        if draws != expected:
            raise RuntimeError(f"Probe layout changed for {pair}: {expected} -> {draws}")

    def estimate_block_frob_norm(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Estimate ||H_vw||_F with probes supported on group w."""
        graph = self._grad_graph(x, y)
        return self._block_frob_sq(graph, layer_v, layer_w) ** 0.5

    def estimate_full_frob_sq(self, x: Tensor, y: Tensor) -> float:
        """Estimate the squared Frobenius norm of the full Hessian."""
        return self._full_frob_sq(self._grad_graph(x, y))

    def estimate_diag_frob_sq(self, x: Tensor, y: Tensor, layer_v: LayerID) -> float:
        """Estimate ||H_vv||_F² for one diagonal block."""
        return self._block_frob_sq(self._grad_graph(x, y), layer_v, layer_v)

    def estimate_phi(self, x: Tensor, y: Tensor) -> float:
        """Estimate Phi with independent full and diagonal probes.

        The estimate can be negative. A near-zero denominator gives NaN.
        """
        graph = self._grad_graph(x, y)
        full_sq = self._full_frob_sq(graph)
        if full_sq < _EPS:
            return math.nan

        diag_sq = sum(self._block_frob_sq(graph, name, name) for name in graph.names)
        return 1.0 - diag_sq / full_sq

    def estimate_phi_report(
        self, x: Tensor, y: Tensor, *,
        coupling_pairs: Iterable[tuple[LayerID, LayerID]] | None = None,
    ) -> PhiReport:
        """Measure Phi, diagonal norms and pairwise coupling on one graph.

        By default each unordered pair contributes twice to the full squared
        norm by symmetry. Supplying any iterable, including an empty one,
        limits the pair measurements and uses independent full probes instead.
        """
        return self._block_report(self._grad_graph(x, y), coupling_pairs)

    def _block_report(
        self,
        graph: _ParamGraph,
        coupling_pairs: Iterable[tuple[LayerID, LayerID]] | None = None,
    ) -> PhiReport:
        """Reuse each block estimate in both the raw scores and their normalisation."""

        pairs = (
            combinations(graph.names, 2) if coupling_pairs is None else coupling_pairs
        )

        if self._replaying(graph.device):
            pairs = tuple(pairs)
            order = [(name, name) for name in graph.names] + list(pairs)
            if order != list(self._probe_layout):
                raise RuntimeError("Block order differs from the reference probe layout")

        graph.record_layout = True
        diag_sq = {v: self._block_frob_sq(graph, v, v) for v in graph.names}
        diag_frob = {v: s**0.5 for v, s in diag_sq.items()}

        coupling: dict[tuple[LayerID, LayerID], float] = {}
        offdiag_sq = 0.0
        raw = {}

        for v, w in pairs:
            block_sq = self._block_frob_sq(graph, v, w)
            raw[(v, w)] = block_sq
            offdiag_sq += block_sq

            coupling[(v, w)] = coupling_from_norms(
                block_sq**0.5, diag_frob[v], diag_frob[w]
            )

        diag_total = sum(diag_sq.values())
        if coupling_pairs is None:
            full_sq = diag_total + 2.0 * offdiag_sq
        else:
            full_sq = self._full_frob_sq(graph)

        phi = math.nan if full_sq < _EPS else 1.0 - diag_total / full_sq
        return PhiReport(
            phi=phi, diag_frob=diag_frob, coupling=coupling, offdiag_sq=raw
        )

    def estimate_coupling(
        self, x: Tensor, y: Tensor, layer_v: LayerID, layer_w: LayerID
    ) -> float:
        """Normalise a cross-block norm by the geometric mean of the diagonal norms.

        Sampling noise alone can push an estimate above the positive
        semidefinite bound of one for exact norms.
        """

        graph = self._grad_graph(x, y)
        r_vw = self._block_frob_sq(graph, layer_v, layer_w) ** 0.5
        r_vv = self._block_frob_sq(graph, layer_v, layer_v) ** 0.5
        r_ww = self._block_frob_sq(graph, layer_w, layer_w) ** 0.5
        return coupling_from_norms(r_vw, r_vv, r_ww)

    def curvature(self, x: Tensor, y: Tensor) -> ParamCurvature:
        """Build the gradient graph once, avoiding a second BatchNorm update."""
        graph = self._grad_graph(x, y)
        flat_grad = torch.cat([g.reshape(-1) for g in graph.all_grads]).detach()
        hvp = self._cross_block_hvp(graph.all_params, graph.all_grads)

        def report() -> PhiReport:
            """Draw probes only when requested, on the same minibatch graph."""
            return self._block_report(graph)

        return ParamCurvature(
            graph.loss, flat_grad, hvp, lambda: report().coupling, report,
            lambda: self.probe_layout,
        )

    def _grad_graph(self, x: Tensor, y: Tensor) -> _ParamGraph:
        """Retain the loss gradient for repeated differentiation by block."""
        groups = self._model.get_param_groups()
        names = list(groups)
        params = {name: list(groups[name]) for name in names}

        flat_params = [p for name in names for p in params[name]]
        loss = self._loss_fn(self._model(x), y)
        flat_grads = _derivatives(loss, flat_params, create_graph=True)

        grads: dict[LayerID, list[Tensor]] = {}
        dims: dict[LayerID, int] = {}
        offset = 0

        for name in names:
            k = len(params[name])
            grads[name] = list(flat_grads[offset : offset + k])
            dims[name] = sum(p.numel() for p in params[name])
            offset += k

        return _ParamGraph(
            names, params, grads, dims, flat_params[0].device, loss.item()
        )

    def _block_frob_sq(self, graph: _ParamGraph, v: LayerID, w: LayerID) -> float:
        """Restrict both the probes and the product to the requested groups."""
        pair = (v, w) if graph.record_layout or self._fixed_layout else None
        return self._frob_sq_batched(
            graph.params[v], graph.grads[w], graph.dims[w], pair=pair
        )

    def _full_frob_sq(self, graph: _ParamGraph) -> float:
        """Stream full Hessian products one at a time to limit peak memory."""
        total = torch.zeros((), device=graph.device)
        with _LeanFullProbe(graph.all_params, graph.all_grads, graph.device) as probe:
            for _ in range(self._n_probes):
                total = total + probe(self._probe_seeds(probe.n_slices, graph.device))

        return (total / self._n_probes).item()

    def _probe_seeds(self, n: int, device: torch.device) -> list[int]:
        """Assign one seed to each non-constant gradient in group order."""
        gen = self._generator
        where = device if gen is None else gen.device
        return torch.randint(0, _SEED_HIGH, (n,), device=where, generator=gen).tolist()

    def _frob_sq_batched(
        self, out_params: list[Parameter], grad_probe: list[Tensor], dim_probe: int,
        *, pair: _Pair | None = None,
    ) -> float:
        """Estimate ||H_vw||_F² using the calibration probe and fixed batches.

        Only a completed draw can be reused. A failed draw or calibration
        aborts the estimate to avoid continuing from an unknown RNG position.
        """

        flat_grad = torch.cat([g.reshape(-1) for g in grad_probe])
        block = _BatchedBlock(flat_grad, out_params, self._generator)
        device = flat_grad.device
        total = torch.zeros((), device=device)

        if self._n_probes <= 0:
            return (total / self._n_probes).item()

        # Measure peak memory for the draw and backward pass before reducing the products.
        with measure_peak(device) as peak:
            probes = rademacher_batch(1, dim_probe, device, self._generator)
            grads = block.products(probes)

        per_probe_elems = dim_probe + sum(p.numel() for p in out_params)
        draw_size = self._probe_chunk(peak[0], per_probe_elems, device)
        if pair is not None:
            batch = min(draw_size, self._n_probes - 1)
            self._check_draws(pair, BlockDraws(device, dim_probe, self._n_probes, batch))

        total = block.add_squares(total, grads, 1)
        del probes, grads

        for start in range(1, self._n_probes, draw_size):
            count = min(draw_size, self._n_probes - start)
            probes = rademacher_batch(count, dim_probe, device, self._generator)
            total = block.accumulate(total, probes)
            del probes

        return (total / self._n_probes).item()

    def _probe_chunk(
        self, probe_bytes: int, per_probe_elems: int, device: torch.device
    ) -> int:
        """Size CUDA draws from total device memory, independently of other allocations.

        On CPU, estimate memory from the probe and product entries. This budget
        omits transient backward buffers.
        """

        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory
            chunk = int(total * _PROBE_MEM_FRACTION) // max(1, probe_bytes)
        else:
            chunk = _PROBE_ELEM_BUDGET // max(1, per_probe_elems)

        return max(1, min(self._n_probes, chunk))

    @staticmethod
    def _cross_block_hvp(
        out_params: list[Parameter], grad_probe: list[Tensor]
    ) -> HVPClosure:
        """Map a flat vector in the gradient group to a product in the output group."""
        flat_grad = torch.cat([g.reshape(-1) for g in grad_probe])

        def hvp(z: Tensor) -> Tensor:
            """Differentiate only the gradient, holding the supplied direction fixed."""
            dot = flat_grad.dot(z.detach())
            grads = _derivatives(dot, out_params)
            return torch.cat([g.reshape(-1) for g in grads])

        return hvp
