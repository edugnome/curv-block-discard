"""Record and freeze the branches of registered ReLU and MaxPool2d modules.

Use an idle model in eager mode. Recording covers registered
modules only. The caller supplies fresh buffers and controls random draws.
Sham replay uses out-of-place ReLU, so check it against the native model
before interpreting any changes in loss.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

Shape = tuple[int, ...]
Branch = nn.ReLU | nn.MaxPool2d

_UNSUPPORTED_POOLS: tuple[type[nn.Module], ...] = (nn.MaxPool1d, nn.MaxPool3d)
_UNSUPPORTED_POOLS += (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)
_UNSUPPORTED_POOLS += (nn.FractionalMaxPool2d, nn.FractionalMaxPool3d)


def _shape(value: Any) -> Shape:
    """Reject negative dimensions and non-integer sizes in a saved call."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("Invalid branch event shape")
    if any(type(n) is not int or n < 0 for n in value):
        raise ValueError("Invalid branch event shape")

    return tuple(value)


@dataclass(frozen=True)
class BranchEvent:
    """One module call with a mask or flattened spatial indices per image and channel."""

    module_path: str
    call_index: int
    kind: str

    input_shape: Shape
    output_shape: Shape
    pattern: Tensor

    def to_payload(self) -> dict[str, Any]:
        """Copy only the discrete pattern and the metadata needed to replay it."""
        data = dict(
            module_path=self.module_path, call_index=self.call_index, kind=self.kind
        )

        data.update(input_shape=self.input_shape, output_shape=self.output_shape)
        data["pattern"] = self.pattern.detach().cpu().clone()
        return data

    @classmethod
    def from_payload(cls, item: dict[str, Any]) -> BranchEvent:
        """Check shape, storage and index bounds before copying the reference pattern."""
        path = item.get("module_path")
        index, kind = item.get("call_index"), item.get("kind")

        if not isinstance(path, str) or type(index) is not int:
            raise ValueError("Invalid branch event identity")
        if kind not in ("relu", "pool"):
            raise ValueError(f"Unsupported branch operation: {kind}")

        before = _shape(item.get("input_shape"))
        after = _shape(item.get("output_shape"))
        pattern = item.get("pattern")
        dtype = torch.bool if kind == "relu" else torch.int64

        if not isinstance(pattern, Tensor) or pattern.device.type != "cpu":
            raise ValueError(f"Expected a CPU tensor for {kind}")

        detached = pattern.layout == torch.strided and not pattern.requires_grad
        if not detached or pattern.dtype != dtype:
            raise ValueError(f"Invalid {kind} pattern: expected detached {dtype}")

        if tuple(pattern.shape) != after:
            raise ValueError("Pattern shape differs from branch output")
        if kind == "relu" and before != after:
            raise ValueError("ReLU input and output shapes must match")

        if kind == "pool":
            nchw = len(before) == len(after) == 4 and before[:2] == after[:2]
            if not nchw or min(before[1:] + after[1:]) <= 0:
                raise ValueError("Pool patterns require NCHW shapes")

            spatial = before[2] * before[3]
            if bool(((pattern < 0) | (pattern >= spatial)).any()):
                raise ValueError("Pool pattern indices out of range")
        return cls(path, index, kind, before, after, pattern.clone())


@dataclass(frozen=True)
class BranchTape:
    """Detached masks and pool indices in execution order, including repeated calls."""

    events: tuple[BranchEvent, ...]

    def to_payload(self) -> dict[str, Any]:
        """Return an independent CPU record readable with ``weights_only=True``."""
        return {"version": 1, "events": [event.to_payload() for event in self.events]}

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> BranchTape:
        """Validate the call sequence of each module, including reused modules."""
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("Unsupported BranchTape payload version")

        raw = payload.get("events")
        if not isinstance(raw, (list, tuple)):
            raise ValueError("BranchTape events must be a sequence")

        events = []
        counts: dict[str, int] = {}
        kinds: dict[str, str] = {}

        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("Each branch event must be a dictionary")

            event = BranchEvent.from_payload(item)
            path = event.module_path

            if (
                event.call_index != counts.get(path, 0)
                or kinds.get(path, event.kind) != event.kind
            ):
                raise ValueError("Invalid branch event identity or call sequence")

            counts[path] = event.call_index + 1
            kinds[path] = event.kind
            events.append(event)
        return cls(tuple(events))

    def summary(self) -> dict[str, int]:
        """Count calls and report the size of their stored patterns in bytes."""
        relu = sum(e.kind == "relu" for e in self.events)
        pool = sum(e.kind == "pool" for e in self.events)
        counts = dict(calls=len(self.events), relu_calls=relu, pool_calls=pool)

        counts["elements"] = sum(e.pattern.numel() for e in self.events)
        counts["bytes"] = sum(
            e.pattern.numel() * e.pattern.element_size() for e in self.events
        )
        return counts


def _branch_modules(model: nn.Module) -> dict[str, Branch]:
    """Identify supported modules and detect nested sessions before patching."""
    modules = {}
    for path, module in model.named_modules():
        if getattr(module.forward, "_branch_session", False):
            raise RuntimeError("A branch session is already active")

        if isinstance(module, _UNSUPPORTED_POOLS):
            raise NotImplementedError("Only NCHW nn.MaxPool2d is supported")
        if not isinstance(module, (nn.ReLU, nn.MaxPool2d)):
            continue

        if type(module) not in (nn.ReLU, nn.MaxPool2d):
            raise NotImplementedError(
                "Custom ReLU and MaxPool2d modules are unsupported"
            )
        modules[path] = module

    return modules


def _pool(module: nn.MaxPool2d, x: Tensor) -> tuple[Tensor, Tensor]:
    """Use native pooling geometry and tie-breaking to select spatial indices."""
    window = (module.kernel_size, module.stride, module.padding)
    return F.max_pool2d(
        x, *window, module.dilation, module.ceil_mode, return_indices=True
    )


class _Session:
    """Replace the forward methods temporarily and track each call on the branch tape."""

    def __init__(
        self, model: nn.Module, tape: BranchTape | None, mode: str = "sham"
    ) -> None:
        """Check the recorded module identities before changing the model."""

        self.model, self.mode = model, mode
        self.recording = tape is None
        self.events: list[BranchEvent] = [] if tape is None else list(tape.events)

        self.position = self.root_calls = 0
        self.active = False
        self.counts: dict[str, int] = {}
        self.patterns: dict[int, Tensor] = {}
        self.cleanup = ExitStack()

        self.modules = _branch_modules(model)

        for event in self.events:
            target = self.modules.get(event.module_path)
            kind = "relu" if isinstance(target, nn.ReLU) else "pool"
            if target is None or kind != event.kind:
                raise RuntimeError("Recorded branch does not match model")

    def _patch(self, module: nn.Module, forward: Callable) -> None:
        """Remember whether the instance overrides its class's forward method."""
        if "forward" in module.__dict__:
            self.cleanup.callback(setattr, module, "forward", module.forward)
        else:
            self.cleanup.callback(delattr, module, "forward")

        forward._branch_session = True  # type: ignore[attr-defined]
        module.forward = forward  # type: ignore[method-assign]

    def _root(self, original: Callable) -> Callable:
        """Reset the tape for each pass through the model and reject incomplete replays."""

        def root_forward(*args: Any, **kwargs: Any) -> Any:
            """Run one complete traversal, releasing the active flag even on failure."""
            if self.active:
                raise RuntimeError("A forward pass through the model is already in progress")
            if self.recording and self.root_calls:
                raise RuntimeError("Reference recording requires one forward pass through the model")

            self.root_calls += 1
            self.position = 0
            self.counts.clear()
            self.active = True

            try:
                result = original(*args, **kwargs)
                if not self.recording and self.position != len(self.events):
                    raise RuntimeError("Branch event sequence ended with missing calls")
                return result

            finally:
                self.active = False

        return root_forward

    @contextmanager
    def installed(self) -> Iterator[None]:
        """Patch operations before the root, which may itself be a branch module."""
        with self.cleanup:
            for path, module in self.modules.items():
                self._patch(module, self._operation(path, module))

            self._patch(self.model, self._root(self.model.forward))
            yield

    def _event(self, path: str, index: int, kind: str, shape: Shape) -> BranchEvent:
        """Match by call position and identity even if several calls share a shape."""
        if self.position >= len(self.events):
            raise RuntimeError("Branch event sequence contains extra calls")
        event = self.events[self.position]

        if (path, index, kind) != (event.module_path, event.call_index, event.kind):
            raise RuntimeError("Branch event sequence or call identity does not match")
        if shape != event.input_shape:
            raise RuntimeError("Branch input shape differs from reference")
        return event

    def _frozen(self, event: BranchEvent, x: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the reference mask or gather to the current preactivation."""
        pattern = self.patterns.get(self.position, event.pattern)
        if pattern.device != x.device:
            pattern = pattern.to(device=x.device)
        self.patterns[self.position] = pattern

        if event.kind == "relu":
            return x * pattern, pattern
        selected = x.flatten(2).gather(2, pattern.flatten(2))
        return selected.reshape(event.output_shape), pattern

    def _operation(self, path: str, module: Branch) -> Callable:
        """Select native or frozen behaviour separately for every invocation."""
        kind = "relu" if isinstance(module, nn.ReLU) else "pool"
        frozen = not self.recording and self.mode in (kind, "both")

        def forward(input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
            """Record or replay one branch, preserving the module's return type."""
            if not self.active:
                raise RuntimeError("Branch calls must occur during a forward pass through the model")
            if not isinstance(input, Tensor):
                raise TypeError("Branch operations require tensor input")

            if kind == "pool" and input.ndim != 4:
                raise NotImplementedError("MaxPool2d requires NCHW input")
            index = self.counts.get(path, 0)
            self.counts[path] = index + 1
            shape = tuple(input.shape)

            event = None if self.recording else self._event(path, index, kind, shape)
            if frozen:
                assert event is not None
                output, pattern = self._frozen(event, input)
                indices = pattern

            elif isinstance(module, nn.ReLU):
                if self.recording:
                    # In-place ReLU destroys the preactivation needed for the mask.
                    pattern = input.detach() > 0
                output = F.relu(input, inplace=self.recording and module.inplace)

            else:
                output, indices = _pool(module, input)

                if self.recording:
                    spatial = input.shape[2] * input.shape[3]
                    if bool(((indices < 0) | (indices >= spatial)).any()):
                        raise NotImplementedError("No real pool winner")
                    pattern = indices.detach().clone()

            if event is None:
                call = BranchEvent(
                    path, index, kind, shape, tuple(output.shape), pattern
                )
                self.events.append(call)

            elif tuple(output.shape) != event.output_shape:
                raise RuntimeError("Branch output shape differs from reference")

            self.position += 1
            if isinstance(module, nn.MaxPool2d) and module.return_indices:
                # Clone frozen indices to keep the cached tape isolated from callers.
                return output, indices.clone() if frozen else indices
            return output

        return forward


def record_branches(model: nn.Module, forward: Callable[[], Any]) -> BranchTape:
    """Record one reference pass using the caller's model mode and random state."""
    session = _Session(model, None)
    with session.installed():
        forward()

        if session.root_calls != 1:
            raise RuntimeError("Reference recording requires one forward pass through the model")

    return BranchTape(tuple(session.events))


@contextmanager
def branch_intervention(
    model: nn.Module, tape: BranchTape, mode: str
) -> Iterator[None]:
    """Freeze ReLU masks, pool indices or both; sham keeps both live.

    Existing hooks remain in place. CPU patterns move to the input device on
    first use and stay there only for this context.
    """

    if mode not in ("sham", "relu", "pool", "both"):
        raise ValueError(
            "Choose sham, relu, pool or both; run native forward passes outside the context"
        )

    session = _Session(model, tape, mode)
    with session.installed():
        yield
