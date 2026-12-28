"""Measure two parameter partitions at fixed weights and inputs."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from off_block_hessian.experiments.crossing import verify
from off_block_hessian.experiments.crossing.verify import metadata_check, write_json

Record = dict[str, Any]

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Mapping
    from subprocess import Popen
    from types import FrameType, ModuleType

    import torch

    from off_block_hessian.experiments.models import SegmentedResNet18
    from off_block_hessian.hessian import ParamGroupedModel

    Worker = Callable[[Record, Path, float], Record]
    Finalizer = Callable[[float], Record]
    Clock = Callable[[], float]
    Signal = Callable[[int, int], None]
    Environment = dict[str, str]

ADAPTATION: Record = {
    "enabled": True,
    "internal_retry_count": "UNAVAILABLE",
    "internal_chunk_history": "UNAVAILABLE",
}

ADAPTATION.update(
    exact_draw_replay_claimed=False,
    retained_budget="successful observations, not all attempted kernels; internal retry work is inside wall cap",
)


def launch_guard(reviewed: bool, visible: str | None) -> None:
    """Require an explicit launch and exactly one visible GPU."""
    if not reviewed:
        raise ValueError(
            "scientific execution requires explicit --execute-reviewed acknowledgement"
        )

    if not visible or "," in visible or visible.strip() != visible or visible == "-1":
        raise ValueError(
            "operator must assign exactly one available GPU in CUDA_VISIBLE_DEVICES"
        )


def create_output(path: Path | str) -> None:
    """Create the campaign directory and raise an error if it already exists."""
    Path(path).mkdir(exist_ok=False)


def _signal_group(kill_group: Signal, pid: int, sig: int) -> None:
    """Signal the worker group and tolerate an already exited group."""
    try:
        kill_group(pid, sig)
    except ProcessLookupError:
        return


def communicate_capped(
    process: Popen[str], timeout: float, grace: float, kill_group: Signal | None = None
) -> Record:
    """Read worker output within a deadline and reap a timed-out worker."""

    import signal
    import subprocess

    if kill_group is None:
        kill_group = os.killpg

    reaped = False
    stdout: str | bytes | None

    for sig in (None, signal.SIGTERM, signal.SIGKILL):
        if sig is not None:
            _signal_group(kill_group, process.pid, sig)
        duration = max(0, timeout) if sig is None else grace

        try:
            stdout, _ = process.communicate(timeout=duration)
        except subprocess.TimeoutExpired as e:
            stdout = e.output or ""
            continue

        reaped = True
        break

    # Keep partial output when reaping fails; the caller must stop launching workers.
    if not reaped and isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace")

    result: Record = dict(timed_out=sig is not None, returncode=process.returncode)
    result.update(stdout=stdout or "", reaped=reaped)
    return result


def capped_subprocess(
    command: list[str], timeout: float, grace: float = 2, env: Environment | None = None
) -> Record:
    """Start a worker in its own process group and enforce its deadline."""
    import signal
    import subprocess

    started = time.monotonic()
    pipes: Record = dict(
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )

    process = subprocess.Popen(
        command, text=True, start_new_session=True, env=env, **pipes
    )

    try:
        remaining = max(0, timeout - (time.monotonic() - started))
        result = communicate_capped(process, remaining, grace)
    except BaseException as e:
        _signal_group(os.killpg, process.pid, signal.SIGTERM)

        result = communicate_capped(process, grace, grace)
        result["supervisor_interruption"] = repr(e)
        result["returncode"] = result["returncode"] or -1

    result["elapsed_seconds"] = time.monotonic() - started
    return result


def _record_process(path: Path, row: Record, outcome: Record) -> None:
    """Keep the combined output and count only published pairs, even on failure."""
    write_json(path / "subprocess.json", outcome)
    row["subprocess"] = {k: v for k, v in outcome.items() if k != "stdout"}

    with open(path / "stdout-stderr.txt", "x") as f:
        f.write(outcome.get("stdout", ""))
    row["complete_pairs"] = len(list(path.glob("pair-*.json")))


def _run_cell(
    worker: Worker, cell: Record, path: Path, row: Record, timeout: float
) -> str | None:
    """Attempt the cell once and return the reason for stopping on failure."""

    try:
        path.mkdir(exist_ok=False)
        outcome = worker(cell, path, timeout)
        _record_process(path, row, outcome)

        if outcome["timed_out"] or outcome["elapsed_seconds"] > timeout:
            row["status"] = "timed_out"
            return "cell_or_campaign_cap"

        failed = not outcome.get("reaped", True) or outcome["returncode"] != 0
        marker = path / "cell-complete.json"
        if failed or not marker.is_file() or row["complete_pairs"] != 30:
            row["status"] = "failed"
            return "surfaced_failure_or_incomplete_cell"

        row["status"] = "complete"
    except BaseException as e:
        row.update(status="failed", error=repr(e))
        row["complete_pairs"] = len(list(path.glob("pair-*.json")))
        return "supervisor_failure"

    return None


def _finish_campaign(result: Record, elapsed: float, campaign_cap: float) -> None:
    """Require all pairs, successful preservation and a campaign within budget."""
    result["elapsed_seconds"] = elapsed
    result["complete"] = all(c["status"] == "complete" for c in result["cells"])

    if result.get("preservation", {}).get("status", "PASS") != "PASS":
        result["complete"] = False
        result["stop_reason"] = (
            result["stop_reason"] or "preservation_unavailable_or_failed"
        )

    if elapsed > campaign_cap:
        result["complete"] = False
        result["stop_reason"] = "campaign_cap"

    if result["complete"]:
        result["stop_reason"] = "fixed_budget_complete"


def supervise(
    root: Path | str, manifest_hash: str, worker: Worker, cells: list[Record],
    campaign_cap: float, cell_cap: float, clock: Clock = time.monotonic,
    finalizer: Finalizer | None = None, started: float | None = None,
) -> Record:
    """Run each cell in order and stop on failure or deadline expiry."""

    started = clock() if started is None else started
    rows = [dict(c, status="not_started", complete_pairs=0) for c in cells]
    result: Record = dict(schema=1, manifest_sha256=manifest_hash, cells=rows)
    result.update(complete=False, caps=dict(verify.CAPS), stop_reason=None)
    result["adaptation"] = dict(ADAPTATION)

    for i, cell in enumerate(cells):
        remaining = campaign_cap - (clock() - started)
        if remaining <= 0:
            result["stop_reason"] = "campaign_cap"
            break

        path = Path(root) / cell["id"]
        reason = _run_cell(worker, cell, path, rows[i], min(cell_cap, remaining))
        if reason is not None:
            result["stop_reason"] = reason
            break

    if finalizer is not None:
        remaining = campaign_cap - (clock() - started)

        try:
            result["preservation"] = finalizer(max(0, remaining))
        except BaseException as e:
            result["preservation"] = {"status": "FAIL", "errors": [repr(e)]}

    _finish_campaign(result, clock() - started, campaign_cap)
    write_json(Path(root) / "campaign.json", result)
    return result


def reconstruct(raw: Record, names: list[str]) -> Record:
    """Recover squared norms from the measured diagonal norms and Phi."""
    import math

    phi, norms = float(raw["phi"]), raw["diag_frob"]
    if list(norms) != names:
        raise ValueError("returned diagonal group names/order mismatch")
    if not math.isfinite(phi) or phi >= 1:
        raise ValueError("Reconstructing the squared norm requires a finite Phi below one")

    values = [float(norms[n]) for n in names]
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid diagonal norm")

    # A finite-probe estimate of Phi can be negative.
    d = [x * x for x in values]
    total = math.fsum(d)
    f = total / (1 - phi)

    finite = all(math.isfinite(x) for x in d) and math.isfinite(f)
    if not finite or f <= 0 or total <= 0:
        raise ValueError("invalid reconstructed squared domain")

    result: Record = dict(diag_sq=d, full_sq=f, phi_returned=phi)
    result["diag_frob_returned"] = dict(zip(names, values, strict=False))
    return result


def partition_contract(
    groups: Mapping[str, list[torch.nn.Parameter]],
    named_parameters: Mapping[str, torch.nn.Parameter],
    expected: list[Record],
) -> list[Record]:
    """Match the assigned parameter groups to the ordered manifest partition."""

    trainable = {id(p): n for n, p in named_parameters.items() if p.requires_grad}
    claimed: set[int] = set()
    actual = []

    for name, params in groups.items():
        ids = [id(p) for p in params]
        unique = set(ids)
        repeated = len(unique) != len(ids) or bool(unique & claimed)

        if not ids or repeated or not unique <= trainable.keys():
            raise ValueError("empty, overlapping or foreign parameters in partition")

        claimed.update(ids)
        size = sum(p.numel() for p in params)
        owners = [trainable[x] for x in ids]
        actual.append(dict(name=name, size=size, parameters=owners))

    if claimed != set(trainable) or actual != expected:
        raise ValueError("partition coverage/order/size/ownership mismatch")
    return actual


def tensor_identity(name: str, tensor: torch.Tensor, kind: str) -> Record:
    """Record a tensor’s shape, type and content checksum."""
    import hashlib

    cpu = tensor.detach().cpu().contiguous()
    identity: Record = dict(name=name, kind=kind, shape=list(cpu.shape))
    identity["dtype"] = str(cpu.dtype)
    identity["sha256"] = hashlib.sha256(cpu.numpy().tobytes(order="C")).hexdigest()
    return identity


def state_identity(
    state: Mapping[str, torch.Tensor], parameter_names: set[str]
) -> list[Record]:
    """Record the identity of every parameter and persistent buffer."""

    return [
        tensor_identity(n, t, "parameter" if n in parameter_names else "buffer")
        for n, t in sorted(state.items())
    ]


def assert_tensor_schema(identities: list[Record], expected: list[Record]) -> None:
    """Reject a tensor schema that differs from the declared one."""
    from operator import itemgetter

    actual = [{k: t[k] for k in ("name", "shape", "kind", "dtype")} for t in identities]
    by_name = itemgetter("name")

    if sorted(actual, key=by_name) != sorted(expected, key=by_name):
        raise ValueError(
            "checkpoint parameter/buffer name, shape or dtype mismatch (float32 required; int64 counters preserved)"
        )


def make_test_batch(
    m: Record, cell: Record, torch: ModuleType, torchvision: ModuleType
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Load the fixed CIFAR-100 test batch from local files."""
    from torchvision import transforms as T

    dataset = m["dataset"]
    root = Path(dataset["root"]).resolve()

    transform = T.Compose([T.ToTensor(), T.Normalize(dataset["mean"], dataset["std"])])
    ds = torchvision.datasets.CIFAR100(
        str(root), train=False, download=False, transform=transform
    )

    indices = next(b["indices"] for b in m["batches"] if b["id"] == cell["batch"])
    examples = [ds[i] for i in indices]
    x = torch.stack([v[0] for v in examples])
    y = torch.tensor([v[1] for v in examples], dtype=torch.int64)

    valid_shape = x.dtype == torch.float32 and list(x.shape) == [32, 3, 32, 32]
    if not valid_shape or not bool(torch.isfinite(x).all()):
        raise ValueError("Invalid shape, data type or values in the normalised input")
    return x, y, indices


def _verified_metadata(m: Record) -> Record:
    """Require the declared source, input and package identities to match."""
    metadata = metadata_check(m)
    if metadata["status"] != "PASS":
        raise ValueError(metadata["errors"])
    return metadata


def _check_worker_inputs(m: Record) -> None:
    """Reject changed inputs or environment settings before importing the compute stack."""
    _verified_metadata(m)
    for key, value in verify.ENVIRONMENT.items():
        if os.environ.get(key) != value:
            raise ValueError("worker environment mismatch: " + key)


def _configure_precision() -> None:
    """Require deterministic float32 kernels on the single assigned device."""
    import torch

    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.is_autocast_enabled():
        raise ValueError("autocast must be disabled")

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("exactly one assigned CUDA device required")


def _load_checkpoint(checkpoint: Record) -> dict[str, torch.Tensor]:
    """Check the same open file before and after deserialising its tensor dictionary."""
    import hashlib

    import torch

    with open(checkpoint["path"], "rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
        if h != checkpoint["sha256"]:
            raise ValueError("checkpoint changed before load")

        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
        f.seek(0)
        if hashlib.file_digest(f, "sha256").hexdigest() != h:
            raise ValueError("checkpoint changed during load")

    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(t, torch.Tensor) for k, t in state.items()
    ):
        raise ValueError("expected plain tensor state_dict only")
    return state


def _restore_model(
    checkpoint: Record, architecture: str, expected: Record
) -> tuple[SegmentedResNet18, list[Record]]:
    """Restore all parameters and buffers strictly before moving to the device."""
    import torch

    from off_block_hessian.experiments.models import (
        SegmentedPlainResNet18,
        SegmentedResNet18,
    )

    state = _load_checkpoint(checkpoint)
    build = SegmentedResNet18 if architecture == "resnet18" else SegmentedPlainResNet18
    model = build(num_classes=100, activation="relu")
    parameters = dict(model.named_parameters())

    for name, tensor in state.items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError("Non-finite entries in saved tensor: " + name)
    loaded = state_identity(state, set(parameters))
    assert_tensor_schema(loaded, expected["tensors"])

    restored = model.load_state_dict(state, strict=True)
    if restored.missing_keys or restored.unexpected_keys:
        raise ValueError("strict restore mismatch")

    model.eval()
    model.to(device="cuda:0", dtype=torch.float32)
    return model, loaded


def _runtime() -> Record:
    """Capture the device, library versions and actual kernel precision settings."""
    import torch
    import torchvision

    runtime: Record = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
    }

    runtime["device"] = torch.cuda.get_device_name(0)
    runtime["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]

    runtime["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
    runtime["cudnn_deterministic"] = torch.backends.cudnn.deterministic
    runtime["cudnn_benchmark"] = torch.backends.cudnn.benchmark

    runtime["matmul_tf32"] = torch.backends.cuda.matmul.allow_tf32
    runtime["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
    runtime["autocast"] = torch.is_autocast_enabled()
    runtime["floating_dtype"] = str(torch.get_default_dtype())
    return runtime


def _input_identity(x: torch.Tensor, y: torch.Tensor) -> list[Record]:
    """Identify the ordered images and targets as used on the measurement device."""
    return [tensor_identity("X", x, "input"), tensor_identity("y", y, "target")]


def _generator_state(generator: torch.Generator) -> str:
    """Encode the full generator state as hex, preserving the stream position."""
    return generator.get_state().cpu().numpy().tobytes().hex()


def _save_component(output: Path, pair: Record, observation: Record) -> None:
    """Publish one partition before adding its file checksum to the pair."""
    part = observation["partition"]
    replicate = observation["replicate"]
    name = output / f"{part}-{replicate:02d}.json"

    write_json(name, observation)
    pair[part] = observation
    pair["component_hashes"][part] = verify.digest(name)

    print(f"{pair['cell']} replicate={replicate} partition={part} saved", flush=True)


@dataclass(frozen=True)
class _FixedCell:
    """Keep two partitions of one model together with their shared inputs and baseline."""

    model: SegmentedResNet18
    parameter_names: set[str]
    adapters: dict[str, ParamGroupedModel]

    x: torch.Tensor
    y: torch.Tensor
    identity: Record

    def snapshot(self) -> tuple[list[Record], list[Record]]:
        """Read the current model and input identities in the original order."""
        tensors = state_identity(self.model.state_dict(), self.parameter_names)
        return tensors, _input_identity(self.x, self.y)

    def check_identity(self, when: str) -> tuple[str, str]:
        """Require both digests to match the cell baseline at an observation boundary."""
        tensors, inputs = self.snapshot()
        state, batch = verify.object_digest(tensors), verify.object_digest(inputs)
        expected = self.identity["model_digest"], self.identity["input_digest"]

        if (state, batch) != expected:
            raise ValueError(f"state/input changed {when} observation")
        return state, batch

    def observe(
        self, stream: Record, pair: Record, output: Path, loss: torch.nn.Module
    ) -> None:
        """Measure one partition and preserve the stream even if a probe fails."""
        import torch

        from off_block_hessian.experiments.phi import measure_phi_and_diag_frob

        part = stream["partition"]
        replicate = stream["replicate"]
        keys = dict(cell=stream["cell"], replicate=replicate, partition=part)
        groups = self.identity["groups"][part]

        generator = torch.Generator(device="cuda:0")
        generator.manual_seed(stream["seed"])
        pre = _generator_state(generator)

        started = time.monotonic()
        raw = None
        try:
            state_before, input_before = self.check_identity("before")

            raw = measure_phi_and_diag_frob(
                self.adapters[part], self.x, self.y, loss, 100, generator=generator
            )
            observation = reconstruct(raw, [g["name"] for g in groups])
            state_after, input_after = self.check_identity("during")

            observation.update(schema=1, **keys)
            observation.update(stream=stream, n_probes=100, groups=groups)
            observation.update(
                generator_pre=pre, generator_post=_generator_state(generator)
            )

            observation.update(state_before=state_before, state_after=state_after)
            observation.update(input_before=input_before, input_after=input_after)
            observation["wall_seconds"] = time.monotonic() - started
            observation["adaptation"] = dict(ADAPTATION)
            _save_component(output, pair, observation)

        except BaseException as e:
            failure = dict(keys, error=repr(e), raw_return_repr=repr(raw))
            failure.update(stream=stream, generator_pre=pre)
            failure["generator_post"] = _generator_state(generator)

            failure["wall_seconds"] = time.monotonic() - started
            failure["adaptation"] = dict(ADAPTATION)
            write_json(output / f"failure-{part}-{replicate:02d}.json", failure)
            raise


def _prepare_cell(m: Record, cell: Record) -> _FixedCell:
    """Bind the checked checkpoint, partitions and batch to one measurement identity."""
    import torch
    import torchvision

    from off_block_hessian.experiments.regroup import Regrouped

    _configure_precision()
    architecture = cell["model"]
    candidates = (p for p in m["checkpoints"] if p["arch"] == architecture)
    checkpoint = next(p for p in candidates if p["seed"] == cell["seed"])
    expected = m["partitions"][architecture]

    model, loaded = _restore_model(checkpoint, architecture, expected)
    parameters = dict(model.named_parameters())
    before = state_identity(model.state_dict(), set(parameters))
    if loaded != before:
        raise ValueError("loaded tensors changed on restore/device transfer")

    adapters: dict[str, ParamGroupedModel] = {
        "stage": model,
        "layer": Regrouped(model, "layer"),
    }

    groups = {
        part: partition_contract(adapter.get_param_groups(), parameters, expected[part])
        for part, adapter in adapters.items()
    }

    x, y, indices = make_test_batch(m, cell, torch, torchvision)
    targets = y.tolist()
    x, y = x.to("cuda:0"), y.to("cuda:0")
    inputs = _input_identity(x, y)

    identity: Record = dict(schema=1, cell=cell, checkpoint=checkpoint)
    identity.update(loaded_tensors=loaded, model_tensors=before)
    identity["model_digest"] = verify.object_digest(before)
    identity.update(input_tensors=inputs, input_digest=verify.object_digest(inputs))
    identity.update(indices=indices, ordered_targets=targets, groups=groups)

    identity.update(source_hashes=m["source_hashes"], data_hashes=m["data_hashes"])
    identity["environment"] = {k: os.environ.get(k) for k in verify.ENVIRONMENT}
    identity["runtime"] = _runtime()
    identity["provenance_limits"] = m["provenance_limits"]
    identity["adaptation"] = dict(ADAPTATION)

    return _FixedCell(model, set(parameters), adapters, x, y, identity)


def _measure_pairs(fixed: _FixedCell, streams: list[Record], output: Path) -> None:
    """Measure stage then layer, publishing a pair only after both components succeed."""
    import torch

    loss = torch.nn.CrossEntropyLoss(reduction="mean")
    cell_id = fixed.identity["cell"]["id"]
    assigned = [s for s in streams if s["cell"] == cell_id]

    for replicate in range(30):
        pair: Record = dict(
            schema=1, cell=cell_id, replicate=replicate, component_hashes={}
        )
        draws = [s for s in assigned if s["replicate"] == replicate]

        for part in ("stage", "layer"):
            stream = next(s for s in draws if s["partition"] == part)
            fixed.observe(stream, pair, output, loss)

        write_json(output / f"pair-{replicate:02d}.json", pair)


def _complete_cell(fixed: _FixedCell, m: Record, output: Path) -> None:
    """Check model, inputs and source files again before declaring the cell complete."""
    after, inputs = fixed.snapshot()
    identity = fixed.identity
    if after != identity["model_tensors"] or inputs != identity["input_tensors"]:
        raise ValueError("end-of-cell identity changed")

    preservation = _verified_metadata(m)
    result: Record = dict(cell=identity["cell"], complete_pairs=30)
    result.update(model_tensors=after, input_tensors=inputs, preservation=preservation)
    write_json(output / "cell-complete.json", result)


def cell_worker(m: Record, cell: Record, output: Path) -> None:
    """Measure the stage and layer partitions of one fixed checkpoint and batch."""
    _check_worker_inputs(m)
    fixed = _prepare_cell(m, cell)
    write_json(output / "cell-start.json", fixed.identity)

    _measure_pairs(fixed, m["streams"], output)
    _complete_cell(fixed, m, output)


def parser() -> argparse.ArgumentParser:
    """Define the measurement inputs and the explicit launch flag."""
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", required=True, type=Path, help="prepared crossing manifest"
    )

    p.add_argument(
        "--output", required=True, type=Path, help="new measurement directory"
    )

    p.add_argument(
        "--execute-reviewed",
        action="store_true",
        help="run the measurement using the one visible GPU",
    )

    choices = [c["id"] for c in verify.roster()]
    p.add_argument("--worker-cell", choices=choices, help=argparse.SUPPRESS)
    return p


def _run_worker(args: argparse.Namespace, m: Record) -> int:
    """Run a scheduled cell and retain any uncaught error with its traceback."""
    import traceback

    cell = next(c for c in verify.roster() if c["id"] == args.worker_cell)
    if not (args.output.parent / "run.json").is_file():
        raise ValueError("worker cannot run without supervisor roster")

    try:
        cell_worker(m, cell, args.output)
    except BaseException as e:
        failure: Record = dict(error=repr(e), traceback=traceback.format_exc())
        failure["adaptation"] = dict(ADAPTATION)

        write_json(args.output / "worker-error.json", failure)
        raise
    return 0


def _initialise_campaign(manifest: Path, output: Path) -> str:
    """Preserve the manifest and full unstarted roster before launching any worker."""
    import shutil

    create_output(output)
    copy = output / "manifest.json"
    with open(manifest, "rb") as source, open(copy, "xb") as target:
        shutil.copyfileobj(source, target)

    manifest_hash = verify.digest(manifest)
    run: Record = dict(schema=1, manifest_sha256=manifest_hash)
    run["cells"] = [dict(c, status="not_started") for c in verify.roster()]
    run.update(caps=dict(verify.CAPS), adaptation=dict(ADAPTATION))
    run["launch_guard"] = "operator explicitly supplied --execute-reviewed"

    write_json(output / "run.json", run)
    return manifest_hash


@dataclass(frozen=True)
class _Campaign:
    """Share the launch environment and manifest between measurement and preservation."""

    manifest: Path
    output: Path
    environment: dict[str, str]

    def worker(self, cell: Record, path: Path, timeout: float) -> Record:
        """Allow time to stop the worker and, if necessary, force it to exit."""
        grace = verify.CAPS["termination_grace_seconds"]

        if timeout <= 2 * grace:
            message = "insufficient remaining termination reserve"
            outcome: Record = dict(timed_out=True, returncode=None, stdout=message)
            outcome.update(elapsed_seconds=0.0, reaped=True)
            return outcome

        module = "off_block_hessian.experiments.crossing.measure"
        command = [verify.PYTHON, "-I", "-m", module]
        command.extend(["--manifest", str(self.manifest), "--output", str(path)])
        command.extend(["--execute-reviewed", "--worker-cell", cell["id"]])

        return capped_subprocess(
            command, timeout - 2 * grace, grace=grace, env=self.environment
        )

    def finalizer(self, remaining: float) -> Record:
        """Verify input preservation in a deadline-bounded subprocess."""
        grace = verify.CAPS["termination_grace_seconds"]
        path = self.output / "preservation.json"

        if remaining <= 2 * grace:
            errors = ["campaign cap leaves no final hashing budget"]
            outcome = {"status": "UNAVAILABLE", "errors": errors}
            write_json(path, outcome)
            return outcome

        module = "off_block_hessian.experiments.crossing.verify"
        command = [verify.PYTHON, "-I", "-m", module]
        command.extend(["--manifest", str(self.manifest), "--metadata-only"])
        command.extend(["--output", str(path)])

        execution = capped_subprocess(
            command, remaining - 2 * grace, grace=grace, env=self.environment
        )
        write_json(self.output / "preservation-subprocess.json", execution)

        succeeded = not execution["timed_out"] and execution["returncode"] == 0
        if succeeded and path.is_file():
            return verify.read_json(path)

        errors = ["final hash subprocess failed or hit campaign cap"]
        failure = {"status": "FAIL", "errors": errors}
        if not path.exists():
            write_json(path, failure)
        return failure


def _terminate_supervisor(signum: int, frame: FrameType | None) -> None:
    """Let the supervisor stop its workers within the allotted time."""
    raise SystemExit("supervisor terminated")


def _run_campaign(args: argparse.Namespace, m: Record, started: float) -> int:
    """Schedule the roster within a single wall budget and print the final status."""
    import json
    import signal

    _verified_metadata(m)
    manifest_hash = _initialise_campaign(args.manifest, args.output)
    environment = dict(os.environ)
    environment.update(verify.ENVIRONMENT)
    campaign = _Campaign(args.manifest, args.output, environment)

    signal.signal(signal.SIGTERM, _terminate_supervisor)
    schedule = args.output, manifest_hash, campaign.worker, verify.roster()
    caps = verify.CAPS["campaign_seconds"], verify.CAPS["cell_seconds"]
    result = supervise(*schedule, *caps, finalizer=campaign.finalizer, started=started)

    status = {k: result[k] for k in ("complete", "stop_reason")}
    status["preservation"] = result["preservation"]["status"]
    print(json.dumps(status))
    return 0 if result["complete"] else 1


def main(argv: list[str] | None = None) -> int:
    """Run a measurement campaign or its individual worker process."""
    args = parser().parse_args(argv)
    launch_guard(args.execute_reviewed, os.environ.get("CUDA_VISIBLE_DEVICES"))

    started = time.monotonic()
    m = verify.validate_manifest(verify.read_json(args.manifest))
    if args.worker_cell:
        return _run_worker(args, m)
    return _run_campaign(args, m, started)


if __name__ == "__main__":
    raise SystemExit(main())
