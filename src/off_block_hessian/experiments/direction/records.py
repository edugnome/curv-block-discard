"""Write immutable run receipts and check the inputs they name."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from off_block_hessian.experiments.config import ORIGINAL_DIRECTION, DirectionProfile

from . import require
from .snapshot import current_sources
from .snapshot import digest as digest
from .snapshot import sha as sha

if TYPE_CHECKING:
    import torch

    from .batches import TrainingPool

REGISTRATION_SCHEMA = 2
DESIGN = "1588f60c144a4144cbd3398da4d929f9b1879aee04f291374d3ec04aa349e8b1"


def read(path: Path) -> dict[str, Any]:
    """Parse the receipt with the standard-library JSON reader."""
    import json

    return json.loads(path.read_bytes())


def exclusive(path: Path, data: bytes) -> None:
    """Publish the full receipt atomically and fail if its path already exists."""
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

    try:
        os.link(f.name, path)
    finally:
        os.unlink(f.name)


def atomic_json(path: Path, obj: Any) -> None:
    """Commit a JSON receipt, rejecting non-finite numbers."""
    import json

    exclusive(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def same_or_new(path: Path, obj: Any) -> None:
    """Commit a missing receipt or require it to match exactly."""
    if path.exists():
        require(read(path) == obj, f"Receipt changed: {path.name}")
    else:
        atomic_json(path, obj)


def validate_design(root: Path) -> dict[str, Any]:
    """Verify the checksum of the original design and read it as JSON."""
    path = root / "design.json"
    require(sha(path) == DESIGN, "Historical Cars design checksum differs")
    return read(path)


def versions() -> dict[str, Any]:
    """Record versions that can affect the measurements."""
    import platform
    from importlib.metadata import version

    import torch

    libraries = ("torchvision", "numpy", "pillow", "scipy", "curvlinops")
    distributions = {"curvlinops": "curvlinops-for-pytorch"}
    releases = {k: version(distributions.get(k, k)) for k in libraries}

    runtime: dict[str, Any] = dict(
        python=platform.python_version(), torch=str(torch.__version__)
    )
    runtime.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return runtime | releases


def hardware() -> list[str]:
    """Read the local NVIDIA device, driver and memory inventory."""
    import subprocess

    fields = "--query-gpu=name,driver_version,memory.total"
    cmd = ["nvidia-smi", fields, "--format=csv,noheader,nounits"]
    return subprocess.check_output(cmd, text=True).splitlines()


def cost(start: float, device: torch.device) -> dict[str, Any]:
    """Measure elapsed seconds and peak allocated device and host memory."""
    import resource
    import time

    import torch

    from off_block_hessian.hessian.memory import run_peak_allocated

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    usage = resource.getrusage(resource.RUSAGE_SELF)

    return dict(
        seconds=time.monotonic() - start,
        peak_cuda_allocated=run_peak_allocated(device),
        host_peak_kib=usage.ru_maxrss,
    )


def bytes_used(root: Path) -> int:
    """Count bytes in the completed files under a run directory."""
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def source_digest() -> str:
    """Identify the installed numerical sources for a new run."""
    return str(current_sources()["sha256"])


def export_fields() -> list[str]:
    """List columns in the existing scalar format, including the A gate decisions."""
    from off_block_hessian.corrections.subspace import ERRORS

    from .measure import ARMS, GATED

    identity = ["seed", "step", "draw", "batch", "qc"]
    decisions = [f"accept_{arm}" for arm in GATED]
    return [*identity, *ARMS, "shorter", *decisions, *ERRORS]


@dataclass(frozen=True)
class Run:
    """Resolve one profile and run directory; `kit` is a legacy constructor slot."""

    kit: Path | None
    run: Path
    device: torch.device
    profile: DirectionProfile = ORIGINAL_DIRECTION

    @property
    def paths(self) -> dict[str, Any]:
        """Resolve input locations relative to the run; old absolute paths still read."""
        paths = read(self.run / "local.json")

        for key in ("data_root", "torch", "retained"):
            if key in paths:
                paths[key] = str((self.run / paths[key]).resolve())

        return paths

    @property
    def extension(self) -> bool:
        """Distinguish the three replication profiles from the original Cars profile."""
        return self.profile != ORIGINAL_DIRECTION

    def design(self) -> dict[str, Any]:
        """Describe the fixed construction and transfer protocol for the chosen profile."""
        from off_block_hessian.experiments.provenance import config_to_dict

        from .capture import capture_config
        from .measure import SEEDS, STEPS, roster

        profile = self.profile
        cfg = capture_config(SEEDS[0], profile)
        cars = profile.data_key == "cars"

        split = (
            {"kind": "stratified_train", "seed": 0, "val_fraction": 0.2}
            if cars
            else {"kind": "official_train"}
        )

        initial = dict(schema=REGISTRATION_SCHEMA, profile=profile.name, split=split)
        initial.update(weights=profile.weights, weight_sha256=profile.weight_sha256)
        initial.update(parameters=profile.parameters, train_size=profile.train_size)

        schedule: dict[str, Any] = dict(seeds=list(SEEDS), steps=list(STEPS))
        schedule.update(smoke_seed=9001, smoke_steps=list(roster(9001)))

        schedule.update(
            steps_per_epoch=profile.steps_per_epoch, batch_size=cfg.training.batch_size
        )
        schedule["training"] = config_to_dict(cfg)

        estimator = dict(pair_rule="coupling", max_pairs=3, tau=0.1, rank=4)
        estimator.update(power_iterations=8, probes=10)
        estimator.update(coupling_offset=100003, basis_offset=200003)

        output = dict(
            batches=["A", "B1", "B2", "B3", "B4"], required_columns=export_fields()
        )

        return initial | schedule | estimator | output

    def check_identity(self) -> None:
        """Check the run profile and its recorded design, including old profile records."""
        info = read(self.run / "inventory.json")

        recorded = info.get("profile", ORIGINAL_DIRECTION.name)
        require(
            recorded == self.profile.name,
            f"Expected profile {self.profile.name}, got {recorded}",
        )

        if info.get("registration_schema") == REGISTRATION_SCHEMA or self.extension:
            path = self.run / "design.json"
            require(sha(path) == info["design_sha256"], "Run design checksum differs")

    def check_registration(self) -> dict[str, Any]:
        """Require the current SDK and run design before measuring or resuming."""
        self.check_identity()
        info = read(self.run / "inventory.json")

        require(
            info.get("registration_schema") == REGISTRATION_SCHEMA,
            "Historical runs are read-only; register a new run directory",
        )
        require(info["source_sha256"] == source_digest(), "Measurement source changed")

        require(
            read(self.run / "design.json") == self.design(),
            "Measurement design changed",
        )
        require(info["versions"] == versions(), "Measurement environment changed")

        return info

    def data(self) -> tuple[TrainingPool, dict[int, str]]:
        """Rebuild the local training split and check its saved index."""
        from .batches import TrainingPool

        self.check_identity()
        pool = TrainingPool(Path(self.paths["data_root"]), self.profile)
        info = read(self.run / "inventory.json")
        saved = read(self.run / "train-local.json")

        require(
            digest(saved) == info["train_sha256"], "Training index checksum differs"
        )
        identity = (pool.train, list(pool.samples), list(pool.labels.values()))

        require(
            identity == (saved["train"], saved["ids"], saved["labels"]),
            "Training split changed",
        )
        return pool, dict(zip(saved["ids"], saved["sha256"], strict=True))

    def inventory(self, data_root: Path, torch_home: Path) -> None:
        """Register local images, cached weights and installed code for a new run."""
        import time

        from .batches import TrainingPool

        inventory = self.run / "inventory.json"
        if inventory.exists():
            self.check_registration()

        start = time.monotonic()
        code = source_digest()
        pool = TrainingPool(data_root, self.profile)
        weight = sha(torch_home / "hub/checkpoints" / self.profile.checkpoint)
        require(weight == self.profile.weight_sha256, "Cached weights checksum differs")

        file_hashes = [sha(Path(path)) for path, _ in pool.samples.values()]

        training: dict[str, Any] = dict(train=pool.train, ids=list(pool.samples))
        training.update(labels=list(pool.labels.values()), sha256=file_hashes)

        annotations = _annotations(data_root, self.profile.data_key)
        require(code == source_digest(), "Measurement source changed during inventory")

        design = self.run / "design.json"
        same_or_new(design, self.design())
        same_or_new(self.run / "train-local.json", training)

        local = {"data_root": data_root, "torch": torch_home}
        paths = {
            k: os.path.relpath(v.resolve(), self.run.resolve())
            for k, v in local.items()
        }

        same_or_new(self.run / "local.json", paths)

        identity = dict(
            registration_schema=REGISTRATION_SCHEMA, profile=self.profile.name
        )
        identity.update(design_sha256=sha(design), source_sha256=code)

        environment = dict(
            versions=versions(), hardware=hardware(), weight_sha256=weight
        )

        data = dict(annotations_sha256=annotations, train_sha256=digest(training))
        counts = dict(train_count=len(pool), validation_count=len(pool.val))
        counts.update(
            unique_hashes=len(set(file_hashes)), steps_per_epoch=len(pool) // 64
        )

        info = identity | environment | data | counts
        same_or_new(inventory, info)

        elapsed = time.monotonic() - start
        print(
            f"Registered {self.profile.name}: {len(pool)} training images in {elapsed:.1f} s",
            flush=True,
        )

    def gpu(self) -> dict[str, Any]:
        """Require one explicitly allocated logical GPU and the recorded software versions."""
        import torch

        from off_block_hessian.experiments import causal_diagnostics as cd

        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")

        expected_device = torch.device("cuda:0")
        single_gpu = self.device == expected_device and torch.cuda.device_count() == 1
        message = "Allocate one CUDA device before launch"
        require(single_gpu and visible not in ("", "-1"), message)

        require(
            versions() == read(self.run / "inventory.json")["versions"],
            "Runtime changed",
        )

        return dict(
            model=torch.cuda.get_device_name(self.device),
            device=str(self.device),
            backend=cd.execution_state(self.device)["backend"],
        )


def _annotations(root: Path, dataset: str) -> dict[str, str]:
    """Identify the annotation files from which the training split was built."""

    names = (
        ("car_devkit/devkit/cars_train_annos.mat",)
        if dataset == "cars"
        else ("images.txt", "train_test_split.txt", "image_class_labels.txt")
    )

    return {k: sha(root / k) for k in names}


def phase_record(path: Path, steps: Iterable[int]) -> dict[str, Any]:
    """Check the phase roster and every committed measurement checksum."""
    record = read(path)
    files = record["files"]
    expected = {f"{t}-{path.stem}.json" for t in steps}

    require(
        record["qc"] == "PASS" and set(files) == expected, f"Wrong phase roster: {path}"
    )
    for key, value in files.items():
        require(sha(path.parent / key) == value, f"Phase receipt changed: {key}")

    return record


def seed_dir(job: Run, seed: int) -> Path:
    """Find the seed directory in the shared technical and experimental layout."""
    return job.run / ("E3" if seed == 9001 else "E4") / f"seed_{seed}"


def tensor_file(root: Path, name: str, obj: dict) -> dict[str, Any]:
    """Save factors with a new filename per attempt and record their identity."""
    import time

    from off_block_hessian.experiments import causal_diagnostics as cd

    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}-{time.time_ns()}.pt"
    cd.save_tensors(path, obj)
    return dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size)


def read_tensor(root: Path, entry: dict) -> dict:
    """Load a tensor-only record after checking the filename, size and digest."""
    from .measure import safe_load

    path = root / entry["name"]

    safe = path.name == entry["name"] and path.resolve() == path.absolute()
    require(
        safe and path.stat().st_size == entry["bytes"], f"Tensor file changed: {path}"
    )

    return safe_load(path, entry["sha256"])
