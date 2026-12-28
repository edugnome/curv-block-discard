"""Read primary captures and original training and transfer batch tensors from saved files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments.config import ORIGINAL_DIRECTION
from off_block_hessian.experiments.direction import batches, capture, require, snapshot
from off_block_hessian.experiments.direction import records as io
from off_block_hessian.experiments.direction import sensitivity_checks as checks

from .sensitivity import SEEDS, STEPS, check_file, check_tensor


def _frozen_files(job: io.Run, frozen: dict) -> None:
    """Check source bytes as data, independently of the installed measurement code."""
    sources = frozen["sources"]
    require(bool(sources) and bool(frozen["inputs"]), "Empty primary manifest")
    for name, value in frozen["inputs"].items():
        check_file(job.run, name, value)

    if "schema" not in frozen:
        for name, value in sources.items():
            check_file(job.run / "freeze/src", name, value)
        return

    require(frozen["schema"] == io.REGISTRATION_SCHEMA, "Unknown primary manifest")
    require(sources["sha256"] == frozen["source_sha256"], "Primary source identity differs")
    snapshot.check_sources(job.run / "freeze/source", sources)


def _inventory(job: io.Run, frozen: dict) -> dict:
    """Tie the registration to the profile, versions, weights and requested steps."""
    job.check_identity()
    inv = io.read(job.run / "inventory.json")
    versions = frozen["versions"] == inv["versions"] == io.versions()
    require(versions, "Primary software versions differ")

    require(inv["weight_sha256"] == job.profile.weight_sha256, "Initial weights changed")
    require(frozen["design_sha256"] == inv["design_sha256"], "Primary design changed")
    profile = frozen.get("profile", ORIGINAL_DIRECTION.name)
    require(profile == job.profile.name, "Primary profile changed")

    roster = tuple(frozen["seeds"]), tuple(frozen["steps"])
    require(roster == (SEEDS, STEPS), "Primary roster differs")
    if "schema" in frozen:
        require(inv["registration_schema"] == frozen["schema"], "Registration changed")
        require(inv["source_sha256"] == frozen["source_sha256"], "Primary source changed")

    return inv


@dataclass(frozen=True)
class TrainingIndex:
    """Image labels and file hashes in the order used to train the saved state."""

    train: list[int]
    labels: dict[int, int]
    hashes: dict[int, str]
    registry: str

    @classmethod
    def load(cls, job: io.Run, inventory: dict) -> TrainingIndex:
        """The first Cars registry used annotation positions as implicit IDs."""
        path = job.run / "train-local.json"
        data = io.read(path)
        require(io.digest(data) == inventory["train_sha256"], "Training index changed")

        ids = data.get("ids")
        if ids is None:
            historical = not job.extension and "registration_schema" not in inventory
            require(historical and len(data["labels"]) == 8144, "Missing image IDs")
            ids = list(range(len(data["labels"])))

        labels = dict(zip(ids, data["labels"], strict=True))
        hashes = dict(zip(ids, data["sha256"], strict=True))
        train = data["train"]
        require(len(labels) == len(ids) and set(train) <= labels.keys(), "Invalid image IDs")
        require(len(train) == len(set(train)) == job.profile.train_size, "Training split changed")

        return cls(train, labels, hashes, io.sha(path))

    def check_batch(self, batch: dict, ids: list[int]) -> None:
        """Check the order, dimensions, content identities and class labels."""
        batches.check_ids(ids, self.hashes, 64)

        x, y = batch["x"], batch["y"]
        require(x.shape == (64, 3, 224, 224) and x.dtype == torch.float32, "Invalid image layout")
        require(y.shape == (64,) and y.dtype == torch.int64, "Invalid label layout")
        cd._finite(x)

        member = batch["ids"] == ids and set(ids) <= set(self.train)
        require(member, "Image order or split differs")
        require(batch["file_sha256"] == [self.hashes[k] for k in ids], "Image hashes differ")
        require(y.tolist() == [self.labels[k] for k in ids], "Saved labels differ")

    def selection(self, job: io.Run, a: dict, b: dict, ids: list[int]) -> None:
        """Check the selected IDs while retaining the original augmented batch."""
        skipped: list[int] = []

        chosen = batches.choose(
            a["seed"], a["step"], self.train, ids, self.hashes,
            skipped=skipped, dataset=job.profile.data_key,
        )

        saved = [i for name in checks.B_NAMES for i in b["batches"][name]["ids"]]
        require(all(len(row["ids"]) == 64 for row in b["batches"].values()), "Transfer batch size")
        require(saved == chosen and skipped == b["duplicate_ids_skipped"], "Transfer IDs changed")
        batches.check_ids(ids + saved, self.hashes, 320)


def _trajectory(job: io.Run, seed: int, identity: str) -> dict:
    """Check training duration, refreshes and the complete original A and B files."""
    folder = io.seed_dir(job, seed)
    cap = io.read(folder / "capture.json")

    budget = cap["steps"] == STEPS[-1] + 1 and cap["refreshes"] == STEPS[-1] // 20 + 1
    valid = cap["strict_inversion"] and cap["qc"] == "PASS"
    require(budget and valid, f"Invalid trajectory: {folder}")

    key = cap["seed"], tuple(map(int, cap["states"]))
    require(key == (seed, STEPS), f"Wrong captures: {folder}")
    inventory = io.sha(job.run / "inventory.json")
    require(cap["provenance"]["input_sha256"] == inventory, f"Wrong inputs: {folder}")

    device = io.read(folder / "device.json")
    require(device["freeze_sha256"] == identity, f"Changed primary freeze: {folder}")
    for state in cap["states"].values():
        require(state["backend"] == device["backend"], f"Arithmetic settings differ: {folder}")

    receipt = io.sha(folder / "capture.json")
    for phase in ("A", "B"):
        info = io.phase_record(folder / f"{phase}.json", STEPS)
        require((info["seed"], info["phase"]) == (seed, phase), f"Invalid {phase}: {folder}")
        require(info["capture_record"] == receipt, f"Changed capture: {folder}")

    return cap


@dataclass(frozen=True)
class PrimaryState:
    """One checked checkpoint and its two primary phase records."""

    job: io.Run
    index: TrainingIndex
    meta: dict
    a: dict
    b: dict

    @property
    def root(self) -> Path:
        """Locate the state and factor tensors identified by the primary receipts."""
        return capture.capture_dir(self.job, self.a["seed"], self.a["step"])

    def payload(self) -> dict:
        """Load the verified state with the original K-FAC displacement."""
        seed, step = self.a["seed"], self.a["step"]
        payload = capture.load_snapshot(self.job, seed, step, self.meta)
        self.index.check_batch(payload, self.meta["ids"])
        manifest = io.read(self.root / "manifest.json")

        for key in ("phase", "seed", "step", "trajectory", "config"):
            require(manifest[key] == payload[key], f"Invalid {key}: {self.root}")
        code = manifest["provenance"]["code_sha256"]
        require(code == self.a["source_sha256"], f"Primary code differs: {self.root}")

        runtime = payload["runtime"]
        require(runtime["backend"] == self.meta["backend"], f"Backend changed: {self.root}")
        require(runtime["torch_cuda"] is not None, f"Missing CUDA RNG: {self.root}")
        return payload

    def factors(self) -> dict:
        """Load only the primary construction belonging to this checkpoint."""
        obj = io.read_tensor(self.root, self.a["factors"])
        checks.factor_identity(obj, self.a)
        return obj

    def batch(self, name: str) -> dict:
        """Read and verify a saved B batch tensor with its original augmentation intact."""
        entry = self.b["batches"][name]
        value = io.read_tensor(self.root, entry)

        self.index.check_batch(value, entry["ids"])
        require(cd.tensor_sha256(value["x"]) == entry["x_sha256"], f"Changed {name}: {self.root}")
        return value

    def recheck(self) -> None:
        """Check that the primary run stayed intact through construction and transfer."""
        check_file(self.root, "manifest.json", self.meta["manifest_sha256"])
        check_file(self.root, "state.pt", self.meta["capture_sha256"])
        check_tensor(self.root, self.a["factors"])

        for entry in self.b["batches"].values():
            check_tensor(self.root, entry)


class Catalogue:
    """Read a profile after the complete series has passed its external digest check."""

    def __init__(self, job: io.Run) -> None:
        """Check each primary registration against its own source snapshot."""
        self.job = job
        path = job.run / "freeze/manifest.json"
        self.identity = io.sha(path)
        self.frozen = io.read(path)

        _frozen_files(job, self.frozen)
        self.index = TrainingIndex.load(job, _inventory(job, self.frozen))

        result = io.read(job.run / "E4/verified.json")
        require(result["qc"] == "PASS", f"Unverified primary series: {job.profile.name}")
        for name in ("primary.csv", "trials.jsonl"):
            check_file(job.run / "E4", name, result["files"][name])

    def state(self, seed: int, step: int) -> PrimaryState:
        """Match both phase records to a capture and its frozen code and batches."""
        folder = io.seed_dir(self.job, seed)
        cap = _trajectory(self.job, seed, self.identity)
        meta = cap["states"][str(step)]
        expected = seed, step, meta["capture_sha256"], self.frozen["source_sha256"]

        a, b = (io.read(folder / f"{step}-{phase}.json") for phase in ("A", "B"))

        for phase, row in (("A", a), ("B", b)):
            found = row["seed"], row["step"], row["capture_sha256"], row["source_sha256"]
            ok = row["qc"] == "PASS" and row["state_and_rng_unchanged"]
            valid = ok and row["phase"] == phase and found == expected
            require(valid, f"Invalid {phase}: {folder}/{step}")

        origin = cap["provenance"]["code_sha256"]
        require(origin == self.frozen["source_sha256"], f"Changed primary code: {folder}")
        require(b["frozen_a_sha256"] == io.sha(folder / "A.json"), f"Changed primary A: {folder}")

        checks.construction(a, "primary", seed)
        checks.batches(b)
        self.index.selection(self.job, a, b, meta["ids"])
        return PrimaryState(self.job, self.index, meta, a, b)
