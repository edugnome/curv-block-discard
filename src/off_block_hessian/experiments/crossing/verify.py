"""Prepare crossing manifests and verify records using metadata, scalars and file checksums."""

from __future__ import annotations

import hashlib
import json
import os
import sys

# isort: split

from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
# The domain is part of every stream identifier and hence of every probe seed.
DOMAIN = "dag-hesse:B:crossing:20261020:v1"

_SEEDS = (42, 43, 44)
_ARCHITECTURES = ("resnet18", "plain_resnet18")
_PARTITIONS = ("stage", "layer")
_REPLICATES = 30
_PROBES = 100

BATCHES = [
    {"id": "B0", "indices": list(range(32))},
    {"id": "B1", "indices": list(range(32, 64))},
]

STATISTICS: dict[str, Any] = dict(resamples=10000, seed=20261020, rng="numpy.PCG64")
STATISTICS.update(
    arithmetic="float64 CPU",
    resampling="complete paired vectors; independent cells",
)

STATISTICS.update(
    marginal="percentile",
    probabilities=[0.025, 0.975],
    quantile="linear at (n-1)*p",
)

STATISTICS.update(sd_ddof=1, family_size=36, screen_level=0.95)
STATISTICS.update(screen="max(abs(bootstrap-observed)/fixed bootstrap SD)")

STATISTICS.update(
    jackknife="diagnostic only; no bias correction",
    invalid_family="whole family unavailable",
)

_OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

_CUDA = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NVIDIA_TF32_OVERRIDE": "0"}
_THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
ENVIRONMENT = {"PYTHONDONTWRITEBYTECODE": "1", **_OFFLINE, **_CUDA, **_THREADS}

_DEADLINES = {"cell_seconds": 900, "campaign_seconds": 10800}
_GRACE = {"termination_grace_seconds": 2, "kill_grace_seconds": 2}
_RESIDENCY = {"one_gpu": True, "one_model_resident": True}
_RESTARTS = {"resume": False, "retry_failed_drawsets": False}
CAPS = _DEADLINES | _GRACE | _RESIDENCY | _RESTARTS


def roster():
    """List the fixed combinations of seed, model and input batch."""
    from itertools import product

    return [
        {"id": f"s{seed}-{arch}-{batch}", "seed": seed, "model": arch, "batch": batch}
        for seed, arch, batch in product(_SEEDS, _ARCHITECTURES, ("B0", "B1"))
    ]


def _stream(cell, replicate, partition):
    """Use the low 63 bits of the first eight SHA-256 bytes as the probe seed."""
    name = f"{DOMAIN}/{cell}/r{replicate:02d}/{partition}"
    prefix = hashlib.sha256(name.encode()).digest()[:8]
    seed = int.from_bytes(prefix, "big") & ((1 << 63) - 1)

    record = {"id": name, "cell": cell, "replicate": replicate}
    return record | {"partition": partition, "seed": seed}


def streams():
    """Derive deterministic random streams for every cell, replicate and partition."""
    from itertools import product

    draws = product(roster(), range(_REPLICATES), _PARTITIONS)
    return [_stream(cell["id"], r, part) for cell, r, part in draws]


def digest(path):
    """Stream the file to compute its SHA-256 checksum."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def object_digest(value):
    """Hash a canonical JSON encoding of the supplied value."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _unique_fields(items):
    """Build a mapping and reject duplicate fields."""
    fields = {}
    for key, value in items:
        if key in fields:
            raise ValueError(f"duplicate JSON key: {key}")

        fields[key] = value
    return fields


def _reject_constant(value):
    """Reject non-finite numeric literals in a measurement record."""
    raise ValueError(f"Non-finite number in JSON: {value}")


def read_json(path):
    """Read a JSON record, rejecting duplicate fields and non-finite constants."""
    text = Path(path).read_text()
    return json.loads(
        text, object_pairs_hook=_unique_fields, parse_constant=_reject_constant
    )


def write_json(path, value):
    """Publish a complete JSON record atomically and fail if the destination exists."""
    import os
    import tempfile

    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".unpublished-", dir=path.parent)

    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

        os.link(temporary, path)  # Linking fails atomically with EEXIST if the destination exists.
    finally:
        os.unlink(temporary)


def check_hashes(ledger):
    """Report each missing, unreadable or changed file in the ledger."""
    errors = []
    for path, expected in ledger.items():
        try:
            actual = digest(path)

        except OSError as e:
            errors.append(f"missing/unreadable: {path}: {e}")
        else:
            if actual != expected:
                errors.append(f"hash mismatch: {path}")

    return errors


def _model_tensors(arch):
    """Enumerate parameters and persistent buffers in model construction order."""
    tensors = []

    def add(name, shape, kind="parameter", dtype="torch.float32"):
        """Add a parameter or buffer to the expected tensor schema."""
        tensors.append({"name": name, "shape": shape, "kind": kind, "dtype": dtype})

    def bn(name, channels):
        """Add batch-normalisation weights and running statistics."""
        for field in ("weight", "bias"):
            add(name + "." + field, [channels])

        for field in ("running_mean", "running_var"):
            add(name + "." + field, [channels], "buffer")
        add(name + ".num_batches_tracked", [], "buffer", "torch.int64")

    add("_base.conv1.weight", [64, 3, 7, 7])
    bn("_base.bn1", 64)
    inc = 64

    for layer, out in enumerate((64, 128, 256, 512), 1):
        for block in range(2):
            name = f"_base.layer{layer}.{block}"
            add(name + ".conv1.weight", [out, inc, 3, 3])
            bn(name + ".bn1", out)

            add(name + ".conv2.weight", [out, out, 3, 3])
            bn(name + ".bn2", out)

            if layer > 1 and block == 0 and arch == "resnet18":
                add(name + ".downsample.0.weight", [out, inc, 1, 1])
                bn(name + ".downsample.1", out)
            inc = out

    add("_base.fc.weight", [100, 512])
    add("_base.fc.bias", [100])
    return tensors


def _group(name, items):
    """Describe an ordered group of parameters and its size."""
    import math

    return {
        "name": name,
        "size": sum(math.prod(t["shape"]) for t in items),
        "parameters": [t["name"] for t in items],
    }


def _stage_groups(params):
    """Assign the stem, residual stages and classifier in forward order."""
    names = ("stem", "layer1", "layer2", "layer3", "layer4", "head")

    def stage(tensor):
        """Map a parameter to its network stage."""
        name = tensor["name"]
        if name.startswith("_base.fc."):
            return "head"

        return next((s for s in names[1:5] if name.startswith(f"_base.{s}.")), "stem")

    return [_group(n, [t for t in params if stage(t) == n]) for n in names]


def _layer_groups(params):
    """Group convolutional and linear parameters by module, then collect the rest."""
    layers = []
    claimed: set[str] = set()
    for t in params:
        name = t["name"].rsplit(".", 1)[0]

        if len(t["shape"]) in (2, 4):
            items = [x for x in params if x["name"].rsplit(".", 1)[0] == name]
            layers.append(_group(name, items))
            claimed.update(x["name"] for x in items)

    layers.append(_group("rest", [t for t in params if t["name"] not in claimed]))
    return layers


def architecture_contract(arch):
    """Derive the expected tensor shapes and partitions from the architecture specification."""
    import math

    if arch not in _ARCHITECTURES:
        raise ValueError("unknown architecture")
    tensors = _model_tensors(arch)
    params = [t for t in tensors if t["kind"] == "parameter"]

    groups = {"stage": _stage_groups(params), "layer": _layer_groups(params)}
    count = sum(math.prod(t["shape"]) for t in params)
    return {"tensors": tensors, **groups, "parameter_count": count}


def _dataset_contract(data_root):
    """Specify the local test split, normalisation and fine-label batches."""
    root = os.path.relpath(Path(data_root).resolve())
    dataset: dict[str, Any] = dict(name="CIFAR-100", root=root)
    dataset.update(train=False, download=False)

    dataset.update(mean=[0.5071, 0.4865, 0.4409], std=[0.2673, 0.2564, 0.2762])
    dataset.update(augmentation=False, batch_size=32, target="fine_labels")
    return dataset


def _arithmetic_contract():
    """Specify precision, deterministic execution and the evaluation loss."""
    precision = dict.fromkeys(("parameters", "input", "hvp"), "torch.float32")
    precision["integer_buffers"] = "preserve and record torch.int64 BatchNorm counters"

    flags = dict(autocast=False, tf32=False, deterministic_algorithms=True)
    flags["cudnn_benchmark"] = False
    return {**precision, **flags, "loss": "eval mean cross_entropy"}


def manifest_contract(
    data_root: Path | str, checkpoints: list[dict[str, Any]]
) -> dict[str, Any]:
    """Construct the fixed scientific protocol for the supplied data and checkpoints."""
    import copy

    interpreter = dict(version=sys.version, sha256=digest(sys.executable))
    contract: dict[str, Any] = dict(schema=3, python=interpreter, cells=roster())

    contract.update(replicates=_REPLICATES, probes=_PROBES, batches=BATCHES)
    contract.update(streams=streams(), statistics=STATISTICS)
    contract.update(caps=CAPS, environment=ENVIRONMENT, checkpoints=checkpoints)

    contract["partitions"] = {a: architecture_contract(a) for a in _ARCHITECTURES}
    contract["dataset"] = _dataset_contract(data_root)
    contract["arithmetic"] = _arithmetic_contract()
    return copy.deepcopy(contract)


def _scientific_sources() -> dict[str, Path]:
    """Map package-relative source names to paths in the current installation."""
    from ..direction.snapshot import PACKAGE, scientific_files

    return {p.relative_to(PACKAGE).as_posix(): p for p in scientific_files()}


def scientific_source_hashes() -> dict[str, str]:
    """Hash the installed source files directly and key the digests by package-relative path."""
    return {name: digest(path) for name, path in _scientific_sources().items()}


def _dataset_files(root):
    """Identify the test examples and their label metadata."""
    directory = Path(root) / "cifar-100-python"
    return [directory / name for name in ("test", "meta")]


def _package_versions():
    """Read dependency versions from the installed distribution metadata."""
    from importlib.metadata import version

    return {name: version(name) for name in ("torch", "torchvision", "numpy")}


def _checkpoint_record(seed, arch, path):
    """Identify a saved checkpoint by training run and file contents."""
    row = {"arch": arch, "seed": seed, "epoch": 300}
    return row | {"path": os.path.relpath(Path(path).resolve()), "sha256": digest(path)}


def build_manifest(
    data_root: Path, checkpoints: list[tuple[int, str, Path]]
) -> dict[str, Any]:
    """Build the manifest from file checksums, dataset metadata and installed versions."""
    rows = [_checkpoint_record(*checkpoint) for checkpoint in checkpoints]
    m = manifest_contract(data_root, sorted(rows, key=lambda r: (r["seed"], r["arch"])))

    m["source_hashes"] = scientific_source_hashes()
    inputs = _dataset_files(m["dataset"]["root"])
    m["data_hashes"] = {str(p): digest(p) for p in inputs}
    m["packages"] = _package_versions()

    m["provenance_limits"] = (
        "New observation using the supplied weights and fresh random draws."
    )
    return validate_manifest(m)


def _validate_checkpoints(checkpoints):
    """Require one checksummed checkpoint for every model and seed."""
    expected = {(seed, arch) for seed in _SEEDS for arch in _ARCHITECTURES}

    if (
        len(checkpoints) != len(expected)
        or {(r["seed"], r["arch"]) for r in checkpoints} != expected
    ):
        raise ValueError("checkpoint cohort must contain exactly six model/seed pairs")

    if len({row["path"] for row in checkpoints}) != len(expected):
        raise ValueError("A checkpoint path cannot represent two training runs")

    for row in checkpoints:
        valid = row["epoch"] == 300 and not Path(row["path"]).is_absolute()
        if not valid or len(row["sha256"]) != 64:
            raise ValueError("invalid saved checkpoint metadata")


def validate_manifest(m: dict[str, Any]) -> dict[str, Any]:
    """Check that the manifest specifies the full protocol and input identity."""
    checkpoints = m.get("checkpoints", [])
    _validate_checkpoints(checkpoints)

    expected = manifest_contract(m["dataset"]["root"], checkpoints)
    for key, value in expected.items():
        if m.get(key) != value:
            raise ValueError(f"manifest violates frozen contract: {key}")

    if len({s["seed"] for s in m["streams"]}) != 720:
        raise ValueError("stream seed collision")
    for key in ("source_hashes", "data_hashes", "packages"):
        if not m.get(key):
            raise ValueError(f"missing manifest identity: {key}")

    if set(m["source_hashes"]) != _scientific_sources().keys():
        raise ValueError(
            "source identity does not cover the installed scientific modules"
        )

    required = {str(path) for path in _dataset_files(m["dataset"]["root"])}
    if set(m["data_hashes"]) != required:
        raise ValueError("dataset identity must cover test and meta files")
    return m


def metadata_check(m: dict[str, Any]) -> dict[str, Any]:
    """Check source and input bytes, package versions and the Python interpreter."""
    validate_manifest(m)
    paths = _scientific_sources()
    sources = {paths[key]: value for key, value in m["source_hashes"].items()}
    errors = check_hashes(sources) + check_hashes(m["data_hashes"])

    weights = {x["path"]: x["sha256"] for x in m["checkpoints"]}
    errors.extend(check_hashes(weights))
    packages = _package_versions()
    if packages != m["packages"]:
        errors.append("package versions differ from manifest")

    result: dict[str, Any] = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }

    result["files_hashed"] = len(sources) + len(m["data_hashes"]) + len(weights)
    result.update(checkpoint_count=6, stream_count=720, cell_count=12)
    result["packages_metadata_only"] = packages

    result.update(
        tensor_or_dataset_loading=False, model_construction=False, cuda_calls=False
    )
    return result


def _check_stream(o, m, cell, replicate, partition):
    """Match one component to the assigned stream and probe budget."""
    if not isinstance(o, dict):
        raise ValueError("invalid component record")
    key = (cell["id"], replicate, partition)

    for stream in m["streams"]:
        if (stream["cell"], stream["replicate"], stream["partition"]) == key:
            break
    else:
        raise ValueError("component has no assigned stream")

    expected = dict(cell=cell["id"], replicate=replicate, partition=partition)
    expected.update(stream=stream, n_probes=_PROBES)
    for key_name, value in expected.items():
        if o.get(key_name) != value:
            raise ValueError(f"component {key_name} mismatch")


def _check_reconstruction(o, groups):
    """Check the squared norms in the declared group order using the raw Phi estimate."""
    import math

    d, f = o["diag_sq"], o["full_sq"]
    phi, norms = o["phi_returned"], o["diag_frob_returned"]
    if not isinstance(norms, dict) or len(d) != len(groups):
        raise ValueError("component dimension/order mismatch")

    if list(norms) != [g["name"] for g in groups]:
        raise ValueError("component dimension/order mismatch")

    valid_diagonal = all(math.isfinite(x) and x >= 0 for x in d)
    if not valid_diagonal or not math.isfinite(f) or f <= 0:
        raise ValueError("invalid squared domain")
    if not math.isfinite(phi) or phi >= 1 or sum(d) <= 0:
        raise ValueError("Expected a finite Phi below one and a positive sum of squared diagonal norms")

    for sq, norm in zip(d, norms.values(), strict=True):
        if not math.isfinite(norm) or norm < 0:
            raise ValueError("norm reconstruction mismatch")
        if not math.isclose(sq, norm * norm, rel_tol=1e-10, abs_tol=0):
            raise ValueError("norm reconstruction mismatch")

    if not math.isclose(f, math.fsum(d) / (1 - phi), rel_tol=1e-10, abs_tol=0):
        raise ValueError("full reconstruction mismatch")


def _check_observation_state(o, identity):
    """Require unchanged model and input bytes and an advancing random generator."""
    for k in ("state_before", "state_after"):
        if o[k] != identity["model_digest"]:
            raise ValueError("model changed during observation")

    for k in ("input_before", "input_after"):
        if o[k] != identity["input_digest"]:
            raise ValueError("input changed during observation")

    for k in ("generator_pre", "generator_post"):
        if not bytes.fromhex(o[k]):
            raise ValueError("empty generator state")
    if o["generator_pre"] == o["generator_post"]:
        raise ValueError("generator did not advance")


def validate_component(o, m, cell, replicate, partition, identity):
    """Check the reconstructed norms, stream and input identity of one observation."""
    import math

    _check_stream(o, m, cell, replicate, partition)
    groups = m["partitions"][cell["model"]][partition]
    if o["groups"] != groups:
        raise ValueError("partition contract mismatch")

    _check_reconstruction(o, groups)
    _check_observation_state(o, identity)

    adaptation = o["adaptation"]
    retries = adaptation["internal_retry_count"]
    if retries != "UNAVAILABLE" or adaptation["exact_draw_replay_claimed"]:
        raise ValueError("unsupported adaptation claim")

    if not math.isfinite(o["wall_seconds"]) or o["wall_seconds"] < 0:
        raise ValueError("invalid observation time")


def _read_campaign(root, manifest_hash):
    """Match both campaign records and the local manifest copy to the supplied run."""
    campaign = read_json(root / "campaign.json")
    initial = read_json(root / "run.json")

    for record in (campaign, initial):
        if record["manifest_sha256"] != manifest_hash:
            raise ValueError("run/manifest hash mismatch")
    if digest(root / "manifest.json") != manifest_hash:
        raise ValueError("run manifest copy mismatch")

    cells = roster()
    if [x["id"] for x in campaign["cells"]] != [x["id"] for x in cells]:
        raise ValueError("campaign cell roster/order mismatch")

    expected = [dict(c, status="not_started") for c in cells]
    if initial["cells"] != expected or initial["caps"] != CAPS:
        raise ValueError("initial roster/caps mismatch")
    if campaign["caps"] != CAPS:
        raise ValueError("campaign caps mismatch")

    return campaign


def _campaign_errors(root, campaign):
    """Find preservation or completeness failures that invalidate every cell."""
    errors = []
    preservation = read_json(root / "preservation.json")
    recorded = campaign.get("preservation")

    recorded_pass = isinstance(recorded, dict) and recorded.get("status") == "PASS"
    if preservation["status"] != "PASS" or not recorded_pass:
        errors.append("campaign preservation unavailable/failed")

    finished = all(c["status"] == "complete" for c in campaign["cells"])
    if campaign["complete"] != (finished and not errors):
        errors.append("campaign completeness contradicts roster")
    return errors


def _check_runtime(identity):
    """Require the declared environment, deterministic execution and float precision."""
    if identity["environment"] != ENVIRONMENT:
        raise ValueError("recorded environment mismatch")

    flags = dict(deterministic_algorithms=True, cudnn_deterministic=True)
    flags.update(cudnn_benchmark=False, matmul_tf32=False, cudnn_tf32=False)
    expected = {**flags, "autocast": False, "floating_dtype": "torch.float32"}

    runtime = identity["runtime"]
    if not isinstance(runtime, dict):
        raise ValueError("invalid recorded arithmetic flags")

    for key, value in expected.items():
        if runtime.get(key) != value:
            raise ValueError("recorded arithmetic flag mismatch: " + key)


def _check_cell_contract(identity, m, cell):
    """Verify the cell, source files, partition ownership and saved checkpoint."""
    if identity["cell"] != cell:
        raise ValueError("cell-start identity mismatch")
    if any(identity[k] != m[k] for k in ("source_hashes", "data_hashes")):
        raise ValueError("recorded source/data identity mismatch")

    _check_runtime(identity)
    groups = m["partitions"][cell["model"]]
    if identity["groups"] != {p: groups[p] for p in _PARTITIONS}:
        raise ValueError("recorded group ownership mismatch")

    checkpoint = next(
        x
        for x in m["checkpoints"]
        if x["arch"] == cell["model"] and x["seed"] == cell["seed"]
    )

    if identity["checkpoint"] != checkpoint:
        raise ValueError("loaded checkpoint identity mismatch")


def _tensor_schema(tensors):
    """Extract tensor names, shapes, roles and types in input order."""
    fields = ("name", "shape", "kind", "dtype")
    return [{k: t[k] for k in fields} for t in tensors]


def _check_model(identity, expected):
    """Check the model digest, exact restoration and complete tensor schema."""
    tensors = identity["model_tensors"]
    if identity["model_digest"] != object_digest(tensors):
        raise ValueError("model tensor digest mismatch")

    if identity["loaded_tensors"] != tensors:
        raise ValueError("loaded/model tensors differ")

    observed = sorted(_tensor_schema(tensors), key=lambda t: t["name"])
    if observed != sorted(expected, key=lambda t: t["name"]):
        raise ValueError("model tensor schema mismatch")


def _check_inputs(identity, batch):
    """Verify the fixed indices, input order and little-endian target bytes."""
    import struct

    inputs = identity["input_tensors"]
    if identity["input_digest"] != object_digest(inputs):
        raise ValueError("input digest mismatch")
    if identity["indices"] != next(b["indices"] for b in BATCHES if b["id"] == batch):
        raise ValueError("input indices mismatch")

    targets = identity["ordered_targets"]
    if len(targets) != 32 or any(
        type(v) is not int or not 0 <= v < 100 for v in targets
    ):
        raise ValueError("invalid ordered targets")

    image = dict(name="X", shape=[32, 3, 32, 32], dtype="torch.float32", kind="input")
    target = dict(name="y", shape=[32], dtype="torch.int64", kind="target")
    if _tensor_schema(inputs) != [image, target]:
        raise ValueError("input dtype/shape/order mismatch")

    target_hash = hashlib.sha256(struct.pack("<32q", *targets)).hexdigest()
    if target_hash != inputs[1]["sha256"]:
        raise ValueError("ordered targets differ from y content hash")


class _TensorLedger:
    """Check that a checkpoint or fixed batch has identical tensors wherever reused."""

    def __init__(self):
        """Start a separate tensor ledger for each campaign."""
        self.checkpoints: dict[tuple[int, str], Any] = {}
        self.batches: dict[str, Any] = {}

    def record(self, cell, identity):
        """Compare a validated cell with the first occurrence of each input."""
        key = (cell["seed"], cell["model"])
        tensors = identity["model_tensors"]
        if self.checkpoints.setdefault(key, tensors) != tensors:
            raise ValueError("same checkpoint differs across batches")

        inputs = identity["input_tensors"]
        if self.batches.setdefault(cell["batch"], inputs) != inputs:
            raise ValueError("same fixed batch differs across models/seeds")


def _read_identity(directory, m, cell, ledger):
    """Validate the starting state before accepting any paired observations."""
    path = directory / "cell-start.json"
    if not path.exists():
        return None

    identity = read_json(path)
    _check_cell_contract(identity, m, cell)
    _check_model(identity, m["partitions"][cell["model"]]["tensors"])
    _check_inputs(identity, cell["batch"])

    for tensor in identity["model_tensors"] + identity["input_tensors"]:
        checksum = tensor["sha256"]
        if len(checksum) != 64 or len(bytes.fromhex(checksum)) != 32:
            raise ValueError("invalid tensor content hash")

    ledger.record(cell, identity)
    return identity


def _read_pair(path, index, m, cell, identity):
    """Accept a contiguous pair only after both component files match their records."""
    if path.name != f"pair-{index:02d}.json":
        raise ValueError("Completed pairs must be numbered consecutively")
    if index >= _REPLICATES:
        raise ValueError("excess pairs")

    pair = read_json(path)
    if pair["replicate"] != index or pair["cell"] != cell["id"]:
        raise ValueError("pair identity mismatch")

    for part in _PARTITIONS:
        name = path.parent / f"{part}-{index:02d}.json"
        if digest(name) != pair["component_hashes"][part]:
            raise ValueError("pair component hash mismatch")

        if read_json(name) != pair[part]:
            raise ValueError("pair component differs from stage record")
        validate_component(pair[part], m, cell, index, part, identity)
    return pair


def _orphan_records(directory, count):
    """List unmatched component paths in partition order and then file order."""
    for part in _PARTITIONS:
        matched = {f"{part}-{i:02d}.json" for i in range(count)}

        for path in sorted(directory.glob(part + "-*.json")):
            if path.name not in matched:
                yield str(path)


def _check_completion(directory, cell, identity, pairs, orphans):
    """Require an attested, unchanged final state and exactly the planned pairs."""
    end = read_json(directory / "cell-complete.json")
    finished = end["cell"] == cell and end["complete_pairs"] == _REPLICATES
    if not finished or end["preservation"]["status"] != "PASS":
        raise ValueError("invalid cell-complete attestation")

    keys = ("model_tensors", "input_tensors")
    if identity is None or len(pairs) != _REPLICATES:
        raise ValueError("incomplete/changed cell marked complete")
    if any(end[k] != identity[k] for k in keys):
        raise ValueError("incomplete/changed cell marked complete")

    if orphans:
        raise ValueError("orphan in complete cell")


def _read_cell(m, directory, cell, entry, ledger, errors):
    """Retain the validated prefix of a cell even when a later record fails."""
    status = entry["status"]
    pairs: list[dict[str, Any]] = []
    orphans: list[str] = []

    try:
        identity = _read_identity(directory, m, cell, ledger)
        files = sorted(directory.glob("pair-*.json"))
        if files and identity is None:
            raise ValueError("missing cell identity")

        for index, path in enumerate(files):
            pairs.append(_read_pair(path, index, m, cell, identity))
        orphans.extend(_orphan_records(directory, len(pairs)))

        if status == "complete":
            _check_completion(directory, cell, identity, pairs, orphans)
        if entry["complete_pairs"] != len(pairs):
            raise ValueError("campaign/record pair-count mismatch")

        if status == "not_started" and directory.exists():
            raise ValueError("not-started cell has output directory")
    except (OSError, ValueError, KeyError, TypeError) as e:
        errors.append(str(e))

    row = dict(cell, status="invalid" if errors else status, pairs=pairs)
    row.update(integrity_errors=errors, orphan_records=orphans)
    return row


def read_run(m, run_dir, manifest_hash):
    """Read paired observations and report incomplete cells or integrity failures."""
    root = Path(run_dir)
    campaign = _read_campaign(root, manifest_hash)
    global_errors = _campaign_errors(root, campaign)

    cells = []
    ledger = _TensorLedger()
    stopped = False
    for cell, entry in zip(roster(), campaign["cells"], strict=True):
        status = entry["status"]

        errors = list(global_errors)
        if status not in ("complete", "failed", "timed_out", "not_started"):
            errors.append("unknown cell status")
        if stopped and status != "not_started":
            errors.append("started cell after stopping boundary")

        stopped = stopped or status != "complete"
        directory = root / cell["id"]
        cells.append(_read_cell(m, directory, cell, entry, ledger, errors))

    return cells, campaign


def parser():
    """Define manifest preparation and measurement verification options."""
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, help="existing manifest to verify")

    p.add_argument(
        "--prepare",
        action="store_true",
        help="record the supplied file paths and their checksums",
    )

    p.add_argument("--data-root", type=Path, help="local CIFAR-100 root for --prepare")

    hint = "saved checkpoint to include; repeat for each seed and model"
    spec = "SEED:MODEL=PATH"
    p.add_argument("--checkpoint", action="append", default=[], metavar=spec, help=hint)

    p.add_argument(
        "--metadata-only", action="store_true", help="verify input identity only"
    )
    p.add_argument("--run-dir", type=Path, help="measurement directory to verify")

    p.add_argument(
        "--analysis", type=Path, help="recompute and check this analysis record"
    )
    p.add_argument("--output", type=Path, help="new manifest or verification JSON file")
    return p


def _prepare(args):
    """Parse the checkpoint cohort and publish the manifest exclusively."""
    checks = (args.manifest, args.metadata_only, args.run_dir, args.analysis)

    if any(checks) or not args.data_root or not args.output:
        raise ValueError(
            "--prepare requires --data-root, six --checkpoint values and --output only"
        )

    rows = []
    for raw in args.checkpoint:
        identity, path = raw.split("=", 1)
        seed, model = identity.split(":", 1)
        rows.append((int(seed), model, Path(path)))

    write_json(args.output, build_manifest(args.data_root, rows))


def _check_analysis(args, cells, result):
    """Recompute the analysis and verify both source record checksums."""
    from off_block_hessian.experiments.crossing.analysis import analyze

    observed = read_json(args.analysis)
    recomputed = analyze(cells)
    matches = observed.get("analysis") == recomputed
    manifest = observed.get("manifest_sha256")
    campaign = observed.get("campaign_sha256")

    campaign_path = args.run_dir / "campaign.json"
    matches = matches and manifest == digest(args.manifest)
    if not matches or campaign != digest(campaign_path):
        result["errors"].append("analysis is not reproducible from fixed records")

    result["family_screen_status"] = recomputed["family"]["status"]


def _check_measurements(args, m, result):
    """Summarise the accepted pairs and attach cell integrity errors to the report."""
    cells, _ = read_run(m, args.run_dir, digest(args.manifest))

    summaries = []
    for cell in cells:
        row = {k: v for k, v in cell.items() if k != "pairs"}
        summaries.append(row | {"complete_pairs": len(cell["pairs"])})

    result["cells"] = summaries
    result["complete"] = all(
        c["status"] == "complete" and len(c["pairs"]) == _REPLICATES for c in cells
    )

    result["errors"] += [
        f"{c['id']}: {e}" for c in cells for e in c["integrity_errors"]
    ]

    if args.analysis:
        _check_analysis(args, cells, result)
    if result["errors"]:
        result["status"] = "FAIL"


def main(argv=None):
    """Prepare a manifest or verify an existing manifest and its measurements."""
    args = parser().parse_args(argv)
    if args.prepare:
        _prepare(args)
        return 0

    if not args.manifest:
        raise ValueError("--manifest is required unless --prepare is selected")
    if args.metadata_only and (args.run_dir or args.analysis):
        raise ValueError("metadata-only does not inspect records")

    if not args.metadata_only and not args.run_dir:
        raise ValueError("provide --metadata-only or --run-dir")

    m = read_json(args.manifest)
    result = metadata_check(m)
    if args.run_dir:
        _check_measurements(args, m, result)

    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
