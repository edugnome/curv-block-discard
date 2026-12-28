"""Validate the primary series on CPU and register the code for paired measurements."""

from __future__ import annotations

import csv
import os
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch

from off_block_hessian.analysis.direction_pairs import label
from off_block_hessian.experiments.config import DIRECTION_PROFILES
from off_block_hessian.experiments.training_comparison import build_model

# isort: split

from off_block_hessian.records.integrity import sha as sha_bytes
from off_block_hessian.records.sensitivity import CELLS, KEYS, primary_identity, utc
from off_block_hessian.records.sensitivity_inputs import Catalogue, PrimaryState

from .. import causal_diagnostics as cd
from .. import residual_ablation as ra
from . import records, require, sensitivity_factors, snapshot, verify
from .measure import GATED, SEEDS, STEPS


def _sources() -> dict:
    """Record the same installed numerical modules as the primary run."""
    return snapshot.current_sources()


def catalogue(runs: Path, cell: str, device: torch.device) -> Catalogue:
    """Open the catalogue for a registered profile using its saved run metadata."""
    job = records.Run(None, runs / cell, device, DIRECTION_PROFILES[cell])
    return Catalogue(job)


def _model(state: PrimaryState, p: dict) -> None:
    """Check every restored parameter, buffer and classifier dimension on CPU."""
    cfg = replace(cd._config_from_payload(p), pretrained=False)
    with torch.random.fork_rng(devices=[]):
        model = build_model(cfg)
    cd.restore_model(model, p)

    for name, value in model.state_dict().items():
        ref = p["state_dict"][name]
        ok = value.dtype == ref.dtype and torch.equal(value, ref)
        require(ok and bool(torch.isfinite(value).all()), f"Restored tensor differs: {name}")

    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    profile = state.job.profile
    width = 512 if profile.model == "resnet18" else 2048
    shape = head.in_features, head.out_features
    require(shape == (width, profile.num_classes), "Classifier dimensions")


def _batch_hashes(batch: dict) -> dict:
    """Index tensor bytes and the ordered image and file identifiers separately."""
    x, y = (cd.tensor_sha256(batch[k]) for k in ("x", "y"))
    ids, files = (records.digest(batch[k]) for k in ("ids", "file_sha256"))
    return dict(x=x, y=y, ids=ids, files=files)


def _inspect(out: Path, state: PrimaryState) -> dict:
    """Persist the primary scalar record and an independent reduced reconstruction."""
    a, b = state.a, state.b
    key = state.job.profile.name, a["seed"], a["step"]
    name = label(*key)

    p = state.payload()
    _model(state, p)

    hashes = {"A": _batch_hashes(p)}
    for batch in verify.B_NAMES:
        hashes[batch] = _batch_hashes(state.batch(batch))
    reduced = sensitivity_factors.extract(state.factors(), a, p["d0"])
    scores, errors = sensitivity_factors.model_changes(reduced, a["models"])

    primary = out / "data/P" / f"{name}.json"
    small = out / "reduced/P" / f"{name}.json"
    records.same_or_new(primary, dict(key=list(key), a=a, b=b))
    records.same_or_new(small, reduced)

    profile, meta = state.job.profile, state.meta
    item: dict = dict(key=name, registry=state.index.registry, layout=records.digest(p["layout"]))
    item.update(backend=meta["backend"], batches=hashes, manifest=meta["manifest_sha256"])
    item.update(capture=meta["capture_sha256"], factor=a["factors"]["sha256"])

    changes = {k: scores[k] for k in (*GATED, "ctrl_U")}
    item.update(measurements=records.digest([a, b]), models_delta=changes, errors=errors)
    item.update(dimensions=[profile.parameters, profile.num_classes])
    return dict(item, primary_sha=records.sha(primary), reduced_sha=records.sha(small))


def _profile(cat: Catalogue, out: Path) -> tuple[list[dict], int]:
    """Regenerate the original scalar exports from the verified phase files."""
    rows: list[dict] = []
    trials: list[dict] = []
    items = []

    for seed in SEEDS:
        for step in STEPS:
            state = cat.state(seed, step)
            items.append(_inspect(out, state))

            batch, observations = verify.rows_for_state(seed, step, state.a, state.b)
            rows.extend(batch)
            trials.extend(observations)

        print("Checked primary", cat.job.profile.name, seed, flush=True)

    root = cat.job.run / "E4"
    with (root / "primary.csv").open(newline="") as stream:
        fields = next(csv.reader(stream))
    outputs = verify.export(rows, trials, fields)

    for name, data in zip(("primary.csv", "trials.jsonl"), outputs, strict=True):
        require((root / name).read_bytes() == data, f"Primary export differs: {root / name}")
    return items, len(trials)


def _summary(items: list[dict], observations: int) -> dict:
    """Summarise discrepancies, margins and the sign count as descriptive checks."""
    errors = [abs(v[0]) for item in items for v in item["errors"].values()]
    models = [item["models_delta"] for item in items]
    gaps = [row["full"][0] - row["ctrl_U"][0] for row in models]

    complete = len(items) == len(KEYS) and len(errors) == len(KEYS) * len(GATED)
    require(complete, "Incomplete primary checks")

    counts = dict(entries=len(items), CE=observations, gates=len(errors))
    counts.update(max_error_m=max(errors), median_error_m=median(errors))
    wins = sum(v < 0 for v in gaps)
    return dict(counts, full_over_control=wins, min_abs_gap=min(map(abs, gaps)))


def preflight(runs: Path, out: Path, identity: str) -> None:
    """Validate all captures before allowing any sensitivity measurement."""
    require(not (out / "manifest/freeze.json").exists(), "Paired run already registered")
    code = _sources()

    entries: list[dict] = []
    freezes = {}
    count = 0

    for cell in CELLS:
        cat = catalogue(runs, cell, torch.device("cpu"))
        freezes[cell] = cat.identity

        items, observations = _profile(cat, out)
        entries.extend(items)
        count += observations

    unchanged = code == _sources() and primary_identity(runs) == identity
    require(unchanged, "Inputs changed during preflight")

    result = dict(records=entries, summary=_summary(entries, count), freezes=freezes)
    result.update(primary_sha256=identity, source_sha256=code["sha256"])
    result["versions"] = records.versions()
    records.same_or_new(out / "manifest/inputs.json", result)


def _certify(out: Path, identity: str, code: dict) -> str:
    """Verify preflight outputs and their full key order before a new or resumed run."""
    import json

    manifest = (out / "manifest/inputs.json").read_bytes()
    inputs = json.loads(manifest)
    require(inputs["primary_sha256"] == identity, "Different primary registration")
    require(inputs["source_sha256"] == code["sha256"], "Preflight code changed")

    require(inputs["versions"] == records.versions(), "Preflight environment changed")
    for row, key in zip(inputs["records"], KEYS, strict=True):
        name = label(*key)
        require(row["key"] == name, f"Unexpected preflight entry: {name}")

        for folder, field in (("data", "primary_sha"), ("reduced", "reduced_sha")):
            path = out / folder / "P" / f"{name}.json"
            require(records.sha(path) == row[field], f"Changed preflight: {name}")

    return sha_bytes(manifest)


def _registration(out: Path, identity: str) -> dict:
    """Bind the numerical sources, random streams and arithmetic environment."""
    code = _sources()
    require(torch.get_num_threads() == 1, "Use one CPU maths thread")
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    require(workspace == ":4096:8", "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch")

    spec = dict(schema=2, sources=code, version=code["sha256"], versions=records.versions())
    spec.update(inputs_sha256=_certify(out, identity, code), primary_sha256=identity)
    streams = {k: list(v) for k, v in ra.DRAWSETS.items()}
    return dict(spec, streams=streams, math_threads=1, cublas=workspace)


def freeze(runs: Path, out: Path, identity: str) -> None:
    """Close registration only after checking primary source and input snapshots."""
    import shutil

    target = out / "manifest/freeze.json"
    require(not target.exists() and not (out / "jobs").exists(), "Paired run already started")
    spec = _registration(out, identity)
    for cell in CELLS:
        catalogue(runs, cell, torch.device("cpu"))

    free = shutil.disk_usage(out).free
    require(free > 65 * 2**30, "Paired factors require more than 65 GiB of free space")
    snapshot.save_sources(out / "source", spec["sources"])
    spec.update(utc=utc(), free_start=free, hardware=records.hardware())
    records.atomic_json(target, spec)


def frozen(out: Path, identity: str, *, live: bool) -> str:
    """Refuse to resume after a code, environment or primary input change."""
    target = out / "manifest/freeze.json"
    stored = records.read(target)
    for name, value in _registration(out, identity).items():
        require(stored[name] == value, f"Changed sensitivity registration: {name}")

    snapshot.check_sources(out / "source", stored["sources"])
    if live:
        require(stored["hardware"] == records.hardware(), "GPU inventory changed")
    return records.sha(target)
