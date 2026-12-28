"""Replay the pilot on A using its saved pair selection and factors."""

import csv
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import build_control
from off_block_hessian.experiments import causal_diagnostics as cd
from off_block_hessian.experiments import residual_ablation as ra
from off_block_hessian.experiments.pilot_geometry import ROSTER, Case

from . import measure, records, require
from .records import Run

# Identify the pilot references by the digests of their contents.
_ANCHORS_SHA256 = "c790224db7c3d47b3ab908d8152aa1abfb1680deed49ca957b18b6fa1a2039b0"
_TENSORS_SHA256 = "2cfcc5da1a5ec387c92dfc1bdd09cdcb4867f2061286718c69a3e3b86d9520ae"


def replay_order() -> list[Case]:
    """Return the pilot draw keys, with the two initial comparisons first."""
    first = [(ra.SEEDS[0], step, "primary") for step in ra.STEPS[:2]]
    return first + [key for key in ROSTER if key not in first]


def _anchor(row: dict, shorter: str, losses: dict, gates: dict) -> dict:
    """Compare a native or shortened correction with both pilot loss readings."""
    label, arm = row["label"], row["arm"]
    key = arm
    if label == "lower" and arm != shorter:
        key = {"full": "full_B", "rest": "rest_F"}[arm]

    loss, gate = losses[key], gates[key]
    errors = [abs(loss - float(row[k])) for k in ("loss", "original_loss")]
    base_error = abs(losses["base"] - float(row["base_loss"]))
    same = str(gate["accepted"]) == row["accepted"] == row["original_accepted"]

    require(
        same and base_error <= 1e-4 and all(err <= 1e-4 for err in errors),
        f"Pilot anchor differs ({label}, {key}): loss errors {errors}, base {base_error}",
    )

    result = dict(label=label, arm=arm, replayed=key, loss=loss)
    return dict(result, error=max(errors), base_error=base_error, gate=gate)


def compare_anchors(
    rows: list[dict], shorter: str, losses: dict, gates: dict
) -> list[dict]:
    """Check every native and matched-radius pilot loss and strict gate once."""
    expected = {("unit", arm) for arm in ("full", "rest", "off")}
    expected.update({("lower", "full"), ("lower", "rest")})

    actual = {(row["label"], row["arm"]) for row in rows}
    require(len(rows) == len(actual) and actual == expected, "Invalid pilot anchors")
    require(shorter in ("full", "rest"), "Unknown shorter correction")
    return [_anchor(row, shorter, losses, gates) for row in rows]


def _solve(
    model: nn.Module, p: dict, f: dict, d: Tensor
) -> tuple[OverlaySubspace, dict, dict, dict]:
    """Solve in the saved basis and release the curvature graph before loss trials."""
    seed = f["seed"] + ra.DRAWSETS[f["drawset"]][0]
    generator = torch.Generator(device=d.device).manual_seed(seed)

    cur, checks = cd.replay_curvature(model, p, n_probes=10, generator=generator)
    hd = cur.hvp(d)
    ranges = {r["group"]: slice(r["start"], r["stop"]) for r in p["layout"]}
    split = ra.split_residual(cur.flat_grad, d, hd, cur.hvp, ranges, 1.0)

    geo = dict(split_checks=split["checks"], replay_checks=checks)
    measure.check_hvp(geo, hd)
    space = measure.to_space(f["subspace"], d.device)
    require(0 < len(space.pairs) <= 3 and space.dim == len(d), "Invalid pilot basis")

    ds = measure.checked_solve(space, split, d, hd, cur.flat_grad)
    del split
    geo["additivity"] = measure.check_sum(ds)
    shorter = measure.scales(d, ds)["shorter"]

    matched = "full_B" if shorter == "rest" else "rest_F"
    arms = ("full", "rest", "off", matched)
    models = measure.models(cur, hd, d, ds, arms)
    return space, ds, geo, models


def _replay_draw(p: dict, f: dict, rows: list[dict], device: torch.device) -> dict:
    """Recover the pilot loss comparisons before testing the two-norm control."""
    seed, step, draw = f["seed"], f["step"], f["drawset"]
    measure.check_payload(p, seed, step)
    with measure.restored(p, device) as model:
        d = p["d0"].to(device)

        space, ds, geo, models = _solve(model, p, f, d)
        args = model, p["runtime"], p["x"], p["y"], d, ds
        loss, _ = measure.evaluate(*args, arms=tuple(models))
        shorter = "rest" if "full_B" in models else "full"
        anchors = compare_anchors(rows, shorter, loss, measure.decide(models, loss))

        ds["ctrl_U"], qc = build_control(space, d, ds["full"], ds["rest"])
        control, _ = measure.evaluate(*args, arms=("ctrl_U",))
        loss.update(control)

    result = dict(seed=seed, step=step, draw=draw, anchors=anchors, loss=loss)
    result.update(models=models, geometry=geo, control=qc, pairs=space.pairs)
    # One base product, one per block and one per non-base model.
    products = len(ra.GROUPS) + len(models)
    return dict(result, D_A=loss["full"] - loss["ctrl_U"], hvp=products, qc="PASS")


def _tensor_keys(case: Case) -> tuple[str, str]:
    """Resolve a checkpoint and its draw in the pilot tensor index."""
    seed, step, draw = case
    state = f"retained/pilot/seed_{seed}/step_{step:06d}/state.pt"
    folder = f"retained/residual_ablation_v2/final/seed_{seed}_step_{step:06d}"
    return state, f"{folder}/factored_{draw}.pt"


def _inventory(data: Path, checksums: Path) -> tuple[dict, list[str]]:
    """Distinguish absent pilot tensors from changed or redirected files."""
    require(records.sha(checksums) == _TENSORS_SHA256, "Pilot tensor index changed")
    available = records.read(checksums)
    missing = []

    for name, digest in available.items():
        path = data / name
        safe = path.is_relative_to(data) and path.resolve() == path
        require(safe, f"Invalid pilot tensor path: {name}")

        if not path.is_file():
            missing.append(name)
        else:
            require(records.sha(path) == digest, f"Pilot tensor changed: {name}")
    return available, missing


def _references(anchors: Path) -> dict[Case, list[dict]]:
    """Group the authenticated comparison rows by training state and draw."""
    require(records.sha(anchors) == _ANCHORS_SHA256, "Pilot anchor table changed")
    rows: dict[Case, list[dict]] = {}

    with anchors.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["step"]), row["draw"]
            rows.setdefault(key, []).append(row)

    require(set(rows) == set(ROSTER), "Incomplete pilot comparisons")
    return rows


def _run_draw(
    job: Run, data: Path, case: Case, rows: list[dict], identity: dict, gpu: dict
) -> dict:
    """Require both tensor identities before using the pilot factorisation."""
    start = time.monotonic()
    print("Replay pilot", *case, flush=True)

    state, factor = _tensor_keys(case)
    p = measure.safe_load(data / state, identity["capture_sha256"])
    f = measure.safe_load(data / factor, identity["factor_sha256"])
    key = f["seed"], f["step"], f["drawset"]

    match = f["capture_sha256"] == identity["capture_sha256"]
    require(
        key == case and match and f["measurement_schema"] == 2, "Wrong pilot factor"
    )

    result = _replay_draw(p, f, rows, job.device)
    del p, f
    return dict(result, **identity, gpu=gpu, cost=records.cost(start, job.device))


def _check_receipt(path: Path, case: Case, identity: dict, rows: list[dict]) -> None:
    """Recheck losses and decisions when resuming from a recorded pilot draw."""
    obj = records.read(path)
    key = obj["seed"], obj["step"], obj["draw"]
    same = all(obj[k] == v for k, v in identity.items())
    require(key == case and same and obj["qc"] == "PASS", "Pilot receipt changed")

    loss = obj["loss"]
    shorter = "rest" if "full_B" in loss else "full"
    anchors = compare_anchors(rows, shorter, loss, measure.decide(obj["models"], loss))
    require(anchors == obj["anchors"], f"Changed pilot comparison: {case}")
    require(obj["D_A"] == loss["full"] - loss["ctrl_U"], f"Changed pilot loss: {case}")


def replay(job: Run, data: Path, anchors: Path, checksums: Path) -> None:
    """Replay only the available pairs of authenticated pilot state and factor files."""
    data = data.resolve(strict=True)
    rows = _references(anchors)
    available, missing = _inventory(data, checksums)

    root = job.run / "E2"
    require(not root.is_symlink(), "Linked pilot output directory")
    root.mkdir(exist_ok=True)
    files = {}
    gpu = None

    for case in replay_order():
        state, factor = _tensor_keys(case)
        if state in missing or factor in missing:
            continue

        path = root / f"{case[0]}-{case[1]}-{case[2]}.json"
        require(not path.is_symlink(), f"Linked pilot receipt: {path.name}")
        identity = dict(
            capture_sha256=available[state], factor_sha256=available[factor]
        )

        if not path.exists():
            if gpu is None:
                gpu = job.gpu()

            result = _run_draw(job, data, case, rows[case], identity, gpu)
            records.atomic_json(path, result)
            elapsed = result["cost"]["seconds"]
            print("Pilot verified", *case, f"{elapsed:.1f} s", flush=True)

        _check_receipt(path, case, identity, rows[case])
        files[path.name] = records.sha(path)

    status = "PARTIAL" if files else "SKIPPED_NO_TENSORS"
    if len(files) == len(ROSTER):
        status = "PASS"
    summary = dict(status=status, files=files, missing=missing)
    records.same_or_new(root / "summary.json", summary)
