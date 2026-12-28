"""Reconstruct the native solves and export A decisions with all observed losses.

Readback uses stored tensors and loss records while preserving the decision on A.
"""

from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING

from off_block_hessian.analysis import direction_matrix as matrix
from off_block_hessian.analysis import directions as study
from off_block_hessian.analysis.direction_pairs import PAIRS
from off_block_hessian.analysis.sensitivity import ARMS as _TRIAL_ORDER

from . import records, require
from .records import Run

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from off_block_hessian.corrections.overlay import OverlaySubspace, PairRule

    from .batches import TrainingPool

B_NAMES = study.BATCHES[1:]


def validate_readings(readings: list[dict], count: int) -> None:
    """Require alternating trial order, finite losses and reproducible repeats."""
    require(count > 0 and len(readings) == count, "Wrong number of trial repeats")

    for i, rec in enumerate(readings):
        expected = _TRIAL_ORDER[::-1] if i % 2 else _TRIAL_ORDER
        require(tuple(rec) == expected, "Missing trial or incorrect order")
        require(all(math.isfinite(x) and x >= 0 for x in rec.values()), "Invalid loss")

    require(_spread(readings) <= 1e-5, "Excessive repeat spread")


def _spread(readings: list[dict]) -> float:
    """Return the largest within-candidate loss range over repeated reads."""
    values = ([row[k] for row in readings] for k in _TRIAL_ORDER)
    return max(max(v) - min(v) for v in values)


def _trials(context: dict, readings: list[dict], a: dict) -> list[dict]:
    """Attach the original A decisions and model values to each observed loss."""
    from .measure import applied

    trials = []
    for repeat, losses in enumerate(readings):
        used = applied(losses, a["gates"])
        for k, ce in losses.items():
            row = dict(context, candidate=k, repeat=repeat, loss=ce)

            row["applied"] = used.get(k)
            row.update(decision_A=a["gates"].get(k), quadratic_A=a["models"].get(k))
            row["rejected_by"] = a["gates"].get(k, {}).get("rejected_by")
            trials.append(row)
    return trials


def rows_for_state(
    seed: int, step: int, a: dict, b: dict
) -> tuple[list[dict], list[dict]]:
    """Export each raw loss and reuse the corresponding A gate on all batches."""
    from .measure import GATED

    require(tuple(b["reads"]) == B_NAMES, "Wrong transfer batch order")
    require(set(a["gates"]) == set(GATED), "Wrong decision roster")
    decisions = {"accept_" + k: int(a["gates"][k]["accepted"]) for k in GATED}
    errors = {k: a["control"][k] for k in study.ERRORS}

    rows, trials = [], []
    for batch, readings in {"A": a["reads"], **b["reads"]}.items():
        validate_readings(readings, 3 if (seed, step) == (9001, 20) else 1)
        context = dict(seed=seed, step=step, draw="P", batch=batch)

        row = dict(context, qc="PASS", **readings[0], shorter=a["scales"]["shorter"])
        rows.append(row | decisions | errors)
        trials.extend(_trials(context, readings, a))
    return rows, trials


def _scores(rows: list[dict]) -> dict[tuple[str, str], float]:
    """Preserve the block order used to break ties and reject repeated pairs."""
    require(tuple(tuple(r["pair"]) for r in rows) == PAIRS, "Invalid block pair order")
    valid = all(math.isfinite(r["value"]) and r["value"] >= 0 for r in rows)
    require(valid, "Invalid block score")
    return {tuple(r["pair"]): r["value"] for r in rows}


def _check_pairs(geo: dict, space: OverlaySubspace, seed: int, rule: PairRule) -> None:
    """Reapply the recorded ranking rule to the original block probes."""
    from off_block_hessian.corrections.overlay import CoupleFacOverlay

    from ..residual_ablation import DRAWSETS

    coupling, basis = DRAWSETS["primary"]
    seeds = dict(coupling=seed + coupling, basis=seed + basis)
    require(geo["drawset"] == "primary" and geo["seeds"] == seeds, "Wrong draw seeds")
    scores = _scores(geo["coupling"])
    overlay = CoupleFacOverlay(max_pairs=3)

    if rule == "mass":
        selected = overlay.select_mass(_scores(geo["offdiag_sq"]))
    else:
        selected = overlay.select(scores, 0.1)

    recorded = list(map(tuple, geo["selected_pairs"]))
    require(1 <= len(selected) <= 3, "Invalid number of pairs")
    require(list(space.pairs) == selected == recorded, "Selected pairs differ")


def _check_replay(geo: dict) -> None:
    """Check derivative replay and the masked product error relative to Hd."""
    split = geo["split_checks"]
    error = split["masked_sum"]["absolute_error"]

    limit = 1e-6 + 1e-3 * geo["hd_norm"]
    valid = math.isfinite(limit) and 0 <= error <= limit
    require(split["passed"] and valid, "Masked HVP reconstruction")

    checks = geo["replay_checks"]
    require({"loss", "gradient"} <= checks.keys(), "Missing replay checks")

    for name, rec in checks.items():
        limit = 1e-6 + 1e-4 * rec["reference_norm"]
        valid = math.isfinite(limit) and 0 <= rec["error_norm"] <= limit
        require(rec["passed"] and valid, f"Replay: {name}")


def _check_solves(space: OverlaySubspace, projections: dict, ds: dict) -> None:
    """Reapply the damped inverse absolute spectrum in the stored coordinates."""
    from off_block_hessian.corrections.subspace import norm

    from ..residual_ablation import ARMS

    v = space.eigenvectors
    inverse = (space.eigenvalues.abs() + 1.0).reciprocal()
    for arm in ARMS:
        q = projections[arm].to(v.device)
        c = -(v @ (inverse * (v.T @ q)))

        bound = 1e-6 + 1e-4 * norm(ds[arm])
        require(norm(space.lift(c) - ds[arm]) <= bound, f"Native solve differs: {arm}")


def _check_control(space: OverlaySubspace, d: Tensor, ds: dict, control: dict) -> None:
    """Check the reconstructed vector and both recorded norm constraints."""
    from off_block_hessian.corrections.subspace import build_control, norm

    c, qc = build_control(space, d, ds["full"], ds["rest"])
    require(norm(c - ds["ctrl_U"]) <= 1e-5 * norm(c), "Reconstructed control differs")
    valid = all(0 <= control[k] <= 1e-5 for k in (*study.ERRORS, "realised_relerr"))
    require(qc["status"] == control["status"] and valid, "Control norm errors")


def _check_rays(d: Tensor, ds: dict, a: dict) -> None:
    """Distinguish matched correction radii from total step lengths at the gate."""
    from off_block_hessian.corrections.subspace import norm

    from . import measure

    require(measure.scales(d, ds) == a["scales"], "Incorrect correction scales")
    for k, w in measure.rays(d, ds):
        if k in ("full_B", "rest_F"):
            other = "rest" if k == "full_B" else "full"
            require(abs(norm(w - d) / norm(ds[other]) - 1) <= 1e-5, "Correction radius")

        if k == "base_scaled":
            require(abs(norm(w) / norm(d + ds["full"]) - 1) <= 1e-5, "Scaled base")
        if k in measure.GATED or k == "base":
            require(a["models"][k]["norm"] == float(w.norm()), "Gate length")

    decisions = measure.decide(a["models"], a["reads"][0])
    require(decisions == a["gates"], "Gate replay differs")


def _check_factors(
    job: Run, obj: dict, p: dict, a: dict, *, pair_rule: PairRule = "coupling"
) -> None:
    """Reconstruct the native solves, control and strict gates from saved factors."""
    from . import measure

    identity = obj["seed"], obj["step"], obj["capture_sha256"], obj["drawset"]
    expected = p["seed"], p["step"], a["capture_sha256"], "primary"
    require(identity == expected, "Factor identity differs")
    geo = a["geometry"]

    rule = obj.get("pair_rule", "coupling")
    require(geo.get("pair_rule", "coupling") == rule == pair_rule, "Wrong pair rule")
    space = measure.to_space(obj["subspace"], job.device)
    _check_pairs(geo, space, p["seed"], pair_rule)
    _check_replay(geo)

    d = p["d0"].to(job.device)
    spectrum = space.eigenvalues.tolist()
    require(spectrum == a["spectrum"] and space.dim == d.numel(), "Factor dimensions")
    ds = {k: v.to(job.device) for k, v in obj["deltas"].items()}

    require(measure.check_sum(ds) == geo["additivity"], "Correction sum mismatch")
    _check_solves(space, obj["projections"], ds)
    _check_control(space, d, ds, a["control"])
    _check_rays(d, ds, a)

    if pair_rule == "mass":
        from .mass_factors import check_scores

        check_scores(obj, p, a, pair_rule)


def phase_digest(folder: Path, seed: int, phase: str, steps: tuple[int, ...]) -> str:
    """Authenticate the entire phase against its trajectory and capture receipt."""
    path = folder / f"{phase}.json"
    states = [folder / f"{step}-{phase}.json" for step in steps]
    files = [path, folder / "capture.json", *states]
    require(all(p.resolve() == p.absolute() for p in files), f"Linked phase: {path}")

    log = records.phase_record(path, steps)
    require((log["seed"], log["phase"]) == (seed, phase), f"Wrong phase: {path}")

    capture = records.sha(folder / "capture.json")
    require(log["capture_record"] == capture, f"Capture changed: {path}")
    if phase == "B":
        frozen = records.sha(folder / "A.json")

        for state in states:
            digest = records.read(state)["frozen_a_sha256"]
            require(digest == frozen, f"A changed after transfer: {state}")
    return records.sha(path)


def verified_capture(job: Run, folder: Path, seed: int) -> dict:
    """Check the capture budget and its link to the phase manifests."""
    from .measure import roster

    steps = roster(seed)
    cap = records.read(folder / "capture.json")
    inventory = records.read(job.run / "inventory.json")
    origin = cap["provenance"]

    require(
        origin["code_sha256"] == inventory["source_sha256"]
        and origin["input_sha256"] == records.sha(job.run / "inventory.json"),
        "Capture differs from the registered source or inputs",
    )

    done = cap["qc"] == "PASS" and cap["seed"] == seed and cap["strict_inversion"]
    budget = (steps[-1] + 1, steps[-1] // 20 + 1)
    require(done and (cap["steps"], cap["refreshes"]) == budget, "Training budget")

    require(tuple(map(int, cap["states"])) == steps, "Capture roster")
    for phase in ("A", "B"):
        phase_digest(folder, seed, phase, steps)
    return cap


def _verify_transfer(
    root: Path, p: dict, b: dict, pool: TrainingPool, hashes: dict[int, str]
) -> None:
    """Check transferred IDs and round-trip tensors against the saved A batch."""
    import torch

    from .. import causal_diagnostics as cd

    seed, step = p["seed"], p["step"]
    excluded: list[int] = []
    chosen = pool.transfer_ids(seed, step, p["ids"], hashes, skipped=excluded)
    matches = excluded == b["duplicate_ids_skipped"] and tuple(b["batches"]) == B_NAMES
    require(matches, "Transfer selection changed")

    for index, name in enumerate(B_NAMES):
        entry = b["batches"][name]
        batch = records.read_tensor(root, entry)
        ids = chosen[64 * index : 64 * (index + 1)]
        pool.check_batch(batch, ids, hashes)

        require(
            ids == entry["ids"] and cd.tensor_sha256(batch["x"]) == entry["x_sha256"],
            "Transfer tensor identity changed",
        )

        if seed == 9001 and step == 20:
            expected = pool.other_batch(seed, step, ids, hashes)["x"]
            require(torch.equal(batch["x"], expected), "Augmentation replay differs")
        del batch


def check_state(record: dict, cap: dict, step: int, phase: str) -> None:
    """Match one measurement to its phase, captured state and numerical sources."""
    seed = cap["seed"]
    capture = cap["states"][str(step)]["capture_sha256"]
    fields = "seed", "step", "phase", "capture_sha256", "qc"
    expected = seed, step, phase, capture, "PASS"

    identity = tuple(record[k] for k in fields)
    same_code = record["source_sha256"] == cap["provenance"]["code_sha256"]
    valid = identity == expected and same_code and record["state_and_rng_unchanged"]
    require(valid, f"Invalid state: {seed}/{step}/{phase}")


def _verify_state(
    job: Run, cap: dict, step: int, pool: TrainingPool, hashes: dict[int, str]
) -> tuple[dict, dict]:
    """Read both phases against one capture and release its tensors before export."""
    from .capture import capture_dir, load_state

    seed = cap["seed"]
    folder = records.seed_dir(job, seed)
    root = capture_dir(job, seed, step)
    a, b = (records.read(folder / f"{step}-{name}.json") for name in ("A", "B"))

    check_state(a, cap, step, "A")
    check_state(b, cap, step, "B")
    require(b["frozen_a_sha256"] == records.sha(folder / "A.json"), "A changed after B")

    p = load_state(job, seed, step, cap["states"][str(step)], pool, hashes)
    _check_factors(job, records.read_tensor(root, a["factors"]), p, a)
    _verify_transfer(root, p, b, pool, hashes)
    return a, b


def verify_seed(job: Run, seed: int) -> tuple[list[dict], list[dict], dict]:
    """Verify all captured states and both phase receipts for one seed."""
    from .measure import roster

    cap = verified_capture(job, records.seed_dir(job, seed), seed)
    pool, hashes = job.data()
    seconds = {"capture": cap["cost"]["seconds"], "A": 0.0, "B": 0.0}
    peak = cap["cost"]["peak_cuda_allocated"]

    rows, trials = [], []
    spreads: list[float] = []
    for step in roster(seed):
        a, b = _verify_state(job, cap, step, pool, hashes)

        for phase, rec in (("A", a), ("B", b)):
            seconds[phase] += rec["cost"]["seconds"]
            peak = max(peak, rec["cost"]["peak_cuda_allocated"])

        batch_rows, raw = rows_for_state(seed, step, a, b)
        rows.extend(batch_rows)
        trials.extend(raw)
        spreads.extend(_spread(r) for r in (a["reads"], *b["reads"].values()))

    metrics = dict(seconds=seconds, peak_cuda_allocated=peak)
    metrics["max_repeat_spread"] = max(spreads)
    metrics["max_errors"] = {k: max(r[k] for r in rows) for k in study.ERRORS}
    metrics["verified_ids"] = len(rows) * 64
    return rows, trials, metrics


def export(
    rows: list[dict], trials: list[dict], fields: list[str]
) -> tuple[bytes, bytes]:
    """Serialise the first scalar observations and all separate trials."""
    import csv
    import io

    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    raw = "".join(json.dumps(r, allow_nan=False) + "\n" for r in trials)
    return text.getvalue().encode(), raw.encode()


def _save_exports(folder: Path, rows: list[dict], trials: list[dict]) -> dict:
    """Require byte-identical scalar and trial files when repeating verification."""
    outputs = export(rows, trials, records.export_fields())
    files = {}
    for name, data in zip(("primary.csv", "trials.jsonl"), outputs, strict=True):
        path = folder / name

        if path.exists():
            require(path.read_bytes() == data, f"Export changed: {name}")
        else:
            records.exclusive(path, data)
        files[name] = records.sha(path)

    return files


def verify(job: Run) -> None:
    """Verify the scalar exports of an archive, or the tensors of a live run."""
    inventory = records.read(job.run / "inventory.json")
    if "registration_schema" not in inventory:
        matrix.checked_cell(job.run, job.profile.name)
        return

    job.check_registration()
    start = time.monotonic()
    folder = job.run / matrix.OBSERVATIONS
    rows, trials, metrics = [], [], {}
    registration = records.sha(job.run / "freeze/manifest.json")

    for seed in study.SEEDS:
        identity = records.read(records.seed_dir(job, seed) / "device.json")
        require(identity["freeze_sha256"] == registration, "Wrong registration")
        measured, raw, metrics[str(seed)] = verify_seed(job, seed)

        rows.extend(measured)
        trials.extend(raw)
        print("Verified", seed, flush=True)

    expected = len(study.SEEDS) * len(study.STEPS) * len(study.BATCHES)
    require(
        len(rows) == expected and len(trials) == expected * len(_TRIAL_ORDER),
        "Incomplete construction or transfer observations",
    )

    files = _save_exports(folder, rows, trials)
    path = folder / "verified.json"
    result = dict(
        qc="PASS", seeds=metrics, rows=len(rows), observations=len(trials), files=files
    )

    if path.exists():
        old = records.read(path)
        require(all(old[k] == v for k, v in result.items()), "Verification changed")
        return

    result.update(
        cost=records.cost(start, job.device), bytes=records.bytes_used(job.run)
    )
    records.same_or_new(path, result)
