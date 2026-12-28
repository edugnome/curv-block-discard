"""Check paired endpoints, coupling draws and the native tensor readback."""

from __future__ import annotations

import math
from itertools import combinations

import torch
from torch import Tensor

from off_block_hessian.analysis.direction_matrix import verify_decision
from off_block_hessian.corrections.overlay import CoupleFacOverlay
from off_block_hessian.corrections.subspace import ERRORS, build_control, norm
from off_block_hessian.experiments import residual_ablation as ra

from . import measure, require
from .sensitivity_factors import unpenalised
from .verify import B_NAMES, validate_readings


def parity(actual: dict, reference: dict) -> dict[str, float]:
    """Both draws must reproduce the unchanged and base-step losses on each batch."""
    errors = {k: abs(actual[k] - reference[k]) for k in ("theta", "base")}
    require(all(x <= 1e-4 for x in errors.values()), f"Shared endpoint changed: {errors}")
    return errors


def batches(b: dict) -> None:
    """Require one finite reading per candidate on each of the four saved batches."""
    require(tuple(b["reads"]) == tuple(b["batches"]) == B_NAMES, "Transfer batch order")
    for readings in b["reads"].values():
        validate_readings(readings, 1)


def _pairs(geo: dict, draw: str, seed: int) -> None:
    """Validate both seed offsets and repeat selection on the complete pair set."""
    offsets = {"primary": (100_003, 200_003), "sensitivity": (300_003, 400_003)}
    require(draw in offsets and ra.DRAWSETS[draw] == offsets[draw], "Incorrect probe offsets")
    coupling, basis = offsets[draw]

    streams = dict(coupling=seed + coupling, basis=seed + basis)
    require(geo["drawset"] == draw and geo["seeds"] == streams, f"Wrong draw: {draw}/{seed}")
    require(geo.get("pair_rule", "coupling") == "coupling", "Expected coupling ranking")

    raw = geo["coupling"]
    values = {tuple(r["pair"]): r["value"] for r in raw}
    pairs = {frozenset(k) for k in combinations(ra.GROUPS, 2)}
    observed = set(map(frozenset, values))
    require(len(raw) == len(pairs) and observed == pairs, "Incomplete coupling pairs")

    require(all(math.isfinite(x) for x in values.values()), "Non-finite coupling")

    selected = CoupleFacOverlay(max_pairs=3).select(values, 0.1)
    expected = list(map(tuple, geo["selected_pairs"]))
    require(1 <= len(selected) <= 3 and selected == expected, "Selected pairs disagree")


def _derivatives(geo: dict) -> None:
    """Check the derivative replay and the stricter masked product denominator."""
    split = geo["split_checks"]
    error = split["masked_sum"]["absolute_error"]
    require(split["passed"] and error <= 1e-6 + 1e-3 * geo["hd_norm"], "Masked product mismatch")

    for name in ("loss", "gradient"):
        replay = geo["replay_checks"][name]
        limit = 1e-6 + 1e-4 * replay["reference_norm"]
        require(replay["passed"] and replay["error_norm"] <= limit, f"Failed replay: {name}")

    add = geo["correction_additivity"]
    native = add["native_full_check"]["bitwise_equal"]
    require(add["passed"] and native, "Native correction differs")


def construction(a: dict, draw: str, seed: int) -> None:
    """Check the realised control and independently replay all four A decisions."""
    _pairs(a["geometry"], draw, seed)
    _derivatives(a["geometry"])
    validate_readings(a["reads"], 1)
    qc = a["control"]

    require(qc["status"] == "ok" and qc["min_eig"] > 0, "Unresolved control")
    rank = len(a["spectrum"])
    require(qc["gram_after"] <= 1e-9 and qc["rank"] == rank, "Control basis mismatch")

    for key in (*ERRORS, "realised_relerr"):
        require(0 <= qc[key] <= 1e-5, f"Invalid control error: {key}")

    models = a["models"]
    require(set(models) == {"base", *measure.GATED}, "Incorrect model candidates")
    require(set(a["gates"]) == set(measure.GATED), "Only the four proposals have gates")
    for point in models.values():
        unpenalised(point)

    for arm in measure.GATED:
        verify_decision(arm, models, a["reads"][0], a["gates"][arm])


def extra_checks(a: dict, first: bool) -> None:
    """Account separately for the four direct products and the single reverse read."""
    prior = a["P_direct"]
    require(set(prior) == {"ctrl_U", "full", "rest_F"}, "Missing primary endpoint")

    for reading in (a["control_model"], *prior.values(), *a["models"].values()):
        require("undamped" in reading, "Missing direct undamped score")
        unpenalised(reading)

    times = a["extra_seconds"]
    keys = {"S_ctrl_U", *("P_" + k for k in prior)}
    require(set(times) == keys and a["geometry"]["hvp"]["extra"] == len(keys), "Extra HVP count")
    require(all(math.isfinite(v) and v >= 0 for v in times.values()), "Invalid HVP times")

    repeat = a["repeat"]
    require((repeat is not None) == first, "Missing or unexpected reverse reading")

    if first:
        losses, reverse = a["reads"][0], repeat["losses"]
        validate_readings([losses, reverse], 2)
        spread = max(abs(reverse[k] - losses[k]) for k in losses)
        require(spread == repeat["spread"], "Incorrect reverse reading spread")


def factor_identity(obj: dict, a: dict) -> None:
    """Associate corrections with the capture, random streams and selected pairs."""
    keys = "seed", "step", "capture_sha256"
    require(all(obj[k] == a[k] for k in keys), "Correction belongs to another capture")

    geo = a["geometry"]
    require(obj["drawset"] == geo["drawset"], "Incorrect correction draw")
    require(obj.get("pair_rule", "coupling") == "coupling", "Incorrect factor rule")

    sp = obj["subspace"]
    require(sp["eigenvalues"].tolist() == a["spectrum"], "Stored spectrum changed")
    pairs = list(map(tuple, sp["pairs"]))
    require(pairs == list(map(tuple, geo["selected_pairs"])), "Stored pair order changed")


def readback(obj: dict, a: dict, d: Tensor, device: torch.device) -> None:
    """Reproduce the FP32 solve on the measurement device before CPU reduction."""
    factor_identity(obj, a)
    space = measure.to_space(obj["subspace"], device)
    ds = {k: v.to(device) for k, v in obj["deltas"].items()}
    d = d.to(device)

    require(measure.check_sum(ds) == a["geometry"]["additivity"], "Correction sum changed")
    require(measure.scales(d, ds) == a["scales"], "Native scales changed")
    v = space.eigenvectors
    inverse = (space.eigenvalues.abs() + 1.0).reciprocal()

    for arm in ra.ARMS:
        projection = obj["projections"][arm].to(device)
        x = -(v @ (inverse * (v.T @ projection)))
        bound = 1e-6 + 1e-4 * norm(ds[arm])
        require(norm(space.lift(x) - ds[arm]) <= bound, f"Native solve changed: {arm}")

    c, info = build_control(space, d, ds["full"], ds["rest"])
    close = norm(c - ds["ctrl_U"]) <= 1e-5 * norm(c)
    require(info["status"] == "ok" and close, "Control readback differs")
    require(measure.decide(a["models"], a["reads"][0]) == a["gates"], "Changed A gates")

    for arm, w in measure.rays(d, ds):
        if arm in ("full_B", "rest_F"):
            source = "rest" if arm == "full_B" else "full"
            ratio = norm(w - d) / norm(ds[source])
            require(abs(ratio - 1) <= 1e-5, f"Native radius changed: {arm}")

        if arm in a["models"]:
            require(a["models"][arm]["norm"] == float(w.norm()), f"Changed native norm: {arm}")
