"""Report proposal changes and local model validity on recorded training steps."""

from __future__ import annotations

from collections.abc import Iterator

from off_block_hessian.analysis import diagnostics as scalar
from off_block_hessian.analysis.bootstrap import seed_number
from off_block_hessian.analysis.diagnostics import validity_prefix
from off_block_hessian.records.article import Record

_PROPOSAL_ARMS = ("kfac+overlay", "ekfac+overlay")
_LATE_STEPS = (200, 600, 1500)
_SEEDS = ("seed_42", "seed_43", "seed_44")

PROPOSAL_SIGN_SCREEN = (
    "16 * 2**(-23) * max(1, abs(m_proposal), abs(m_kfac), lambda/2 * norm_d0**2, "
    "lambda/2 * norm_d1**2); illustrative sensitivity screen at binary32 precision. "
    "The strict delta_q < 0 count includes every refresh."
)

VALIDITY_RESOLUTION_SCREEN = (
    "abs(spacing(binary32(loss_theta))) is an illustrative subtraction-resolution scale at the rounded "
    "logged loss. Ratios use absolute "
    "signed margin or loss change divided by that scale; unavailable scales/overflowing ratios are null."
)


def _proposal_arm(bundle: Record, arm: str) -> Record:
    """Keep every refresh record and aggregate changes by seed and over the arm."""
    method = scalar.mapping(scalar.field(bundle, arm, "exp7"), f"exp7/{arm}")
    seeds = scalar.mapping(scalar.field(method, "seeds", arm), f"exp7/{arm}/seeds")

    scalar.require(
        bool(seeds) and all(isinstance(s, str) for s in seeds),
        f"exp7/{arm}: seed cohort",
    )
    records = []

    per_seed = {}
    for seed in sorted(seeds, key=seed_number):
        context = f"exp7/{arm}/{seed}"
        payload = scalar.mapping(seeds[seed], context)
        raw = scalar.nonempty_list(scalar.field(payload, "model_decrease", context), context)

        scalar.steps(raw, context)
        rows = [scalar.proposal_record(r, arm, seed) for r in raw]
        per_seed[seed] = scalar.proposal_counts(rows)
        records.extend(rows)

    return {
        "per_seed": per_seed,
        "pooled": scalar.proposal_counts(records),

        "records": records,
        "loss_rejected_nonimproving_q": [
            r for r in records if r["rejected_by"] == "loss" and r["delta_q"] >= 0
        ],
    }


def proposal_decomposition(exp7: Record | None) -> Record:
    """Report paired changes for all proposals, regardless of acceptance or gamma."""
    bundle = scalar.mapping(exp7, "exp7")
    arms = {arm: _proposal_arm(bundle, arm) for arm in _PROPOSAL_ARMS}

    return {
        "interpretation": "Each comparison uses the proposed and base steps recorded at the same refresh.",
        "definitions": {
            "delta_m": "m_proposal - m_kfac (damped model)",

            "delta_penalty": "lambda/2 * (norm_d1**2 - norm_d0**2)",
            "delta_q": "delta_m - delta_penalty (local quadratic with the explicit penalty removed)",
            "delta_loss": "loss_d1 - loss_d0 (native minibatch loss)",
            "lower_q": "strict delta_q < 0, including screened/borderline records",
            "denominator": "all recorded model_decrease refreshes, including those outside the gamma screen",

            "legacy_damping": "The original protocol specifies K-FAC lambda=1. Damping enters candidate construction.",
            "binary32_sign_screen": PROPOSAL_SIGN_SCREEN,
        },
        "arms": arms,
    }


def complete_proposal_decomposition(exp7: Record) -> Record:
    """Require the full refresh cohort for each method before export."""
    result = proposal_decomposition(exp7)
    expected = {"seed_42", "seed_43", "seed_44"}
    for arm, payload in result["arms"].items():
        scalar.require(set(payload["per_seed"]) == expected, f"{arm}: seed cohort")

        counts = [stats["n_candidates"] for stats in payload["per_seed"].values()]
        complete = all(n == 150 for n in counts) and len(payload["records"]) == 450
        scalar.require(complete, f"{arm}: expected 150 refreshes per seed and 450 records")
    return result


def _validity_meta(bundle: Record, name: str) -> Record:
    """Check the K-FAC probe protocol and positive, increasing scale grid."""
    meta = scalar.mapping(scalar.field(bundle, "meta", name), f"{name}/meta")

    for key in ("model", "dataset"):
        scalar.require(
            isinstance(meta.get(key), str) and bool(meta[key]), f"{name}/meta/{key}"
        )
    scalar.integer(scalar.field(meta, "batch_size", name), f"{name}/batch_size", positive=True)

    scalar.number(scalar.field(meta, "damping", name), f"{name}/damping", nonnegative=True)
    scalar.require(
        scalar.number(scalar.field(meta, "tolerance", name), f"{name}/tolerance") == 0.1,
        f"{name}/tolerance: expected 0.1",
    )

    grid = scalar.nonempty_list(scalar.field(meta, "t_grid", name), f"{name}/t_grid")
    previous = 0.0
    for t in grid:
        t = scalar.number(t, f"{name}/t_grid")

        scalar.require(
            t > previous, f"{name}/t_grid: expected strictly increasing positive grid"
        )
        previous = t

    scalar.require(
        meta.get("step_source", "kfac" if name == "exp11" else None) == "kfac",
        f"{name}/step_source: expected kfac",
    )
    return meta


def _probe_models(
    probe: Record, name: str, seed: str, step: int, protocol: Record,
) -> Iterator[Record]:
    """Evaluate both models on one measured curve and its original minibatch."""
    cell_context = f"{name}/{seed}/step={step}"

    curve = scalar.nonempty_list(
        scalar.field(probe, "curve_d0", cell_context), cell_context
    )

    scalar.require(
        [scalar.mapping(p, cell_context).get("t") for p in curve]
        == protocol["t_grid"],
        f"{cell_context}: curve_d0 grid",
    )

    decomposition = scalar.mapping(
        scalar.field(probe, "decomposition", cell_context), cell_context
    )

    penalty = scalar.number(
        scalar.field(decomposition, "lambda_norm_d0_sq", cell_context),
        f"{cell_context}/lambda_norm_d0_sq",
        nonnegative=True,
    )

    payoff = scalar.mapping(scalar.field(probe, "payoff", cell_context), cell_context)
    loss = scalar.number(
        scalar.field(payoff, "loss_theta", cell_context),
        f"{cell_context}/loss_theta",
    )

    spacing = scalar.binary32_loss_spacing(loss)
    for kind in ("damped", "undamped"):
        prefix = validity_prefix(
            curve, penalty, model_kind=kind, tolerance=protocol["tolerance"]
        )

        for point in prefix["points"]:
            point["absolute_delta_over_binary32_loss_spacing"] = (
                scalar.resolution_ratio(point["delta_loss"], spacing)
            )

            point["absolute_margin_over_binary32_loss_spacing"] = (
                scalar.resolution_ratio(point["signed_margin"], spacing)
            )

        yield {
            "input_bundle": name,
            "cohort": "original_late_kfac" if name == "exp11" else "kfac_seam_repeat",

            "input_record": f"{name}/seeds/{seed}/probes/step={step}",
            "seed": seed,
            "step": step,
            "input": {
                **protocol,

                "sample_ids": None,
                "batch_identity": "pre-update training minibatch identified by its run and step",
            },
            "model_kind": kind,

            "loss_theta": loss,
            "lambda_norm_d0_sq": penalty,
            "binary32_loss_spacing": spacing,
            **prefix,
        }


def validity_resolution(
    exp11: Record | None, exp11_kfac_seam: Record | None
) -> Record:
    """Report late K-FAC probes and the repeat separately on a common scale grid."""
    bundles = {"exp11": exp11, "exp11_kfac_seam": exp11_kfac_seam}

    cells: list[Record] = []
    reference = None

    for name, value in bundles.items():
        bundle = scalar.mapping(value, name)
        meta = _validity_meta(bundle, name)
        keys = ("model", "dataset", "batch_size", "damping", "tolerance", "t_grid")
        protocol = {key: meta[key] for key in keys}

        scalar.require(
            reference is None or protocol == reference,
            f"{name}: validity protocol differs from exp11",
        )
        reference = protocol

        seeds = scalar.mapping(scalar.field(bundle, "seeds", name), f"{name}/seeds")
        expected_seeds = _SEEDS if name == "exp11" else ("seed_42",)
        scalar.require(set(seeds) == set(expected_seeds), f"{name}: seed cohort")
        for seed in expected_seeds:
            context = f"{name}/{seed}"

            payload = scalar.mapping(seeds[seed], context)
            probes = scalar.nonempty_list(
                scalar.field(payload, "probes", context), f"{context}/probes"
            )
            steps = scalar.steps(probes, context)

            scalar.require(
                set(_LATE_STEPS).issubset(steps), f"{context}: missing late step cohort"
            )
            by_step = dict(zip(steps, probes, strict=True))

            for step in _LATE_STEPS:
                cells.extend(_probe_models(by_step[step], name, seed, step, protocol))

    return {
        "interpretation": "The prefix ends at the last consecutive grid point where the model agrees with the measured loss change within tolerance.",
        "definitions": {
            "tolerance": 0.1,
            "late_steps": list(_LATE_STEPS),

            "undamped_model": "curve_d0.m - 0.5 * t**2 * lambda_norm_d0_sq",
            "signed_margin": "abs(delta_loss - model) - 0.1 * abs(delta_loss); <= 0 passes",
            "undefined_prefix": "the first grid point failed; prefix_extent is null",

            "no_failure": "all sampled grid points passed; first_failure is null",
            "binary32_loss_spacing": VALIDITY_RESOLUTION_SCREEN,
        },
        "cells": cells,
    }
