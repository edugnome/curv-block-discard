"""Re-evaluate corrections at the same weights using three basis representations.

F32 uses the native products. S64 applies the stored inverse in FP64 and
Q64 rebuilds it in orthonormal coordinates. Every network evaluation uses
the original parameter precision. When both draws are requested, they share
one curvature graph. The retained capture directory must
include its original manifest and completion record beside the state tensor.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isclose, isfinite

# isort: split

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from off_block_hessian.corrections.overlay import OverlaySubspace
from off_block_hessian.corrections.subspace import Reduced, rebuild
from off_block_hessian.hessian.param_space import ParamCurvature
from off_block_hessian.records import factors
from off_block_hessian.records.article import read_data, read_study

# isort: split

from off_block_hessian.records.integrity import checksum, require, sha, verify_inputs

from . import capture, param_ops, runtime
from . import residual_ablation as ra
from .direction import measure

Row = dict[str, Any]
Vectors = dict[str, Tensor]
Norms = dict[str, float]
Case = tuple[int, int, str | None]

Trial = tuple[str, str, float, float]
Cache = dict[tuple[str, float], Row]
Request = tuple[Path, Row, Row]
_ANCHORS = {"unit": "alpha_6", "lower": "matched_full__rest"}


def correction(mapping: Reduced, residual: Tensor) -> Tensor:
    """Apply the reduced map in FP64 and return a native FP32 correction."""
    coefficients = mapping.inverse @ mapping.project(residual)
    return -mapping.lift(coefficients).float()


def schedule(norms: Norms, original: Norms) -> Iterator[Trial]:
    """Yield the unscaled proposals and both versions of each common radius."""
    for arm in ("full", "rest", "off"):
        length = norms[arm]
        require(isfinite(length) and length > 0, f"Invalid correction length: {arm}")
        yield arm, "unit", 1.0, length

    for prefix, ref in (("", norms), ("original_", original)):
        lo, hi = sorted((ref["full"], ref["rest"]))
        require(lo > 0 and isfinite(hi), "Undefined reference radius")
        radii = (lo / 2, lo, (lo + hi) / 2, hi)
        names = ("half_lower", "lower", "middle", "upper")

        for label, radius in zip(names, radii, strict=True):
            for arm in ("full", "rest"):
                yield arm, prefix + label, radius / norms[arm], radius


def _norms(vectors: Vectors) -> Norms:
    """Measure lengths before adding the base step."""
    return {key: float(v.norm()) for key, v in vectors.items()}


def _screen(mapping: Reduced) -> float:
    """Measure orthogonality using actual lifts and projections."""
    t = mapping.transform
    eye = torch.eye(t.shape[1], dtype=t.dtype, device=t.device)
    columns = [mapping.project(mapping.lift(e)) for e in eye]
    return float((torch.stack(columns, dim=1) - eye).abs().max())


def _losses(loss_at: Callable[[Tensor], float], step: Tensor, protocol: Row) -> Row:
    """Keep the first reading and check all repeats, including the base step."""
    losses = [loss_at(step) for _ in range(protocol["repeats"])]
    require(bool(losses) and all(map(isfinite, losses)), "Invalid loss readings")
    spread = max(losses) - min(losses)

    require(spread <= protocol["tolerances"]["loss_band"] / 10, "Loss repeatability")
    return dict(loss=losses[0], spread=spread, repeats=losses)


@dataclass
class Evaluation:
    """Fixed loss, curvature and base displacement for a single checkpoint."""

    curvature: ParamCurvature
    loss_at: Callable[[Tensor], float]
    base: Row
    step: Tensor

    protocol: Row
    smoke: bool = False

    def score(self, vector: Tensor, scale: float) -> Row:
        """Recompute the signed model, repeated losses and acceptance at one endpoint."""
        w = self.step + vector * scale
        scores = measure.direct(self.curvature, w)
        scores.update(_losses(self.loss_at, w, self.protocol))
        scores["correction_norm"] = float((w - self.step).norm())

        n, m, loss = scores["norm"], scores["model"], scores["loss"]
        ref = self.base
        gate = measure.gate(n, ref["norm"], m, ref["model"], loss, ref["loss"])
        delta = loss - ref["loss"]

        scores.update(scale=scale, delta=delta, gate=gate)
        scores["applied"] = delta if gate["accepted"] else 0.0
        return scores

    def _collect(self, vectors: Vectors, trials: list[Trial], rows: Row) -> Cache:
        """Share identical endpoints within one pass, retaining every radius label."""
        measured: Cache = {}
        tol = self.protocol["tolerances"]["length_rel"]

        for arm, name, scale, radius in trials:
            key = arm, scale
            if key not in measured:
                measured[key] = self.score(vectors[arm], scale)
            result = measured[key]

            close = isclose(result["correction_norm"], radius, rel_tol=tol)
            require(close, f"Incorrect radius for {name}, {arm}")
            rows.setdefault(name, {})[arm] = dict(result, target=radius)
        return measured

    def _reverse(self, vectors: Vectors, measured: Cache) -> float:
        """Check order effects with reverse-order reads reserved for calibration."""
        errors = []
        for (arm, scale), first in reversed(measured.items()):
            loss = self.loss_at(self.step + vectors[arm] * scale)
            error = abs(loss - first["loss"])

            limit = self.protocol["tolerances"]["loss_band"] / 10
            require(error <= limit, "Reverse-order loss mismatch")
            errors.append(error)
        return max(errors)

    def trials(
        self, vectors: Vectors, original: Norms, reference: Row | None = None
    ) -> Row:
        """Validate the native anchors before a separate pass over new endpoints."""

        lengths = _norms(vectors)
        tol = self.protocol["tolerances"]
        floor = self.base["norm"] * tol["near_zero_ratio"]
        require(min(lengths.values()) >= floor, "Unresolved correction length")
        measure.check_sum(vectors)

        design = list(schedule(lengths, original))
        rows: Row = {}
        measured: Cache = {}
        result: Row = dict(norms=lengths, data=rows)

        if reference is not None:
            anchors = [t for t in design if t[1] in _ANCHORS]
            measured = self._collect(vectors, anchors, rows)
            result["checks"] = _anchors(rows, reference, tol)

            if self.smoke:
                result["reverse_error"] = self._reverse(vectors, measured)

            # The fixed-radius controls remeasure the native reference endpoints.
            design = [t for t in design if t[1] not in _ANCHORS]

        controls = self._collect(vectors, design, rows)
        result["evaluations"] = len(measured) + len(controls)

        for key in measured.keys() & controls.keys():
            first, repeat = measured[key], controls[key]
            error = abs(first["loss"] - repeat["loss"])
            require(error < tol["loss_band"] / 10, f"Repeated loss changed: {key}")
            require(first["gate"] == repeat["gate"], f"Repeated gate changed: {key}")

        return result


def _anchors(rows: Row, reference: Row, tol: Row) -> list[Row]:
    """Check all three unit proposals and both arms at the shorter radius."""
    checks = []
    limits = dict(rel_tol=tol["hvp_rel"], abs_tol=tol["abs"])
    band = tol["loss_band"]

    for label, candidate in _ANCHORS.items():
        arms = ("full", "rest", "off") if label == "unit" else ("full", "rest")
        for arm in arms:
            observed = rows[label][arm]
            saved = reference["arms"][arm][candidate]

            loss = abs(observed["loss"] - saved["loss"])
            delta = abs(observed["delta"] - saved["raw_delta_loss"])
            model = isclose(observed["model"], saved["model"]["damped"], **limits)
            gates = observed["gate"] == saved["gates"]

            passed = model and gates and loss <= band and delta <= band
            check = dict(arm=arm, label=label, loss_error=loss, delta_error=delta)
            check.update(model_match=model, gates_match=gates, passed=passed)
            require(passed, f"Pilot anchor mismatch: {check}")
            checks.append(check)

    return checks


@dataclass(frozen=True)
class Draw:
    """One stored construction, its pilot endpoints and independent basis checks."""

    basis: OverlaySubspace
    record: Row
    geometry: Row

    def native_screen(self, split: Row, tol: Row) -> Row:
        """Reproduce the measured error even when the native basis failed the screen."""
        resolution = split["hvp_residual_resolution"]
        options = dict(resolution=resolution, rtol=tol["native_screen"])
        screen = ra.action_coverage(self.basis, split["off"], **options)
        expected = self.geometry["native_screen"]

        status = self.record["coverage"]["status"]
        same = screen["status"] == expected["status"] == status
        error = screen["orthonormality_error"]
        require(same and error is not None, "Different native basis screen")
        require(abs(error - expected["max_entry_error"]) < tol["abs"], "Basis error")

        return screen

    def rebuild(self, tol: Row) -> tuple[Reduced, Reduced, Row]:
        """Check rank, whitening and map difference before any FP64 trials."""
        stored, white, info = rebuild(self.basis)
        expected = self.geometry["represented_factor"]
        require(info["rank"] == expected["retained_columns"], "Basis rank changed")

        info["whitened_screen"] = _screen(white)
        for field in ("gram_after", "cholesky_relative_error", "whitened_screen"):
            require(info[field] < tol["orthogonal_gram"], f"Whitening failed: {field}")

        difference = (
            info["relative_map_difference"] - expected["map_relative_difference"]
        )
        require(abs(difference) < tol["map_match"], "Basis map mismatch")
        return stored, white, info


def _check_base(base: Row, norms: Norms, source: Row, tol: Row) -> None:
    """Match the original base step and all three native correction lengths."""
    for arm, length in norms.items():
        old = source["correction_norms"][arm]
        require(isclose(length, old, rel_tol=tol["grad_rel"], abs_tol=tol["abs"]), arm)

    baseline = source["measurements"]["baselines"]
    loss_error = abs(base["loss"] - baseline["d0"][0])
    require(loss_error <= tol["loss_band"], "Different base loss")

    for key, limit in (("norm", "length_rel"), ("model", "hvp_rel")):
        expected = baseline[key + "_d0"]
        same = isclose(base[key], expected, rel_tol=tol[limit], abs_tol=tol["abs"])
        require(same, f"Different base {key}")


def _changes(vectors: Vectors, previous: Vectors, tol: Row) -> Row:
    """Separate the arithmetic change from the subsequent change of coordinates."""
    error = vectors["full"] - vectors["rest"] - vectors["off"]
    total = sum(float(v.double().norm()) for v in vectors.values())
    require(isfinite(total) and total > 0, "Undefined correction scale")
    additivity = float(error.double().norm()) / total

    require(additivity < tol["grad_rel"], "Non-additive reduced corrections")
    changes = {}
    for arm, vector in vectors.items():
        prior = previous[arm]
        changes[arm] = float((vector - prior).double().norm() / prior.double().norm())

    return dict(additivity=additivity, relative_change_from_prior=changes)


def _representations(context: Evaluation, draw: Draw, split: Row, hd: Tensor) -> Row:
    """Compare arithmetic and the choice of coordinates in the same span."""
    tol = context.protocol["tolerances"]
    screen = draw.native_screen(split, tol)
    grad = context.curvature.flat_grad
    native = measure.checked_solve(draw.basis, split, context.step, hd, grad)

    norms = _norms(native)
    _check_base(context.base, norms, draw.record, tol)
    results = {"F32": context.trials(native, norms, draw.record["measurements"])}
    stored, white, info = draw.rebuild(tol)
    previous = native

    for tag, mapping in (("S64", stored), ("Q64", white)):
        vectors = {k: correction(mapping, split[k]) for k in native}
        changes = _changes(vectors, previous, tol)
        results[tag] = dict(context.trials(vectors, norms), **changes)
        previous = vectors

    return dict(maps=results, geometry=info, screen=screen)


def _evaluate(
    model: Any, payload: Row, device: torch.device, protocol: Row
) -> tuple[Evaluation, Row, Tensor, Row]:
    """Replay the original graph and split its residual before any trials."""
    d = payload["d0"].to(device)
    generator = torch.Generator(device=device).manual_seed(payload["seed"] + 100003)

    cur, checks = capture.replay_curvature(
        model, payload, n_probes=10, generator=generator
    )
    hd = cur.hvp(d)

    layout = payload["layout"]
    blocks = {r["group"]: slice(r["start"], r["stop"]) for r in layout}
    split = ra.split_residual(cur.flat_grad, d, hd, cur.hvp, blocks, 1.0)
    diagnostics = dict(split_checks=split["checks"], replay_checks=checks)
    measure.check_hvp(diagnostics, hd)

    params = param_ops.group_major_params(model)
    bind = param_ops.trial_loss(model, nn.CrossEntropyLoss(), params, 1.0)
    trial = bind(payload["x"].to(device), payload["y"].to(device))

    def loss_at(w: Tensor) -> float:
        """Restore the same random state and batch statistics at every trial."""
        with runtime.isolated_execution(payload["runtime"], device=device):
            return trial(w)

    base = measure.direct(cur, d, hd)
    base.update(_losses(loss_at, d, protocol))
    return Evaluation(cur, loss_at, base, d, protocol), split, hd, diagnostics


def _selection(case: Case, protocol: Row, smoke: bool) -> list[str]:
    """Restrict calibration to the designated state and its repeat sentinel."""
    seed, step, name = case
    known = seed in protocol["seeds"] and step in protocol["steps"]
    require(known, "Unregistered pilot state")

    if smoke:
        allowed = protocol["smoke"], protocol["repeat_sentinel"]
        require([seed, step] in allowed, "Not a calibration state")
    if name is None:
        return protocol["draws"]

    require(name in protocol["draws"], "Unregistered basis draw")
    return [name]


def _draw_record(
    record: Row, name: str, digest: str, rows: list[Row]
) -> tuple[Row, Row]:
    """Link the pilot result to the same draw in the inventory and geometry study."""

    draw = record["drawsets"][name]
    key = record["seed"], record["step"], name
    identity = draw["seed"], draw["step"], draw["drawset"]
    require(identity == key and draw["status"] == "complete", "Incomplete pilot draw")

    artifact = draw["factored_geometry"]
    require(artifact["sha256"] == digest, "Unregistered factor")
    require(artifact["seeds"] == draw["seeds"], "Subspace streams changed")
    for field in ("capture_sha256", "current_source_sha256"):
        require(artifact[field] == record[field], f"Factor mismatch: {field}")

    registration = record["registration"]["sha256"]
    require(artifact["registration_sha256"] == registration, "Factor registration")
    matches = [r for r in rows if (r["seed"], r["step"], r["drawset"]) == key]
    require(len(matches) == 1, f"Expected one basis record for {key}")

    geometry = matches[0]
    if "factor_sha256" in geometry:
        require(geometry["factor_sha256"] == digest, "Geometry factor mismatch")
    return draw, geometry


def _checked_result(path: Path, expected: str, case: Case, index: Path | None) -> bytes:
    """Match each pilot result to the original inventory or the supplied public index."""
    import csv

    data = path.read_bytes()
    if index is None:
        require(sha(data) == expected, "Pilot record digest")
        return data

    with index.open(encoding="utf-8", newline="") as source:
        rows = [
            row for row in csv.DictReader(source)
            if (int(row["seed"]), int(row["step"])) == case[:2]
        ]

    require(len(rows) == 1, "Missing or ambiguous pilot index entry")
    require(rows[0]["original_results_sha256"] == expected, "Unrelated pilot record")
    require(rows[0]["results_sha256"] == sha(data), "Published pilot record differs")
    return data


def _input_files(
    root: Path, inputs: Path, case: Case, smoke: bool, index: Path | None = None,
) -> tuple[Row, dict[str, Request], Row, Row]:
    """Bind captures, original measurements and factor digests to the inventory."""

    inventory = read_data(root, "pilot/inventory.json")
    specification = read_data(root, "pilot/protocol.json")
    manifest, protocol = json.loads(inventory), json.loads(specification)
    names = _selection(case, protocol, smoke)

    seed, step, _ = case
    saved = inputs / "retained"
    state = saved / "pilot" / f"seed_{seed}" / f"step_{step:06d}"
    run = saved / "residual_ablation_v2/final" / f"seed_{seed}_step_{step:06d}"

    def expected(path: Path) -> str:
        """Look up the registered bytes by their location in the retained tree."""
        return manifest[path.relative_to(inputs).as_posix()]

    tensor = state / "state.pt"
    path = run / "results.json"
    data = _checked_result(path, expected(path), case, index)
    record = json.loads(data)

    identity = record["seed"], record["step"], record["status"], record["phase"]
    require(identity == (seed, step, "complete", "final"), "Incomplete pilot state")
    driver = record["current_source_sha256"]
    require(driver == protocol["original_driver_sha256"], "Pilot code")

    digest = expected(tensor)
    require(digest == record["capture_sha256"] == checksum(tensor), "Pilot capture")
    payload, info = capture.load_capture(state)
    require(info["sha256"] == digest, "Pilot state identity")

    backend = payload["runtime"]["backend"]
    require(backend == record["runtime_flags"], "Backend mismatch")
    config = measure.check_payload(payload, seed, step)
    require(config.damping == protocol["damping"] == 1.0, "Different damping")
    require(config.tr_ratio == protocol["norm_ratio"] == 2.0, "Different norm limit")

    sources = read_study(root, "residual_basis_geometry")["rows"]
    requests = {}
    for name in names:
        factor = run / f"factored_{name}.pt"
        requests[name] = factor, *_draw_record(record, name, expected(factor), sources)

    receipt = dict(input=digest, record=expected(path), backend=backend)
    if index is not None:
        receipt.update(published_record=sha(data), public_index=checksum(index))

    receipt.update(inventory=sha(inventory), protocol=sha(specification))
    receipt.update(source=runtime.source_hashes()["sha256"], calibration=smoke)
    receipt["driver"] = driver
    receipt["registration"] = record["registration"]["sha256"]

    environment = ra.environment_identity()
    keys = ("python", "torch", "torch_cuda_build", "numpy", "torchvision")
    receipt["environment"] = {key: environment[key] for key in keys}
    return payload, requests, protocol, receipt


def _load_draw(request: Request, case: factors.Case, device: torch.device) -> Draw:
    """Verify tensor identity and selected pairs before applying a saved basis."""
    path, draw, geometry = request
    factor = factors.load_factor(path, draw["factored_geometry"], case)
    basis = factors.to_space(factor["subspace"], device)

    require(list(map(list, basis.pairs)) == draw["selected_pairs"], "Basis pairs")
    return Draw(basis, draw, geometry)


def _check_model(model: Any, payload: Row) -> None:
    """Check buffer and parameter bytes as well as modes between draws."""
    for key, tensor in model.state_dict().items():
        expected = runtime.tensor_sha256(payload["state_dict"][key])
        require(runtime.tensor_sha256(tensor) == expected, f"State changed: {key}")

    for key, module in model.named_modules():
        require(module.training == payload["modes"][key], f"Mode changed: {key}")


def replay(
    root: Path, inputs: Path, case: Case, device: torch.device, *,
    smoke: bool = False, index: Path | None = None,
) -> Row:
    """Re-evaluate both constructions or a selected draw from one pilot capture."""

    verify_inputs(root)
    payload, requests, protocol, receipt = _input_files(root, inputs, case, smoke, index)
    seed, step, selected = case
    results = {}

    with measure.restored(payload, device) as model:
        _check_model(model, payload)
        context, split, hd, diagnostics = _evaluate(model, payload, device, protocol)
        context.smoke = smoke
        receipt.update(base=context.base, **diagnostics)

        for name, request in requests.items():
            draw = _load_draw(request, (seed, step, name), device)
            result = _representations(context, draw, split, hd)
            result["factor"] = draw.record["factored_geometry"]["sha256"]
            results[name] = result

            del draw
            _check_model(model, payload)

    if selected is not None:
        return dict(case=case, **receipt, **results[selected])
    return dict(seed=seed, step=step, draws=results, **receipt)


def run(args: argparse.Namespace) -> None:
    """Re-evaluate the selected representations and save their signed contrasts."""
    case = args.seed, args.step, args.draw
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    ra.guard_output(args.output, [args.inputs, args.root / "data"])

    require(torch.cuda.device_count() == 1, "Select one CUDA device for replay")
    device = torch.device("cuda:0")
    result = replay(args.root, args.inputs, case, device, smoke=args.smoke, index=args.pilot_index)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
