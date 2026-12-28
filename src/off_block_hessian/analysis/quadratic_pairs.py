"""Compare model scores and measured losses for paired correction draws."""

from dataclasses import asdict, dataclass
from itertools import product
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from off_block_hessian.analysis import directions as design
from off_block_hessian.analysis import quadratic as quad
from off_block_hessian.analysis.direction_matrix import verify_decision
from off_block_hessian.analysis.directions import BAND
from off_block_hessian.records.article import Record, State, paired_states

REFERENCE = "resnet50-cars"
CELLS = (REFERENCE, "resnet50-cub", "resnet18-cars", "resnet18-cub")
Pair = tuple[str, str]


def _close(actual: np.ndarray, expected: np.ndarray, tolerance: float) -> None:
    """Check reconstruction in the norm of the original coordinates."""
    norm = np.linalg.norm
    if not norm(actual - expected) <= 1e-8 + tolerance * norm(expected):
        raise ValueError("Inconsistent reduced coordinates or matrices")


def _recover(
    model: quad.ReducedModel, eigen: quad.Eigensystem, data: Record
) -> dict[str, np.ndarray]:
    """Recover coordinates and verify the absolute-eigenvalue solve and control."""
    values, vectors = eigen

    white = np.asarray(data["W"])
    _close(model.gram, model.gram.T, 1e-10)
    _close(white @ model.gram @ white.T, np.eye(len(values)), 1e-8)

    signed = (vectors * values) @ vectors.T
    for row, expected in zip(model.curvature, signed, strict=True):
        _close(row, expected, 1e-9)

    x = {}
    for name in ("full", "rest", "off", "ctrl_U"):
        x[name] = model.coordinates(np.asarray(data["dots"][name]))
        _close(x[name], np.asarray(data["x"][name]), 1e-8)
        _close(white @ data["y"][name], x[name], 1e-6)

    for name in ("full", "rest", "off"):
        projection = vectors.T @ data["projections"][name]
        solution = -vectors @ (projection / (abs(values) + model.damping))
        _close(solution, x[name], 1.1e-4)

    axis = model.coordinates(model.base)
    control = quad.transverse_control(axis, x["full"], x["rest"], model.gram)
    _close(control, x["ctrl_U"], 1e-5)

    x["rest_F"] = x["rest"] * data["scales"]["rest_F"]
    x["full_B"] = x["full"] * data["scales"]["full_B"]
    return x


def _sign(value: float, band: float = 0.0) -> int:
    """Use a strict sign outside the supplied indifference band."""
    if not isfinite(value):
        raise ValueError("Non-finite model or loss contrast")
    return int(value > band) - int(value < -band)


def _reconstruct(
    data: Record,
) -> tuple[dict[str, quad.Scores], dict[str, quad.Gap], quad.Scores]:
    """Score the signed form and check the interaction with two off coordinates."""
    if data["s"] != data["projections"]["full"] or data["damping"] != 1:
        raise ValueError("Inconsistent projected residual or damping")

    gram, hessian, residual, base = (np.asarray(data[k]) for k in ("G", "H", "s", "h"))
    model = quad.ReducedModel(gram, hessian, residual, base, data["damping"])
    eigen = np.asarray(data["mu"]), np.asarray(data["V"])
    x = _recover(model, eigen, data)

    interaction = model.interaction(x["off"], x["rest"])
    alternate = model.interaction(x["full"] - x["rest"], x["rest"])
    for a, b in zip(interaction, alternate, strict=True):
        if _sign(a, BAND) != _sign(b, BAND):
            raise ValueError("Interaction sign depends on the off coordinates")

    scores = {name: model.scores(v) for name, v in x.items()}
    gaps = {k: model.gap(x["full"], x[k], eigen) for k in ("rest_F", "ctrl_U")}
    if any(g.metric <= 0 for g in gaps.values()):
        raise ValueError("Undefined normalised gap for coincident proposals")
    return scores, gaps, interaction


def _recorded(
    models: Record, reduced: Record, subtract: bool
) -> dict[str, quad.Scores]:
    """Use direct q where available; only the original reference lacks this field."""
    scores = {}

    for arm, point in models.items():
        if ("undamped" in point) == subtract:
            raise ValueError(f"Unexpected source of the unpenalised score for {arm}")

        m = point["model"]
        penalty = reduced["damping"] * point["norm"] ** 2 / 2
        q = m - penalty if subtract else point["undamped"]
        actual = reduced["damping"] * reduced["displacements"][arm] ** 2 / 2

        for p in (penalty,) if subtract else (penalty, actual):
            if not abs(q - (m - p)) <= 1e-6 + 1e-5 * (abs(m) + p):
                raise ValueError(f"Inconsistent displacement penalty for {arm}")
        scores[arm] = quad.Scores(m, q)

    return scores


def _endpoints(a: Record, reduced: Record) -> dict[str, Pair]:
    """Choose candidates by correction length; full_B denotes full scaled to h."""
    norms = a["geometry"]["correction_norms"]
    full, rest = norms["full"], norms["rest"]
    scales = a["scales"]

    if min(full, rest) <= 0 or scales != reduced["scales"]:
        raise ValueError("Inconsistent correction lengths")
    if scales["shorter"] != ("full" if full <= rest else "rest"):
        raise ValueError("Incorrect shorter correction")

    for name, factor in (("rest_F", full / rest), ("full_B", rest / full)):
        if abs(scales[name] - factor) >= 1e-12:
            raise ValueError(f"Invalid length scale for {name}")

    f = ("full", "rest_F")
    h = ("full_B", "rest")
    short, long = (f, h) if full <= rest else (h, f)

    return {
        "r": short, "R": long, "F": f, "F_same_graph": f,
        "D": ("full", "ctrl_U"), "T": ("ctrl_U", "rest_F"),
    }


@dataclass(frozen=True)
class Contrast:
    """Recorded score difference, reconstruction and measured loss contrast."""

    left: str
    right: str
    source: str
    delta: float

    reconstructed: float
    ce: float
    archived_delta: float | None

    def audit(self) -> Record:
        """Report signs at each loss threshold alongside the raw model differences."""
        row = asdict(self)
        row["abs_error"] = abs(self.delta - self.reconstructed)
        row["abs_margin"] = abs(self.delta)
        row["model_sign"] = _sign(self.delta)

        row["rec_sign"] = _sign(self.reconstructed)
        row["sign_changed"] = self.sign_changed
        row["disputed"] = self.disputed

        for index, threshold in enumerate((BAND, 1e-3, 1e-2)):
            row[f"ce_sign_{index}"] = _sign(self.ce, threshold)
        return row

    @property
    def sign_changed(self) -> bool:
        """Compare strict model signs before and after the Gram solve."""
        return _sign(self.delta) != _sign(self.reconstructed)

    @property
    def disputed(self) -> bool:
        """Flag signs that change or whose margin is within the largest discrepancy."""
        error = abs(self.delta - self.reconstructed)
        if self.archived_delta is not None:
            error = max(error, abs(self.delta - self.archived_delta))

        return abs(self.delta) <= error or self.sign_changed


def _contrasts(
    key: State, draw: str, a: Record, direct: Record, reduced: Record,
    endpoints: dict[str, Pair], scores: dict[str, quad.Scores],
) -> dict[Pair, Contrast]:
    """Distinguish original P endpoints from controls compared on one HVP graph."""
    reference = draw == "P" and key[0] == REFERENCE

    subtract = reference and "undamped" not in a["models"]["base"]
    original = _recorded(a["models"], reduced, subtract)
    graph = _recorded(direct, reduced, False)
    if original["base"] != (reduced["m0"], reduced["q0"]):
        raise ValueError("Model baselines disagree")

    losses = a["reads"][0]
    result = {}
    for i, model in enumerate(("m", "q")):
        for name, (left, right) in endpoints.items():
            same_graph = name in ("F_same_graph", "D", "T")

            selected = graph if same_graph else original
            source = f"direct_{draw}"
            if draw == "P" and not same_graph:
                inferred = model == "q" and subtract
                source = "archived_P_subtraction" if inferred else "archived_P_direct"

            archived = None
            if {left, right} <= original.keys() & graph.keys():
                archived = original[left][i] - original[right][i]
            delta = selected[left][i] - selected[right][i]
            predicted = scores[left][i] - scores[right][i]

            measured = losses[left] - losses[right]
            result[model, name] = Contrast(
                left, right, source, delta, predicted, measured, archived
            )

        shift = result[model, "F_same_graph"].delta - result[model, "D"].delta
        if not isclose(result[model, "T"].delta, shift, rel_tol=0, abs_tol=1e-10):
            raise ValueError("Inconsistent control contrast on a common graph")

    return result


def _both_pass(a: Record, pair: Pair) -> bool:
    """Recheck all three acceptance tests on A before selecting the shorter pair."""
    for arm in design.GATED:
        verify_decision(arm, a["models"], a["reads"][0], a["gates"][arm])

    return all(a["gates"][name]["accepted"] for name in pair)


def interaction(values: dict[str, float]) -> float:
    """Take a difference of component effects before acceptance."""
    return fsum((values["full"], -values["rest"], -values["off"], values["base"]))


@dataclass(frozen=True)
class Checkpoint:
    """Scores for one draw at a fixed network state."""

    contrasts: dict[Pair, Contrast]
    gaps: dict[str, quad.Gap]
    interactions: dict[str, float]
    fraction: float
    accepted: bool

    length_ratio: float
    control_length_gap: float
    control_loss_b: float
    baseline: float

    @property
    def ordered(self) -> bool:
        """Test the order b_F, full, control by increasing loss on A."""
        vs_rest = self.contrasts["m", "F"].ce
        vs_control = self.contrasts["m", "D"].ce
        return vs_rest > BAND and vs_control < -BAND

    def opposed(self, model: str) -> bool:
        """The model prefers full and loss prefers the remainder at the short length."""
        comparison = self.contrasts[model, "r"]
        return comparison.delta < 0 and comparison.ce > BAND

    @property
    def interval_error(self) -> float:
        """Compare control minus full at r with the reverse recorded contrast."""
        predicted = self.gaps["rest_F"].at(self.fraction)
        return abs(predicted + self.contrasts["m", "r"].delta)


Draw = dict[State, Checkpoint]


def _checkpoint(
    key: State, draw: str, record: Record, reduced: Record, s: Record
) -> Checkpoint:
    """Pair the original losses with same-graph P scores stored in the S record."""
    a = record["a"]
    batches = record["b"]["reads"]

    if not a["capture_sha256"] == s["capture_sha256"] == record["b"]["capture_sha256"]:
        raise ValueError(f"Different captures at {key}")
    if set(batches) != set(design.BATCHES[1:]):
        raise ValueError("Expected four transfer batches")

    if len(a["reads"]) != 1 or any(len(v) != 1 for v in batches.values()):
        raise ValueError("Expected one main reading per batch")
    b = [v[0] for v in batches.values()]
    if any(not all(map(isfinite, v.values())) for v in [a["reads"][0], *b]):
        raise ValueError(f"Non-finite endpoint loss at {key}")

    if draw == "P":
        direct = s["P_direct"]
    else:
        direct = {**a["models"], "ctrl_U": a["control_model"]}

    scores, gaps, mixed = _reconstruct(reduced)
    pairs = _endpoints(a, reduced)
    contrasts = _contrasts(key, draw, a, direct, reduced, pairs, scores)
    ia = interaction(a["reads"][0])
    ib = mean(interaction(v) for v in b)

    terms = {"A": ia, "B": ib, "m": mixed.m, "q": mixed.q}
    fraction = min(1.0, a["scales"]["full_B"])
    lengths = reduced["displacements"]
    left, right = pairs["r"]
    accepted = _both_pass(a, pairs["r"])

    return Checkpoint(
        contrasts, gaps, terms, fraction, accepted, lengths[left] / lengths[right],
        lengths["ctrl_U"] - lengths["rest_F"],
        mean(v["ctrl_U"] - v["rest_F"] for v in b), reduced["m0"],
    )


def paired_comparisons(root: Path) -> dict[str, Draw]:
    """Join observations, native systems and same-graph scores by checkpoint."""
    observations = {d: paired_states(root, d) for d in "PS"}
    keys = set(product(CELLS, design.SEEDS, design.STEPS))
    result: dict[str, Draw] = {}

    for draw, records in observations.items():
        systems = paired_states(root, draw, reduced=True)
        if records.keys() != keys or systems.keys() != keys:
            raise ValueError(f"Incomplete paired measurements for {draw}")

        result[draw] = {}
        for key, record in records.items():
            s = observations["S"][key]["a"]
            result[draw][key] = _checkpoint(key, draw, record, systems[key], s)

    return result


def model_audit(root: Path) -> list[Record]:
    """Return every recorded m and q contrast with its source and reconstruction."""
    rows = []
    for draw, group in paired_comparisons(root).items():
        for (cell, seed, step), state in group.items():
            key = dict(cell=cell, seed=seed, step=step, draw=draw)

            for (model, pair), contrast in state.contrasts.items():
                rows.append(dict(key, model=model, pair=pair, **contrast.audit()))

    return rows
