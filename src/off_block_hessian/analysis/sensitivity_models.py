"""Reconcile direct Hessian products with the signed form in the measured basis."""

from collections.abc import Iterator
from math import fsum, isfinite, sqrt
from statistics import median
from typing import NamedTuple

import numpy as np

from off_block_hessian.records.article import Record
from off_block_hessian.records.integrity import require

from . import quadratic_pairs as quadratic
from .quadratic import ReducedModel, Scores

MODELS = ("m", "q")
COMPARISONS = ("r", "R", "F", "D", "T", "F_same_graph")
CANDIDATES = ("full", "rest", "rest_F", "full_B")
Vector = list[float]
Matrix = list[Vector]


def _dot(x: Vector, y: Vector) -> float:
    """Sum products independently of the BLAS reduction order."""
    return fsum(i * j for i, j in zip(x, y, strict=True))


def _factor(gram: Matrix) -> Matrix:
    """Factor the Gram matrix once for all native projections."""
    lower = [[0.0] * len(gram) for _ in gram]
    for i, row in enumerate(lower):
        for j in range(i + 1):
            value = gram[i][j] - _dot(row[:j], lower[j][:j])

            if i == j:
                require(value > 0, "Singular correction basis")
                row[j] = sqrt(value)
            else:
                row[j] = value / lower[j][j]

    return lower


def _solve(lower: Matrix, dots: Vector) -> Vector:
    """Solve LLᵀx = Uᵀc with compensated dot products in both substitutions."""
    n = len(dots)
    x = [0.0] * n
    for i, row in enumerate(lower):
        x[i] = (dots[i] - _dot(row[:i], x[:i])) / row[i]

    for i in reversed(range(n)):
        tail = fsum(lower[j][i] * x[j] for j in range(i + 1, n))
        x[i] = (x[i] - tail) / lower[i][i]
    return x


def _form(data: Record, x: Vector) -> Scores:
    """Evaluate m and q relative to the base, retaining the penalty cross term."""
    squared = _dot(x, [_dot(row, x) for row in data["G"]])
    curvature = _dot(x, [_dot(row, x) for row in data["H"]])
    m = _dot(data["s"], x) + 0.5 * (curvature + data["damping"] * squared)
    q = m - data["damping"] * (_dot(data["h"], x) + 0.5 * squared)

    return Scores(m, q)


def _vectors(data: Record, n: int) -> None:
    """Reject truncated vectors before an array operation can broadcast them."""
    native = {"full", "rest", "off"}
    vectors = [data[k] for k in ("s", "h", "mu")]

    for key in ("projections", "x", "y", "dots"):
        names = native if key == "projections" else native | {"ctrl_U"}
        require(data[key].keys() == names, f"Unexpected reduced vectors: {key}")

        vectors.extend(data[key].values())
    for vector in vectors:
        values = np.asarray(vector)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError("Invalid reduced vector")


def _system(data: Record) -> ReducedModel:
    """Check dimensions and the row-wise symmetry and whitening tolerances."""
    n = len(data["mu"])
    require(n > 0 and data["damping"] == 1, "Invalid reduced system or damping")
    require(data["s"] == data["projections"]["full"], "Different full residuals")
    _vectors(data, n)

    gram, hessian, white, vectors = (np.asarray(data[k]) for k in ("G", "H", "W", "V"))

    for matrix in (gram, hessian, white, vectors):
        if matrix.shape != (n, n) or not np.isfinite(matrix).all():
            raise ValueError("Invalid reduced matrix")

    for row, column in zip(gram, gram.T, strict=True):
        quadratic._close(row, column, 1e-10)
    for row, target in zip(white @ gram @ white.T, np.eye(n), strict=True):
        quadratic._close(row, target, 1e-8)

    return ReducedModel(
        gram, hessian, np.asarray(data["s"]), np.asarray(data["h"]), data["damping"]
    )


def reconstruct(data: Record) -> dict[str, Scores]:
    """Check the native solve and control, then score with reproducible summation.

    The reduced eigensystem constructs the proposals using absolute eigenvalues.
    Scores use the signed curvature. A second scalar solve keeps the reported
    round-off errors independent of the installed linear algebra library.
    """
    model = _system(data)
    eigen = np.asarray(data["mu"]), np.asarray(data["V"])
    checked = quadratic._recover(model, eigen, data)
    lower = _factor(data["G"])

    x = {name: _solve(lower, dots) for name, dots in data["dots"].items()}
    for scaled, arm in (("full_B", "full"), ("rest_F", "rest")):
        x[scaled] = [v * data["scales"][scaled] for v in x[arm]]

    for name, vector in x.items():
        quadratic._close(np.asarray(vector), checked[name], 1e-8)
    return {name: _form(data, vector) for name, vector in x.items()}


def _value_source(draw: str, arm: str, inferred: bool) -> str:
    """Distinguish a repeated direct product from an inferred primary q."""
    if draw == "S":
        return "direct_S"
    if arm == "ctrl_U":
        return "new_direct_P"

    return "archive_subtraction" if inferred else "archive_direct"


class _Products(NamedTuple):
    """Original models, direct Hessian products and reduced-form changes."""

    original: dict[str, Scores]
    direct: dict[str, Scores]
    computed: dict[str, Scores]
    subtract: bool


def _values(index: Record, products: _Products) -> Iterator[Record]:
    """Report each candidate's change relative to its construction's own base."""
    original, direct, computed, subtract = products

    for arm in (*CANDIDATES, "ctrl_U"):
        for i, model in enumerate(MODELS):
            base = original["base"][i]
            old = original[arm][i] if arm in original else None
            new = direct[arm][i] if arm in direct else None

            inferred = model == "q" and subtract
            delta = (original if arm in original else direct)[arm][i] - base
            rec = computed[arm][i]
            source = _value_source(index["draw"], arm, inferred)
            row = dict(index, model=model, arm=arm, source=source, base=base)

            row.update(
                recorded=old, direct_now=new, delta=delta, reconstructed_delta=rec
            )
            row["abs_error"] = abs(rec - delta)

            row["new_abs_error"] = None if new is None else abs(rec - (new - base))
            repeated = (
                None if new is None or old is None or inferred else abs(new - old)
            )
            row["repeat_error"] = repeated

            row["sign"] = quadratic._sign(delta)
            row["reconstructed_sign"] = quadratic._sign(rec)

            row["disagreement"] = row["sign"] != row["reconstructed_sign"]
            row["direct_sign"] = None if new is None else quadratic._sign(new - base)
            row["repeat_sign_change"] = (
                new is not None and row["direct_sign"] != row["sign"]
            )

            yield row


def _penalties(
    index: Record, origin: str, data: Record, reduced: Record
) -> Iterator[Record]:
    """Measure the penalty error against the actual double-precision displacement."""

    for arm, point in data.items():
        actual = 0.5 * reduced["displacements"][arm] ** 2
        recorded = 0.5 * point["norm"] ** 2
        source = "direct" if "undamped" in point else "subtraction"

        m = point["model"]
        q = point.get("undamped", m - recorded)
        error = abs(q - (m - actual))
        limit = 1e-6 + 1e-5 * (abs(m) + actual)
        require(isfinite(error) and isfinite(limit), f"Invalid penalty for {arm}")

        row = dict(index, origin=origin, arm=arm, source=source, m=m, q=q)
        row.update(actual_penalty=actual, recorded_penalty=recorded)
        yield dict(row, absolute_error=error, limit=limit, ratio=error / limit)


def penalties(
    index: Record, primary: Record, repeat: Record, systems: dict[str, Record]
) -> Iterator[Record]:
    """Report primary, repeated and same-graph product comparisons separately by source."""

    direct = dict(repeat["models"], ctrl_U=repeat["control_model"])
    yield from _penalties(index, "P_archive", primary["models"], systems["P"])
    yield from _penalties(index, "S_live", direct, systems["S"])
    yield from _penalties(index, "P_live", repeat["P_direct"], systems["P"])


_CONTRAST = ("left", "right", "source", "delta", "abs_margin", "model_sign")
_REPLAY = ("reconstructed", "rec_sign", "abs_error", "sign_changed", "archived_delta")
_LOSS = ("disputed", "ce", "ce_sign_0", "ce_sign_1", "ce_sign_2")
_AUDIT_FIELDS = (*_CONTRAST, *_REPLAY, *_LOSS)
Endpoints = dict[str, quadratic.Pair]


def _comparisons(
    index: Record, losses: Record, endpoints: Endpoints, products: _Products
) -> Iterator[Record]:
    """Use a common graph for the shift identity, but keep the original F as well."""
    original, direct, computed, subtract = products
    draw = index["draw"]

    for i, model in enumerate(MODELS):
        for name in COMPARISONS:
            left, right = endpoints[name]
            same_graph = name in ("D", "T", "F_same_graph")

            source = f"direct_{draw}"
            if draw == "P" and not same_graph:
                inferred = model == "q" and subtract
                source = "archived_P_subtraction" if inferred else "archived_P_direct"

            selected = direct if same_graph else original
            archived = None
            if {left, right} <= original.keys() & direct.keys():
                archived = original[left][i] - original[right][i]

            delta = selected[left][i] - selected[right][i]
            estimate = computed[left][i] - computed[right][i]

            ce = losses[left] - losses[right]
            contrast = quadratic.Contrast(
                left, right, source, delta, estimate, ce, archived
            )
            audit = contrast.audit()

            yield dict(
                index, model=model, pair=name, **{k: audit[k] for k in _AUDIT_FIELDS}
            )


def replay(
    index: Record, a: Record, reduced: Record, live: Record, endpoints: Endpoints
) -> tuple[list[Record], list[Record]]:
    """Validate the model baseline, direct products and each reconstructed endpoint."""
    subtract = "undamped" not in a["models"]["base"]

    if subtract and (index["draw"] != "P" or index["cell"] != quadratic.REFERENCE):
        raise ValueError("Missing direct unpenalised model")

    original = quadratic._recorded(a["models"], reduced, subtract)
    direct = quadratic._recorded(live, reduced, False)

    require(
        original["base"] == (reduced["m0"], reduced["q0"]), "Model baselines disagree"
    )
    computed = reconstruct(reduced)

    products = _Products(original, direct, computed, subtract)
    comparisons = _comparisons(index, a["reads"][0], endpoints, products)
    return list(_values(index, products)), list(comparisons)


def _stats(rows: list[Record], key: str) -> Record:
    """Keep the worst checkpoint and the denominator for each available check."""
    sample = [r for r in rows if r.get(key) is not None]
    if not sample:
        return dict(n=0, median=None, max=None, argmax=None)

    worst = max(sample, key=lambda x: x[key])
    location = [worst["cell"], worst["seed"], worst["step"]]
    centre = median(r[key] for r in sample)

    result = dict(n=len(sample), median=centre, max=worst[key])
    return dict(result, argmax=location, arm=worst.get("arm"))


def _margins(rows: list[Record]) -> Record:
    """Compare the smallest direct margin with the reconstruction errors."""
    low = min(rows, key=lambda r: r["abs_margin"])
    result = dict(error=_stats(rows, "abs_error"), minimum=low["abs_margin"])
    result["argmin"] = [low["cell"], low["seed"], low["step"]]
    result["sign_changes"] = sum(r["sign_changed"] for r in rows)

    return dict(result, disputed=sum(r["disputed"] for r in rows))


def diagnostics(
    values: list[Record], audit: list[Record], states: list[Record], draw: str
) -> Record:
    """Summarise discrepancies separately for each draw, model and comparison."""
    rows = [r for r in states if r["draw"] == draw]
    result: Record = {}

    for label, field in (("penalty", "penalty_gap"), ("FP32_mq", "direct_penalty_gap")):
        result[label] = _stats(
            [dict(r, abs_gap=abs(r[field])) for r in rows], "abs_gap"
        )

    arms: dict[str, tuple[str, ...]] = {"original": CANDIDATES, "control": ("ctrl_U",)}
    if draw == "P":
        arms["P_recheck"] = ("full", "rest_F")
    errors = ("abs_error", "new_abs_error", "repeat_error")

    for model in MODELS:
        points = [v for v in values if v["draw"] == draw and v["model"] == model]

        for subset, chosen in arms.items():
            scored = [v for v in points if v["arm"] in chosen]
            result[f"{model}_{subset}"] = {
                name: _stats(scored, name) for name in errors
            }

        pairs = [v for v in audit if v["draw"] == draw and v["model"] == model]

        for name in COMPARISONS:
            result[f"{model}_{name}"] = _margins(
                [v for v in pairs if v["pair"] == name]
            )
    return result
