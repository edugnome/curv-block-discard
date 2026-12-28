"""Relate block coupling to the directed action of the off-diagonal Hessian.

For receiver v and source w, C(v,w) = ||H_vw||_F / sqrt(a_v a_w) is symmetric,
whereas eps(v,w) = ||H_vw d_w|| / ||H_vv d_v|| generally depends on direction.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from off_block_hessian.analysis import bootstrap
from off_block_hessian.analysis import profiles_coupling as coupling
from off_block_hessian.analysis.bootstrap import N_BOOT, RNG_SEED
from off_block_hessian.records.article import Record

Measurements = tuple[np.ndarray, np.ndarray]


def cross_term_records(method: Record) -> Iterator[Record]:
    """Yield the ordered pairs of each refresh, in numeric seed order."""
    for _, payload in bootstrap.sorted_seeds(method["seeds"]):
        for record in payload["cross_term"]:
            yield record["pairs"]


def coupling_eps_records(method: Record) -> list[Measurements]:
    """Keep finite (C, eps) pairs together by refresh, omitting empty records."""
    records = []
    for pairs in cross_term_records(method):
        observations = list(coupling._ordered(pairs))

        if observations:
            c, e = zip(*observations, strict=True)
            records.append((np.asarray(c), np.asarray(e)))

    return records


def coupling_eps_by_pair(method: Record) -> dict[str, Measurements]:
    """Pool finite observations by directed pair in order of first appearance."""
    couplings: dict[str, list[float]] = {}
    epsilons: dict[str, list[float]] = {}

    for pairs in cross_term_records(method):
        for key, values in pairs.items():
            c, e = values["coupling"], values["eps"]

            if math.isfinite(c) and math.isfinite(e):
                couplings.setdefault(key, []).append(c)
                epsilons.setdefault(key, []).append(e)

    return {
        key: (np.asarray(values), np.asarray(epsilons[key]))
        for key, values in couplings.items()
    }


def coupling_field_values(method: Record) -> list[float]:
    """Pool finite couplings, even where the directed action is undefined."""

    fields = (pairs.values() for pairs in cross_term_records(method))
    values = (row["coupling"] for field in fields for row in field)
    return [float(c) for c in values if math.isfinite(c)]


def _rank_rows(x: np.ndarray) -> np.ndarray:
    """Assign tied values the average of their first and last one-based ranks."""
    n = x.shape[1]
    order = np.argsort(x, axis=1, kind="stable")
    values = np.take_along_axis(x, order, axis=1)

    start = np.ones(values.shape, dtype=bool)
    start[:, 1:] = values[:, 1:] != values[:, :-1]
    end = np.ones(values.shape, dtype=bool)
    end[:, :-1] = start[:, 1:]

    pos = np.arange(n)
    first = np.maximum.accumulate(np.where(start, pos, 0), axis=1)
    last = np.minimum.accumulate(np.where(end, pos, n - 1)[:, ::-1], axis=1)
    average = (first + last[:, ::-1]) / 2.0 + 1.0

    ranks = np.empty_like(average)
    np.put_along_axis(ranks, order, average, axis=1)
    return ranks


def _spearman_rows(c: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Correlate average ranks in each replicate; constant rows give NaN."""
    rc, re = _rank_rows(c), _rank_rows(e)
    rc -= rc.mean(axis=1, keepdims=True)
    re -= re.mean(axis=1, keepdims=True)

    numerator = (rc * re).sum(axis=1)
    denominator = np.sqrt((rc * rc).sum(axis=1) * (re * re).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, math.nan)


def _bootstrap_rho(records: list[Measurements], n_boot: int, seed: int) -> np.ndarray:
    """Use complete refreshes as the bootstrap resampling unit."""
    rng = np.random.default_rng(seed)
    count = len(records)
    rhos = np.empty(n_boot)

    if len({c.size for c, _ in records}) == 1:
        coupling_matrix = np.stack([c for c, _ in records])
        action_matrix = np.stack([e for _, e in records])

        for start, size in bootstrap.batches(n_boot):
            indices = rng.integers(0, count, size=(size, count))
            c = coupling_matrix[indices].reshape(size, -1)
            e = action_matrix[indices].reshape(size, -1)
            rhos[start : start + size] = _spearman_rows(c, e)

    else:
        # Filtering non-finite pairs can leave replicates of different lengths.
        for draw in range(n_boot):
            selected = rng.integers(0, count, size=count)

            c = np.concatenate([records[i][0] for i in selected])[None, :]
            e = np.concatenate([records[i][1] for i in selected])[None, :]
            rhos[draw] = _spearman_rows(c, e)[0]

    return rhos


def spearman_coupling_eps(
    method: Record, *, n_boot: int = N_BOOT, seed: int = RNG_SEED
) -> Record:
    """Return pooled Spearman rho, its nominal p-value and a record-bootstrap interval.

    The p-value treats pairs as independent. The percentile interval instead keeps
    all observations from a refresh together, resampling across the pooled seeds.
    """
    records = coupling_eps_records(method)
    n_pairs = sum(c.size for c, _ in records)

    result: Record = dict(rho=math.nan, p=math.nan, ci_low=math.nan, ci_high=math.nan)
    result.update(n_pairs=int(n_pairs), n_records=len(records), n_boot=n_boot)
    if n_pairs < 3:
        return result

    c = np.concatenate([c for c, _ in records])
    e = np.concatenate([e for _, e in records])
    rho, p = stats.spearmanr(c, e)
    result.update(rho=float(rho), p=float(p))

    draws = _bootstrap_rho(records, n_boot, seed)
    result["ci_low"], result["ci_high"] = bootstrap.percentile_ci(draws)
    return result


@dataclass
class _Sample:
    """Observations and coverage for one transformation within one seed."""

    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    candidates: int = 0
    records: int = 0

    def add(self, values: Iterable[coupling.Observation], candidates: int) -> None:
        """Count a refresh only if at least one observation survives filtering."""
        self.candidates += candidates
        before = len(self.x)

        for c, e in values:
            self.x.append(c)
            self.y.append(e)

        self.records += int(len(self.x) > before)

    def summary(self) -> Record:
        """Report a descriptive rank correlation across the seed's dependent refreshes."""
        n = len(self.x)
        rho = math.nan

        if n >= 3 and np.ptp(self.x) != 0 and np.ptp(self.y) != 0:
            ranks = stats.rankdata(self.x), stats.rankdata(self.y)
            rho = float(np.corrcoef(*ranks)[0, 1])

        result = dict(n_candidates=self.candidates, n_records=self.records)
        return dict(result, n_pairs=n, n_skipped=self.candidates - n, rho=rho)


def _seed_sensitivity(records: list[Record]) -> Record:
    """Count missing directions separately from non-finite or negative observations."""
    raw, symmetric, adjusted = _Sample(), _Sample(), _Sample()
    missing = 0

    for record in records:
        pairs = record["pairs"]
        unordered = {frozenset(coupling._blocks(key)) for key in pairs}
        missing += 2 * len(unordered) - len(pairs)

        raw.add(coupling._ordered(pairs), len(pairs))
        symmetric.add(coupling._symmetric(pairs), len(unordered))
        adjusted.add(coupling._adjusted(pairs), len(pairs))

    result = dict(raw=raw.summary(), symmetric=symmetric.summary())
    result["symmetric"]["n_missing_reverse"] = missing
    return dict(result, adjusted=adjusted.summary())


def coupling_sensitivity(method: Record) -> dict[str, Record]:
    """Compare three descriptive associations per seed, independently of gap closure.

    Raw ranks use finite directed pairs. The symmetric comparison uses C and
    sqrt(eps_vw eps_wv) once per complete pair, including zeros. Couplings must
    agree in both directions to relative tolerance 1e-12. For the adjusted ranks,
    remove receiver and source effects from both logs on the same positive cells
    of each refresh. Pool the residuals within a seed before ranking them.
    """
    return {
        name: _seed_sensitivity(payload["cross_term"])
        for name, payload in bootstrap.sorted_seeds(method["seeds"])
    }


def _log_actions(records: list[Record]) -> tuple[list[str], list[str], np.ndarray, int]:
    """Identify the receiver and source of each finite positive action."""
    receivers, sources, logs = [], [], []
    skipped = 0

    for record in records:
        for key, values in record["pairs"].items():
            eps = values["eps"]

            if not (math.isfinite(eps) and eps > 0.0):
                skipped += 1
                continue

            receiver, _, source = key.partition("->")
            receivers.append(receiver)
            sources.append(source)
            logs.append(math.log(eps))

    return receivers, sources, np.asarray(logs, dtype=float), skipped


def _indicator_design(rows: list[str], cols: list[str]) -> tuple[np.ndarray, int]:
    """Include all levels of each factor for the minimum-norm coefficient fit."""
    row = {name: i for i, name in enumerate(sorted(set(rows)), start=1)}
    split = 1 + len(row)
    col = {name: i for i, name in enumerate(sorted(set(cols)), start=split)}

    design = np.zeros((len(rows), split + len(col)))
    design[:, 0] = 1.0
    for i, (v, w) in enumerate(zip(rows, cols, strict=True)):
        design[i, row[v]] = design[i, col[w]] = 1.0

    return design, split


def eps_variance_decomposition(records: list[Record]) -> dict[str, float]:
    """Fit log eps(v,w) = mu + a_v + b_w + residual across all refreshes.

    The receiver term absorbs the denominator and systematic variation of the
    numerator. The residual share quantifies variation beyond the additive fit.
    On a connected grid, shifts between the intercept and either factor leave
    their effect spreads unchanged. If missing cells disconnect the grid, fitted
    values remain unique but some effect contrasts become unidentifiable.
    This fit uses log eps alone; coupling_sensitivity uses a two-log adjustment.
    """
    rows, cols, y, skipped = _log_actions(records)
    result = dict(residual_share=math.nan, additive_share=math.nan)
    result.update(row_effect_sd=math.nan, col_effect_sd=math.nan)
    result.update(n_used=len(y), n_skipped=skipped)

    ss_total = float(np.sum((y - y.mean()) ** 2)) if y.size else 0.0
    if ss_total <= 0.0:
        return result

    design, split = _indicator_design(rows, cols)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coef
    share = float(np.sum(residuals**2)) / ss_total

    result.update(residual_share=share, additive_share=1.0 - share)
    result["row_effect_sd"] = float(np.std(coef[1:split]))
    result["col_effect_sd"] = float(np.std(coef[split:]))
    return result
