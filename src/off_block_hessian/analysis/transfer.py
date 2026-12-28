"""Compare proposed and accepted corrections on other training minibatches."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from statistics import mean, median, quantiles

from off_block_hessian.analysis import directions
from off_block_hessian.analysis.direction_matrix import short_pair, verify_decision
from off_block_hessian.records.article import Record, State, States

EPS = directions.BAND
BATCHES = directions.BATCHES[1:]
PROPOSED = ("full", "rest")
MATCHED = {"full": ("full", "rest_F"), "rest": ("full_B", "rest")}
PROPOSALS = frozenset(directions.GATED)

Loss = dict[str, float]
Pair = tuple[str, str]


def difference(loss: Loss, pair: Pair = PROPOSED) -> float:
    """Return full minus remainder, at the proposed lengths unless matched."""
    return loss[pair[0]] - loss[pair[1]]


def winner(delta: float, tolerance: float = EPS) -> str:
    """Require a strict improvement outside the loss tolerance."""
    if not isfinite(delta) or not 0 <= tolerance < float("inf"):
        raise ValueError("Expected a finite contrast and non-negative tolerance")

    if abs(delta) <= tolerance:
        return "unresolved"
    return "full" if delta < 0 else "remainder"


def matched_winner(loss: Loss) -> str:
    """Compare directions at both lengths before applying acceptance decisions."""
    first, second = (winner(difference(loss, pair)) for pair in MATCHED.values())
    if "unresolved" in (first, second):
        return "unresolved"
    return first if first == second else "split"


def order(loss: Loss) -> str:
    """Rank the full correction against the two controls at its own length."""
    vs_rest = winner(difference(loss, MATCHED["full"]))
    vs_control = winner(loss["full"] - loss["ctrl_U"])
    if "unresolved" in (vs_rest, vs_control):
        return "unresolved"

    if vs_rest == vs_control:
        return "lowest" if vs_rest == "full" else "highest"
    return "reversed" if vs_rest == "full" else "original"


def joint(loss: Loss) -> bool:
    """Test the original gain, both matched preferences and the transverse gain."""
    transverse = loss["full"] - loss["ctrl_U"] < -EPS
    both = matched_winner(loss) == "remainder"
    return difference(loss) < -EPS and both and transverse


def applied(loss: Loss, accepted: frozenset[str]) -> tuple[float, float]:
    """Replace each rejected proposal by the base step on the same batch."""
    full, rest = (loss[name if name in accepted else "base"] for name in PROPOSED)
    return full, rest


def _read(reads: list[Loss]) -> Loss:
    """Each endpoint has one non-negative cross-entropy per minibatch."""
    (loss,) = reads
    if loss.keys() != set(directions.MEASURES):
        raise ValueError("Incomplete endpoint losses")

    if not all(isfinite(x) and x >= 0 for x in loss.values()):
        raise ValueError("Invalid cross-entropy")
    return loss


def _mean_loss(batches: list[Loss]) -> Loss:
    """Average losses before deciding which direction wins."""
    return {name: mean(b[name] for b in batches) for name in batches[0]}


@dataclass(frozen=True)
class Construction:
    """One set of proposals and the decisions made on the construction batch."""

    record: Record

    @cached_property
    def loss(self) -> Loss:
        """Read the original losses, including rejected proposals."""
        return _read(self.record["reads"])

    @cached_property
    def pair(self) -> Pair:
        """Match the two corrections at this construction's own smaller norm."""
        norms = self.record["geometry"]["correction_norms"]
        shorter = min(PROPOSED, key=norms.__getitem__)

        if self.record["scales"]["shorter"] != shorter or norms[shorter] <= 0:
            raise ValueError("Inconsistent correction lengths")
        return short_pair(self.record)

    @cached_property
    def accepted(self) -> frozenset[str]:
        """Check the recorded decisions against the three unrounded inequalities."""
        gates = self.record["gates"]
        for name in PROPOSALS:
            verify_decision(name, self.record["models"], self.loss, gates[name])

        return frozenset(name for name in PROPOSALS if gates[name]["accepted"])

    def model_gap(self, score: str = "model") -> float:
        """Subtract the model scores directly at the shorter matched length, at full precision."""
        full, rest = self.pair
        models = self.record["models"]
        gap = models[full][score] - models[rest][score]

        if not isfinite(gap):
            raise ValueError("Expected finite model scores")
        return gap

    def disagreement(self, tolerance: float = EPS, score: str = "model") -> bool:
        """Count only a model preference for full opposed by the observed loss."""
        gap = difference(self.loss, self.pair)
        return self.model_gap(score) < 0 and gap > tolerance

    @property
    def eligible(self) -> bool:
        """Both corrections at the shorter length must pass on the same batch."""
        return self.accepted.issuperset(self.pair)


@dataclass(frozen=True)
class Checkpoint:
    """A frozen construction and its evaluations on four other minibatches."""

    key: State
    a: Construction
    batches: list[Loss]

    @cached_property
    def b(self) -> Loss:
        """Weight the four evaluation batches equally."""
        return _mean_loss(self.batches)

    @property
    def applied_gap(self) -> float:
        """Compare mean losses after carrying the construction decisions over."""
        full, rest = applied(self.b, self.a.accepted)
        return full - rest

    @property
    def short_gap(self) -> float:
        """Average the four matched differences before testing their sign."""
        return mean(difference(batch, self.a.pair) for batch in self.batches)


def checkpoints(records: States) -> dict[State, Checkpoint]:
    """Index complete evaluations by configuration, run and step."""
    result = {}
    for key, record in records.items():
        a, b = record["a"], record["b"]
        reads = b["reads"]

        valid = a["qc"] == b["qc"] == "PASS"
        if (a["phase"], b["phase"]) != ("A", "B") or not valid:
            raise ValueError(f"Invalid measurement at {key}")
        if a["capture_sha256"] != b["capture_sha256"]:
            raise ValueError(f"Unmatched construction and transfer at {key}")

        if reads.keys() != set(BATCHES):
            raise ValueError(f"Incomplete transfer at {key}")

        batches = [_read(reads[name]) for name in BATCHES]
        result[key] = Checkpoint(key, Construction(a), batches)
    return result


def _select(loss: Loss, candidates: tuple[str, ...]) -> str:
    """Break near-ties in candidate order: base if eligible, then full."""
    lowest = min(loss[name] for name in candidates)
    return next(name for name in candidates if loss[name] <= lowest + EPS)


def batch_choices(
    training: Loss, batches: list[Loss], pair: Pair, accepted: frozenset[str]
) -> list[Loss]:
    """Select on one batch at a time and score on the other three only."""
    folds, _ = _choices(training, batches, pair, accepted)
    return folds


def _choices(
    training: Loss, batches: list[Loss], pair: Pair, accepted: frozenset[str]
) -> tuple[list[Loss], int]:
    """Count a fold once if the matched pair is unresolved at any selection stage."""
    if len(batches) != len(BATCHES):
        raise ValueError("Expected four evaluation minibatches")

    eligible = ("base", *(name for name in pair if name in accepted))
    construction = _select(training, pair)
    folds = []
    unresolved = 0

    for i, selection in enumerate(batches):
        evaluation = _mean_loss(batches[:i] + batches[i + 1 :])
        best = min(evaluation[name] for name in pair)
        separate = _select(selection, pair)
        chosen = _select(selection, eligible)

        fold = {
            "construction": evaluation[construction] - best,
            "full": evaluation[pair[0]] - best,
            "separate": evaluation[separate] - best,
        }

        fold["accepted_minus_base"] = evaluation[chosen] - evaluation["base"]
        folds.append(fold)
        unresolved += any(
            abs(difference(loss, pair)) <= EPS for loss in (training, selection, evaluation)
        )

    return folds, unresolved


def choice_summary(group: list[Checkpoint]) -> Record:
    """Count fold matches and compare equal-weight checkpoint means by trajectory."""
    runs = defaultdict(list)
    matches: Counter[str] = Counter()
    means = []
    unresolved = 0

    for state in group:
        a = state.a
        folds, ties = _choices(a.loss, state.batches, a.pair, a.accepted)
        unresolved += ties

        average = _mean_loss(folds)
        means.append(average)

        runs[state.key[:2]].append(average["construction"] - average["separate"])
        for name in ("construction", "full", "separate"):
            matches[name] += sum(fold[name] <= EPS for fold in folds)

    result: Record = _mean_loss(means)
    result["matches"] = dict(matches)
    result["selections"] = len(group) * len(BATCHES)
    result["selections_with_an_unresolved_pair"] = unresolved
    result["runs_improved"] = sum(mean(gaps) > 0 for gaps in runs.values())

    return result


def _beats_base(loss: Loss) -> bool:
    """Compare proposed full with K-FAC before fallback on the same images."""
    return loss["full"] - loss["base"] < -EPS


def _accepted_gain(state: Checkpoint) -> bool:
    """Require both a native gain and acceptance of all four proposals on A."""
    return difference(state.a.loss) < -EPS and state.a.accepted == PROPOSALS


def _native_counts(group: list[Checkpoint]) -> Record:
    """Distinguish wins over both comparators from wins after fallback."""
    wins = [s for s in group if difference(s.b) < -EPS]
    both = sum(_beats_base(s.b) for s in wins)
    counts = Counter(winner(s.applied_gap) for s in group)

    after = {k: counts[k] for k in ("full", "unresolved", "remainder")}
    return dict(n=len(group), wins=len(wins), both=both, applied=after)


def original_comparisons(group: list[Checkpoint]) -> Record:
    """Keep the complete cohort as well as both nested gain subsets."""
    gains = [s for s in group if difference(s.a.loss) < -EPS]
    accepted = [s for s in group if _accepted_gain(s)]
    selected = [s for s in gains if joint(s.a.loss)]
    wins = [s for s in selected if difference(s.b) < -EPS]

    counts = _native_counts(selected)
    counts["remainder"] = sum(matched_winner(s.b) == "remainder" for s in selected)
    counts["transverse"] = sum(s.b["full"] - s.b["ctrl_U"] < -EPS for s in selected)
    counts["joint"] = sum(joint(s.b) for s in selected)
    counts["rejected"] = sum(s.a.accepted.isdisjoint(PROPOSED) for s in wins)

    groups = {"all": group, "gain": gains, "accepted_gain": accepted}
    result = {name: _native_counts(rows) for name, rows in groups.items()}
    result["joint"] = counts

    result["accepted_gain"]["every_batch_below_base"] = sum(
        all(map(_beats_base, s.batches)) for s in accepted
    )
    return result


def paired_events(primary: dict[State, Checkpoint], secondary: dict[State, Checkpoint]) -> Record:
    """Retain the keys of shared transferred gains and step-specific decisions on A."""
    if primary.keys() != secondary.keys():
        raise ValueError("Unpaired checkpoints")

    def transferred(state: Checkpoint) -> bool:
        """Require a win over both original comparators on the mean of B."""
        return _accepted_gain(state) and difference(state.b) < -EPS and _beats_base(state.b)

    wins = []
    steps: Record = {}

    for key in sorted(primary):
        pair = primary[key], secondary[key]
        if all(map(transferred, pair)):
            wins.append(key)

        step = steps.setdefault(
            str(key[2]), dict(matched_remainder_accepted=[], rejected_full=[])
        )

        if all("rest_F" in s.a.accepted for s in pair):
            step["matched_remainder_accepted"].append(key)
        if all("full" not in s.a.accepted for s in pair):
            step["rejected_full"].append(key)

    return dict(accepted_gain_both=wins, by_step=steps)


def matched_comparisons(group: list[Checkpoint]) -> Record:
    """Measure switches at the shorter matched length, before acceptance."""
    gaps = [difference(s.a.loss, s.a.pair) for s in group]
    remainder = [s for s, d in zip(group, gaps, strict=True) if d > EPS]
    changes = [s for s in remainder if s.short_gap < -EPS]

    base = sum(min(s.b[x] for x in s.a.pair) - s.b["base"] > EPS for s in changes)
    observed = zip(group, gaps, strict=True)
    reverse = sum(d < -EPS and s.short_gap > EPS for s, d in observed)
    result = dict(n=len(group), remainder=len(remainder), to_full=len(changes))
    result.update(base_lower=base, to_remainder=reverse)

    eligible = [s for s in group if s.a.eligible]
    result["eligible"] = len(eligible)
    result["eligible_disagreements"] = sum(s.a.disagreement() for s in eligible)
    result["model_prefers_full"] = sum(s.a.model_gap() < 0 for s in group)
    result["full_on_B"] = sum(s.short_gap < -EPS for s in group)

    distribution = quantiles(gaps, method="inclusive") if len(gaps) > 1 else gaps * 3
    result["disagreements"] = sum(s.a.disagreement() for s in group)
    result["runs_disagreeing"] = len({s.key[:2] for s in group if s.a.disagreement()})
    medians = dict(median_A=median(gaps), median_B=median(s.short_gap for s in group))
    return dict(result, quartiles_A=distribution, **medians)


def transitions(group: list[Checkpoint]) -> Record:
    """Tabulate both-length preferences, retaining splits and unresolved comparisons."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    by_decision: dict[str, Counter[str]] = defaultdict(Counter)
    individual: Counter[int] = Counter()
    runs = set()

    for state in group:
        a = matched_winner(state.a.loss)
        b = matched_winner(state.b)
        counts[a][b] += 1

        if a == "remainder":
            accepted = state.a.accepted == PROPOSALS
            by_decision["accepted" if accepted else "rejected"][b] += 1

        if (a, b) == ("remainder", "full"):
            runs.add(state.key[:2])
            n = sum(matched_winner(batch) == "full" for batch in state.batches)
            individual[n] += 1

    result: Record = dict(counts=dict(counts), runs_switched=len(runs))
    result["remainder_on_A"] = dict(by_decision)
    result["individual_wins"] = individual
    return result


def paired_orders(primary: list[Checkpoint], secondary: list[Checkpoint]) -> Record:
    """Select checkpoints where both constructions have the original ordering on A."""
    ranks: Counter[Pair] = Counter()
    below_base: Counter[Pair] = Counter()
    individual: Counter[int] = Counter()
    robust = control = 0

    for p, s in zip(primary, secondary, strict=True):
        if p.key != s.key:
            raise ValueError("Unpaired checkpoints")
        if order(p.a.loss) != "original" or order(s.a.loss) != "original":
            continue

        rank = order(p.b), order(s.b)
        ranks[rank] += 1
        below_base[rank] += all(x.b["full"] - x.b["base"] < -EPS for x in (p, s))
        batches = p.batches + s.batches
        control += all(b["ctrl_U"] - b["rest_F"] < -EPS for b in batches)

        if rank == ("reversed", "reversed"):
            pairs = zip(p.batches, s.batches, strict=True)
            n = sum(order(x) == order(y) == "reversed" for x, y in pairs)
            individual[n] += 1
            robust += all(_stable_reversal(x.batches) for x in (p, s))

    rows = [
        dict(P=rank[0], S=rank[1], n=n, below_base=below_base[rank])
        for rank, n in ranks.items()
    ]
    return dict(ranks=rows, individual=individual, stable=robust, control_lower=control)


def _stable_reversal(batches: list[Loss]) -> bool:
    """Omit each evaluation batch in turn and check the remaining mean order."""
    return all(
        order(_mean_loss(batches[:i] + batches[i + 1 :])) == "reversed"
        for i in range(len(batches))
    )


def _sign_changes(group: list[Checkpoint]) -> Record:
    """Check where the isolated component hurts but adding it to the remainder helps."""

    def changed(loss: Loss) -> bool:
        """Apply the same strict tolerance to both contrasts."""
        return loss["off"] - loss["base"] > EPS and difference(loss) < -EPS

    selected = [s for s in group if changed(s.a.loss)]
    same = [s for s in selected if changed(s.b)]
    on_b = sum(changed(s.b) for s in group)
    result = dict(on_A=len(selected), on_B=on_b, both=len(same))
    result["every_batch"] = sum(all(map(changed, s.batches)) for s in selected)

    result["rest_both_A"] = sum(matched_winner(s.a.loss) == "remainder" for s in same)
    result["full_both_B"] = sum(matched_winner(s.b) == "full" for s in same)
    result["below_control"] = sum(s.b["full"] - s.b["ctrl_U"] < -EPS for s in same)
    result["below_base"] = sum(s.b["full"] - s.b["base"] < -EPS for s in same)
    return result


def _step_summary(group: list[Checkpoint]) -> Record:
    """Stratify proposed wins on B by the original result and the decisions on A."""
    gains = [s for s in group if difference(s.a.loss) < -EPS]
    wins = [s for s in group if difference(s.b) < -EPS]
    rejected = [s for s in group if "full" not in s.a.accepted]
    accepted = [s for s in group if "rest_F" in s.a.accepted]

    result = dict(n=len(group), gains=len(gains), wins=len(wins))
    result["retained"] = sum(difference(s.b) < -EPS for s in gains)
    result["rejected_winners"] = sum("full" not in s.a.accepted for s in wins)
    result["rejected_full"] = len(rejected)

    result["rejected_higher_A_lower_B"] = sum(
        s.a.loss["full"] - s.a.loss["base"] > EPS and s.b["full"] - s.b["base"] < -EPS
        for s in rejected
    )

    def gap(loss: Loss) -> float:
        """Compare the remainder at the full correction length with K-FAC."""
        return loss["rest_F"] - loss["base"]

    result["matched_remainder_accepted"] = len(accepted)
    result["accepted_lower_A"] = sum(gap(s.a.loss) < -EPS for s in accepted)
    result["accepted_higher_B"] = sum(gap(s.b) > EPS for s in accepted)
    result["matched_remainder_higher_B"] = sum(gap(s.b) > EPS for s in group)
    return result


def _early_comparisons(group: list[Checkpoint]) -> Record:
    """Average the two early steps within each run, then weight runs equally."""
    runs = defaultdict(list)
    for s in group:
        if s.key[2] in (20, 60):
            runs[s.key[:2]].append(s)

    cells = defaultdict(list)
    for (cell, _), states in runs.items():
        if {s.key[2] for s in states} != {20, 60}:
            raise ValueError("Incomplete early trajectory")

        a = _mean_loss([s.a.loss for s in states])
        b = _mean_loss([s.b for s in states])
        cells[cell].append((a, b))

    def reversed_order(a: Loss, b: Loss) -> bool:
        """Compare all three corrections and the unscaled base step."""
        controls = order(a) == "original" and order(b) == "reversed"
        last = a["base"] - a["ctrl_U"] > EPS
        return controls and last and b["ctrl_U"] - b["base"] > EPS

    result: Record = {}
    for cell, pairs in cells.items():
        a, b = (_mean_loss(list(values)) for values in zip(*pairs, strict=True))
        stats = dict(runs=sum(reversed_order(*pair) for pair in pairs))

        result[cell] = dict(stats, reversed=reversed_order(a, b))
        result[cell]["transverse_B"] = b["full"] - b["ctrl_U"]
        result[cell]["scaled_A"] = a["full"] - a["base_scaled"]
        result[cell]["scaled_B"] = b["full"] - b["base_scaled"]
    return result


def draw_summary(group: list[Checkpoint], extension: set[State]) -> Record:
    """Keep the matched extension distinct from comparisons on the full cohort."""
    short = [s for s in group if s.key in extension]
    steps = sorted({s.key[2] for s in group})
    stats = original_comparisons(group)
    stats["sign_changes"] = _sign_changes(group)

    stats["matched"] = {}
    stats["by_step"] = {}
    for step in steps:
        cohort = [s for s in group if s.key[2] == step]
        stats["by_step"][str(step)] = _step_summary(cohort)

        subset = [s for s in cohort if s.key in extension]
        stats["matched"][str(step)] = matched_comparisons(subset)

    stats["matched"]["All"] = matched_comparisons(short)
    stats["early"] = _early_comparisons(group)

    gaps = [applied(s.b, s.a.accepted) for s in group]
    for i, label in enumerate(("full", "remainder")):
        changes = [pair[i] - s.b["base"] for pair, s in zip(gaps, group, strict=True)]
        stats[label + "_after_minus_base"] = mean(changes)

    stats["joint_after_wins"] = []
    for s in group:
        if not joint(s.a.loss) or s.applied_gap >= -EPS:
            continue

        vs_base = applied(s.b, s.a.accepted)[0] - s.b["base"]
        outcome = dict(key=s.key, gap=s.applied_gap, vs_base=vs_base)
        stats["joint_after_wins"].append(outcome)

    stats["transitions"] = transitions(group)
    stats["choices"] = choice_summary(group)
    return stats
