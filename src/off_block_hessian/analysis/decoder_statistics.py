"""Match strong decoder couplings by structural role across layer indices."""

import math
from collections.abc import Sequence

from off_block_hessian.experiments.provenance import data_items, data_keys
from off_block_hessian.records.article import Record

Pair = tuple[str, float]

_WITHIN_LAYER = {
    frozenset(("attn_v", "attn_o")): "v->o",
    frozenset(("attn_q", "attn_k")): "q<->k",
    frozenset(("attn_o", "mlp")): "o->mlp",
}


def _split_block(name: str) -> tuple[int | None, str]:
    """Separate the layer index from the block name, leaving unlayered blocks intact."""
    layer, dot, block = name.partition(".")
    if dot and layer.startswith("L") and layer[1:].isdigit():
        return int(layer[1:]), block
    return None, name


def pair_role(pair: str) -> str | None:
    """Identify a within-layer or adjacent-layer role in either stored orientation."""
    left, arrow, right = pair.partition("->")
    if not arrow:
        return None

    i, first = _split_block(left)
    j, second = _split_block(right)
    if i is None or j is None:
        return None

    if i == j:
        return _WITHIN_LAYER.get(frozenset((first, second)))
    if abs(i - j) != 1:
        return None

    if i > j:
        first, second = second, first
    if (first, second) == ("mlp", "attn_q"):
        return "mlp->next.attn_q"

    return f"adjacent.{first}" if first == second else None


def top_pairs(entry: Record, k: int = 3) -> list[Pair]:
    """Rank finite mean couplings from largest to smallest, keeping ties in order."""

    pairs = [
        (key, float(values["mean"]))
        for key, values in entry["coupling"].items()
        if math.isfinite(values["mean"])
    ]

    pairs.sort(key=lambda item: -item[1])
    return pairs[:k]


def _role_counts(pairs: Sequence[Pair]) -> dict[str, int]:
    """Count recognised roles with multiplicity in descending coupling order."""
    counts: dict[str, int] = {}

    for key, _ in pairs:
        role = pair_role(key)
        if role is not None:
            counts[role] = counts.get(role, 0) + 1

    return counts


def _overlap(entry: Record, reference: dict[str, int], k: int, minimum: int) -> Record:
    """Match a pair at most once, even when a role occurs in several layers."""
    top = top_pairs(entry, k)
    counts = _role_counts(top)

    matched = {
        role: min(count, reference[role])
        for role, count in counts.items()
        if role in reference
    }

    n = sum(matched.values())
    result: Record = dict(top_pairs=top, role_counts=counts, matched_roles=matched)
    result.update(n_matched=n, J=n / k if k else math.nan)
    result["pass"] = n >= minimum
    return result


def decoder_overlap(
    toy: Record | None, llm: Record | None, *, k: int = 3, min_matched: int = 2
) -> Record:
    """Compare each decoder's top k pairs with the largest toy model's.

    The overlap J divides the number of one-to-one role matches by k. Only
    pairs with a recognised role can match. Each decoder must independently
    meet the minimum count.
    """
    toy = toy or {}
    llm = llm or {}

    missing = []
    if not data_keys(toy):
        missing.append("toy")
    if not data_keys(llm):
        missing.append("llm")

    result: Record = {"pass": False, "missing": missing, "toy_model": None}
    result.update(toy_top_pairs=[], toy_role_counts={}, llm={})
    if missing:
        return result

    largest = max(data_keys(toy), key=lambda key: toy[key]["n_params"])
    top = top_pairs(toy[largest], k)
    counts = _role_counts(top)
    result.update(toy_model=largest, toy_top_pairs=top, toy_role_counts=counts)

    comparisons = {
        name: _overlap(entry, counts, k, min_matched) for name, entry in data_items(llm)
    }

    result["llm"] = comparisons
    result["pass"] = bool(comparisons) and all(c["pass"] for c in comparisons.values())
    return result
