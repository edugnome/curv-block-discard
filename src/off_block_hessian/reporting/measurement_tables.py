"""Join primary, repeated and mass-ranked proposals by their common checkpoint."""

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from off_block_hessian.analysis.direction_matrix import _undamped, verify_decision
from off_block_hessian.records import article
from off_block_hessian.records.article import Record


def applied(key: Record, entry: Record) -> Iterator[Record]:
    """Keep the A decisions fixed when falling back to the base loss on B."""
    a = entry["a"]
    readings = {"A": a["reads"], **entry.get("b", {}).get("reads", {})}
    for batch, (loss,) in readings.items():
        row = dict(key, batch=batch)

        for arm, gate in a["gates"].items():
            row[arm] = loss[arm if gate["accepted"] else "base"]
        yield row


def acceptance(key: Record, a: Record) -> Iterator[Record]:
    """Expose the margins as well as the first failed condition for each proposal."""
    base, loss = a["models"]["base"], a["reads"][0]
    for arm, gate in a["gates"].items():
        verify_decision(arm, a["models"], loss, gate)
        point = a["models"][arm]

        row = dict(key, candidate=arm, step_norm=point["norm"], limit=2 * base["norm"])
        row.update(m=point["model"], m0=base["model"], ce=loss[arm], ce_base=loss["base"])
        row.update({name: gate[name] for name in ("ratio", "model", "loss", "accepted")})
        yield dict(row, first_failure=gate["rejected_by"])


def blocks(key: Record, geometry: Record) -> Iterator[Record]:
    """Pair scores describe all blocks, even when only three supply the basis."""
    ranks = {tuple(p): i for i, p in enumerate(geometry["selected_pairs"], 1)}
    norms = {tuple(r["pair"]): r["value"] for r in geometry.get("offdiag_sq", [])}

    for item in geometry["coupling"]:
        left, right = item["pair"]
        pair = left, right
        row = dict(key, left=left, right=right, coupling=item["value"])
        yield dict(row, squared_norm=norms.get(pair), selection_order=ranks.get(pair))


def scores(key: Record, models: Record) -> Iterator[Record]:
    """Distinguish direct unpenalised scores from older penalty subtractions."""
    for name, point in models.items():
        subtract = "undamped" not in point
        source = "penalty subtraction" if subtract else "direct"

        row = dict(key, candidate=name, step_norm=point["norm"], m=point["model"])
        yield dict(row, q=_undamped(point, subtract), q_source=source)


def geometry(key: Record, a: Record) -> Record:
    """Separate correction lengths, complete update lengths and rescaling factors."""
    c, geo = a["control"], a["geometry"]
    lengths, cov = geo["correction_norms"], geo["coverage"]

    row = dict(key, base=c["d_norm"], full=c["f_norm"], rest=c["b_norm"], ctrl_U=c["c_norm"])
    row.update(update_full=c["full_norm"], update_ctrl_U=c["ctrl_norm"])
    row["r"], row["R"] = sorted((lengths["full"], lengths["rest"]))

    row.update({k: a["scales"][k] for k in ("rest_F", "full_B", "base_scaled")})
    row.update(gram_min=c["min_eig"], gram_max=c["max_eig"])
    return dict(row, off_projected_sq=cov["numerator"], off_action_sq=cov["denominator"])


def construction(key: Record, a: Record) -> Record:
    """Locate the correction tensors and identify the two random streams."""
    stem = "_".join(str(key[k]) for k in ("cell", "seed", "step"))
    draw = key["draw"]

    row = dict(key, archive=f"{stem}.zip", member=f"corrections/{draw}.pt")
    row["factor_sha256"] = a["factors"]["sha256"]
    row["construction"] = "mass" if draw == "M" else "coupling"

    seeds = a["geometry"]["seeds"]
    row.update(coupling_seed=seeds["coupling"], basis_seed=seeds["basis"])
    return dict(row, rank=len(a["spectrum"]), batches=1 if draw == "M" else 5)


def export(root: Path, output: Path) -> None:
    """Export flat tables keyed by checkpoint and draw using only archived observations."""
    p, s = (article.paired_states(root, draw) for draw in "PS")
    m = article.mass_states(root)
    tables: dict[str, list[Record]] = defaultdict(list)

    for cell, seed, step in sorted(p):
        state = cell, seed, step
        entries = {"P": p[state], "S": s[state]}
        if state in m:
            entries["M"] = {"a": m[state]}

        for draw, entry in entries.items():
            key = dict(cell=cell, seed=seed, step=step, draw=draw)
            a = entry["a"]
            tables["constructions"].append(construction(key, a))
            tables["geometry"].append(geometry(key, a))

            tables["acceptance"].extend(acceptance(key, a))
            tables["applied-losses"].extend(applied(key, entry))
            tables["blocks"].extend(blocks(key, a["geometry"]))
            tables["model-scores"].extend(scores(key, a["models"]))

    for name, rows in tables.items():
        article.write_rows(output / f"{name}.csv", rows)
