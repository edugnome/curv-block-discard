"""Reconcile trial losses, acceptance decisions and checkpoint identifiers."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field

# isort: split

from io import StringIO
from math import isfinite
from pathlib import Path

from off_block_hessian.analysis import direction_matrix as matrix
from off_block_hessian.analysis import direction_pairs as pairs
from off_block_hessian.analysis import directions as trial
from off_block_hessian.analysis import sensitivity as study

from . import article
from .article import Record, State, States
from .integrity import digest, require, sha, verify_inputs


def checked_phase(box: Record, name: str) -> Record:
    """Verify the canonical digest of a construction, readback or transfer record."""
    row = box["record"]
    require(digest(row) == box["sha256"], f"Phase checksum differs: {name}")
    return row


@dataclass(frozen=True)
class Trajectory:
    """Construction and transfer receipts for all checkpoints of one run."""

    lock: Record
    complete: Record
    token: str

    @classmethod
    def checked(cls, box: Record, complete: Record, token: str) -> Trajectory:
        """Bind the ordered construction list to the completed trajectory."""
        lock = checked_phase(box, "trajectory lock")
        require(token == complete["A"], "Changed trajectory lock")
        require(complete["complete"], "Incomplete trajectory")

        n = len(trial.STEPS)
        full = len(lock["files"]) == len(complete["entries"]) == n
        require(full, "Incorrect run length")
        return cls(lock, complete, token)

    def check(
        self, key: State, s: Record, final: Record, marker: Record, proposal: str
    ) -> Record:
        """Verify the construction barrier and return the cost of readback."""
        index = trial.STEPS.index(key[2])
        expected = self.lock["files"][index]

        a, b = s["a"], s["b"]
        ready = checked_phase(marker, f"readback at {key}")
        require(expected["step"] == key[2], f"Unexpected step at {key}")
        require(ready["A"] == proposal == expected["A"], f"Proposal changed at {key}")

        require(
            ready["small"] == final["reduced"] == expected["small"],
            f"Reduced system changed at {key}",
        )

        require(
            expected["factors"] == a["factors"]["sha256"] == b["factors_sha256"],
            f"Correction changed at {key}",
        )

        require(self.token == b["frozen_a_sha256"], f"Run changed at {key}")
        require(self.complete["entries"][index] == final, f"Incomplete run at {key}")
        ordered = a["utc"] <= self.lock["utc"] <= b["utc"]
        require(ordered, f"Unexpected phase order at {key}")

        require(
            self.lock["freeze"] == a["freeze"] == b["freeze"],
            f"Run configuration changed at {key}",
        )
        return ready["cost_with_readback"]


def _index(rows: list[Record]) -> States:
    """Match one manifest entry to each checkpoint in protocol order."""
    names = [pairs.label(*key) for key in study.KEYS]
    require([row["key"] for row in rows] == names, "Incorrect checkpoint set or order")
    return dict(zip(study.KEYS, rows, strict=True))


@dataclass
class Ledger:
    """Registered measurements, completion report and verified readback costs."""

    frozen_at: str
    report: Record
    initial: States
    final: States
    costs: States = field(default_factory=dict)

    @classmethod
    def register(cls, inputs: bytes, freeze: bytes, verified: bytes) -> Ledger:
        """Check the original registration bytes against the signed-off report."""
        protocol, report = json.loads(freeze), json.loads(verified)
        require(report["freeze"] == sha(freeze), "Changed paired protocol manifest")

        require(report["input_sha_unchanged"], "Recorded input identity check failed")
        require(sha(inputs) == protocol["inputs_sha256"], "Changed inputs")
        first = _index(json.loads(inputs)["records"])
        return cls(protocol["utc"], report, first, _index(report["records"]))

    def check_system(self, key: State, draw: str, data: bytes, reduced: bytes) -> None:
        """Bind the observed losses and reduced system to their respective receipts."""
        if draw == "P":
            row, fields = self.initial[key], ("primary_sha", "reduced_sha")
        else:
            row, fields = self.final[key], ("data", "reduced")

        expected, small = (row[k] for k in fields)
        require(sha(data) == expected, f"Incorrect trial digest: {draw}, {key}")
        require(sha(reduced) == small, f"Incorrect reduced system: {draw}, {key}")

    def check_pair(
        self, key: State, draws: study.Draws, run: Trajectory, ready: Record, a_sha: str
    ) -> None:
        """Match the two draws to the preflight measurements and frozen protocol."""
        p, s = draws["P"][key], draws["S"][key]
        _check_inputs(key, p, s, self.initial[key])

        require(s["a"]["freeze"] == self.report["freeze"], f"Incorrect protocol: {key}")
        self.costs[key] = run.check(key, s, self.final[key], ready, a_sha)


def _check_inputs(key: State, p: Record, s: Record, initial: Record) -> None:
    """Verify input identity while allowing both random streams to change."""
    require(
        initial["measurements"] == digest([p["a"], p["b"]]), f"Changed input: {key}"
    )

    require(
        p["b"]["batches"] == s["b"]["batches"], f"Different transfer batches: {key}"
    )

    for rec, offset in ((p, 100003), (s, 300003)):
        seed = key[1] + offset
        streams = dict(coupling=seed, basis=seed + 100000)

        require(
            rec["a"]["geometry"]["seeds"] == streams,
            f"Incorrect random streams at {key}",
        )

        for stage in ("a", "b"):
            record = rec[stage]

            require(
                record["capture_sha256"] == initial["capture"],
                f"Different weights: {key}",
            )
            require(record["state_and_rng_unchanged"], f"State changed at {key}")


def _proposal(key: State, p: Record, s: Record, entry: Record) -> str:
    """Reconcile both draws with the original phase digests and recover the A receipt."""
    for name in ("A", "B"):
        original = sha(article.record_bytes(p[name.lower()]))
        require(original == entry["P_" + name], f"Changed primary phase {name}: {key}")

        observed = digest(s[name.lower()])
        require(observed == entry[name], f"Inconsistent phase {name} at {key}")

    box = dict(sha256=entry["A"], record=s["a"])
    return sha(article.record_bytes(box))


def _trajectories(root: Path, ledger: Ledger, draws: study.Draws) -> None:
    """Check each published trajectory exactly once, including all its checkpoints."""
    rows = article.json_rows(root, "directions/paired/trajectories.jsonl")
    runs = {(row["cell"], row["seed"]): row for row in rows}
    expected = {(cell, seed) for cell, seed, _ in study.KEYS}

    require(len(runs) == len(rows), "Repeated trajectory")
    require(runs.keys() == expected, "Incorrect trajectory set")
    for (cell, seed), row in runs.items():
        token = sha(article.record_bytes(row["lock"]))
        run = Trajectory.checked(row["lock"], row["complete"], token)

        steps = row["steps"]
        require(set(steps) == set(map(str, trial.STEPS)), "Incorrect trajectory steps")
        for step in trial.STEPS:
            key = cell, seed, step
            entry = steps[str(step)]

            proposal = _proposal(key, draws["P"][key], draws["S"][key], entry)
            ledger.check_pair(key, draws, run, entry["ready"], proposal)


def published(root: Path) -> tuple[study.Draws, study.Draws, Ledger]:
    """Read and verify both published draws, their signed systems and trajectories."""
    files = ("inputs.json", "freeze.json", "verified.json")
    manifests = (article.read_data(root, f"directions/paired/{name}") for name in files)
    ledger = Ledger.register(*manifests)

    draws = {d: article.paired_states(root, d) for d in study.DRAWS}
    systems = {d: article.paired_states(root, d, reduced=True) for d in study.DRAWS}

    for draw in study.DRAWS:
        require(
            draws[draw].keys() == systems[draw].keys() == ledger.initial.keys(),
            f"Incomplete paired study: {draw}",
        )

        for key, record in draws[draw].items():
            data = article.record_bytes(record)
            reduced = article.record_bytes(systems[draw][key])
            ledger.check_system(key, draw, data, reduced)

    _trajectories(root, ledger, draws)
    return draws, systems, ledger


def _readings(entry: Record, batch: str) -> Record:
    """Return the primary reading, keeping repeated control evaluations separate."""
    if batch == "A":
        return entry["a"]["reads"][0]
    return entry["b"]["reads"][batch][0]


def _check_loss(row: Record, state: Record, batch: str) -> None:
    """Reconstruct the applied loss after each decision made on the first batch."""
    loss = _readings(state, batch)
    key = state["key"]
    require(set(loss) == set(trial.MEASURES), f"Incomplete loss vector: {key}")

    for arm, value in loss.items():
        correct = isfinite(value) and value >= 0 and value == float(row[arm])
        require(correct, f"Invalid loss for {key} on {batch}: {arm}")

    for arm in trial.GATED:
        selected = arm if state["a"]["gates"][arm]["accepted"] else "base"
        applied = float(row[arm + "_applied"])

        require(
            applied == loss[selected], f"Incorrect fallback for {key} on {batch}: {arm}"
        )


def _trials(root: Path, primary: States, repeat: States) -> int:
    """Compare the supplementary CSV against all individual network evaluations."""
    data = article.read_data(root, "directions/trials.csv")
    states = {"P": primary, "S": repeat}
    observed: set[tuple[State, str, str]] = set()

    for row in csv.DictReader(StringIO(data.decode())):
        key = row["cell"], int(row["seed"]), int(row["step"])
        name, batch = row["draw"], row["batch"]
        index = key, name, batch

        require(batch in trial.BATCHES, f"Unexpected evaluation batch: {index}")
        require(index not in observed, f"Repeated evaluation: {index}")
        observed.add(index)
        _check_loss(row, states[name][key], batch)

        if name == "P":
            p, s = (_readings(x[key], batch) for x in states.values())
            for arm in ("theta", "base"):
                require(abs(p[arm] - s[arm]) <= 1e-4, f"Unpaired base loss: {index}")

    n = len(primary) * len(states) * len(trial.BATCHES)
    require(len(observed) == n, f"Expected {n} evaluations, found {len(observed)}")
    return n * len(trial.MEASURES)


def verify_slope(slopes: Record, display: Record) -> None:
    """Derive both displayed signs from the measured endpoint derivatives."""
    predicted = slopes["predicted_endpoint_slope"]
    actual = slopes["endpoint_slope"]
    require(isfinite(predicted) and isfinite(actual), "Non-finite endpoint slope")

    sign = int(predicted > 0) - int(predicted < 0)
    require(sign == int(display["predicted_sign"]), "Predicted slope sign differs")
    require(str(actual > 0) == display["AD_positive"], "Endpoint slope sign differs")


def _pilot(root: Path) -> int:
    """Reconcile the early study's gradient comparisons with their display rows."""
    from ..analysis.pilot import hook_summary, refreshes

    raw = article.read_data(root, "pilot/pilot.csv")
    rows = list(csv.DictReader(StringIO(raw.decode())))
    display = {(int(x["seed"]), int(x["step"])): x for x in rows}
    require(len(display) == len(rows), "Duplicate pilot record")

    for record in article.read_study(root, "causal_pilot")["rows"]:
        key = record["seed"], record["step"]
        verify_slope(record["native"]["comparison"], display.pop(key))

    require(not display, "Unexpected pilot measurements")
    observations = article.json_rows(root, "records/pilot-checks.jsonl")
    return hook_summary(observations, refreshes(root))["losses_checked"]


def verify(root: Path) -> dict[str, int]:
    """Verify measurement files, matched checkpoints and per-batch decisions."""
    files = verify_inputs(root)
    draws, _, _ = published(root)
    p, s = draws["P"], draws["S"]

    for group in (p, s):
        for entry in group.values():
            a = entry["a"]
            for arm in trial.GATED:
                matrix.verify_decision(arm, a["models"], a["reads"][0], a["gates"][arm])

    losses = _trials(root, p, s)
    from .mass_audit import verify_mass

    recovery = verify_mass(root)
    mass = recovery["mass_readbacks"]
    decisions = (len(p) + len(s) + mass) * len(trial.GATED)

    result = dict(files=files, checkpoints=len(p), paired_losses=losses)
    result.update(recovery, pilot_controls=_pilot(root))
    result.update(mass_losses=mass * len(trial.MEASURES), decisions=decisions)
    return result
