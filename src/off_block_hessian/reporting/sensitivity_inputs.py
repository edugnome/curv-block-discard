"""Read paired scalar measurements and reconcile the costs of both draws."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from off_block_hessian.analysis import directions
from off_block_hessian.analysis import sensitivity as study
from off_block_hessian.analysis.direction_pairs import label

# isort: split

from off_block_hessian.records import integrity, verification
from off_block_hessian.records.article import Record, State
from off_block_hessian.records.integrity import require, sha
from off_block_hessian.records.verification import Ledger, Trajectory


@dataclass
class _Directory:
    """Read a bounded set of scalar files from one independent measurement run."""

    root: Path
    remaining: int = 128 * 1024**2

    def path(self, name: str) -> Path:
        """Restrict measurements to direct paths below the run directory."""
        path = self.root / name
        valid = path.is_relative_to(self.root) and path.resolve() == path
        require(valid, f"Invalid input path: {name}")
        return path

    def read(self, name: str) -> bytes:
        """Read each file once for both the digest and the numerical observations."""
        path = self.path(name)
        require(path.is_file(), f"Invalid input file: {name}")
        size = path.stat().st_size
        require(size <= self.remaining, "Measurement records exceed 128 MiB")

        with path.open("rb") as stream:
            data = stream.read(size + 1)
        require(len(data) == size, f"Measurement size changed: {name}")
        self.remaining -= size
        return data

    def check_names(self, folder: str, expected: set[str]) -> None:
        """Require exactly the checkpoint names specified by the paired design."""
        found = {p.name for p in self.path(folder).glob("*.json")}
        require(found == expected, f"Unexpected measurements in {folder}")


def _measurements(source: _Directory, ledger: Ledger) -> tuple[study.Draws, study.Draws]:
    """Verify the original bytes before parsing the losses and signed systems."""
    expected = {label(*key) + ".json" for key in study.KEYS}
    draws: study.Draws = {d: {} for d in study.DRAWS}
    systems: study.Draws = {d: {} for d in study.DRAWS}

    for draw in study.DRAWS:
        source.check_names(f"data/{draw}", expected)
        source.check_names(f"reduced/{draw}", expected)

        for key in study.KEYS:
            name = label(*key) + ".json"
            data = source.read(f"data/{draw}/{name}")
            small = source.read(f"reduced/{draw}/{name}")
            ledger.check_system(key, draw, data, small)

            draws[draw][key] = json.loads(data)
            system = json.loads(small)
            matched = system.get("key", list(key)) == list(key)
            require(matched, f"Incorrect system at {key}")
            systems[draw][key] = system

    return draws, systems


def _proposal(source: _Directory, prefix: str, state: Record) -> str:
    """Compare both phase records with the joint observation and hash the A file."""
    a = source.read(f"{prefix}-A.json")
    b = source.read(f"{prefix}-B.json")

    for phase, raw in (("A", a), ("B", b)):
        row = verification.checked_phase(json.loads(raw), f"{prefix}-{phase}")
        require(row == state[phase.lower()], f"Inconsistent phase {phase} at {prefix}")
    return sha(a)


def _local_records(root: Path) -> tuple[study.Draws, study.Draws, Ledger]:
    """Check every local trajectory against its registration and completion report."""
    source = _Directory(root)
    inputs = source.read("manifest/inputs.json")
    freeze = source.read("manifest/freeze.json")
    ledger = Ledger.register(inputs, freeze, source.read("qc/verified.json"))

    draws, systems = _measurements(source, ledger)
    phases = ("A", "ready", "B")
    names = {f"{t}-{phase}.json" for t in directions.STEPS for phase in phases}
    names.update(("A.json", "trajectory.json"))

    for cell, seed in dict.fromkeys(key[:2] for key in study.KEYS):
        job = f"jobs/{cell}/{seed}"
        source.check_names(job, names)

        lock = source.read(f"{job}/A.json")
        complete = json.loads(source.read(f"{job}/trajectory.json"))
        run = Trajectory.checked(json.loads(lock), complete, sha(lock))

        for step in directions.STEPS:
            key = cell, seed, step
            proposal = _proposal(source, f"{job}/{step}", draws["S"][key])
            marker = json.loads(source.read(f"{job}/{step}-ready.json"))
            ledger.check_pair(key, draws, run, marker, proposal)

    return draws, systems, ledger


def _parity(primary: Record, repeat: Record, entry: Record) -> list[float]:
    """Check shared endpoint errors and the recorded evaluation order on each batch."""
    errors = []

    for record in (primary, repeat):
        require(
            tuple(record["b"]["reads"]) == directions.BATCHES[1:],
            "Different transfer batch order",
        )

    for batch in directions.BATCHES:
        p, s = (verification._readings(r, batch) for r in (primary, repeat))
        require(tuple(p) == tuple(s) == study.ARMS, "Changed evaluation sequence")

        for name in ("theta", "base"):
            error = abs(p[name] - s[name])

            require(
                error == entry["parity"][batch][name] <= 1e-4, "Different shared losses"
            )
            errors.append(error)
    return errors


def _products(a: Record, key: State) -> list[float]:
    """Account for the extra direct products and the single reverse-order reading."""
    expected = {"ctrl_U", "full", "rest_F"}
    require(set(a["P_direct"]) == expected, "Incorrect primary model re-evaluation")

    times = a["extra_seconds"]
    require(
        set(times) == {"S_ctrl_U", *("P_" + k for k in expected)},
        "Missing product time",
    )

    require(len(times) == a["geometry"]["hvp"]["extra"], "Incorrect product count")
    require(all(isfinite(t) and t >= 0 for t in times.values()), "Invalid product time")

    repeat = a["repeat"]
    require(
        (repeat is not None) == (key == study.KEYS[0]),
        "Unexpected or missing reverse reading",
    )

    if repeat is not None:
        losses = repeat["losses"]
        require(
            tuple(losses) == study.ARMS[::-1], "Unexpected reverse reading sequence"
        )

        spread = max(abs(losses[k] - a["reads"][0][k]) for k in losses)
        require(spread == repeat["spread"] <= 1e-5, "Inconsistent reverse reading")
    return list(times.values())


def _roster(draws: study.Draws, counts: Record) -> None:
    """Match every phase to its checkpoint and reconcile the non-QC denominators."""
    for states in draws.values():
        for key, record in states.items():
            require(record.get("key") == list(key), f"Incorrect state at {key}")

            for phase in (record["a"], record["b"]):
                require(
                    (phase["seed"], phase["step"]) == key[1:],
                    f"Incorrect phase at {key}",
                )

    pairs = len(study.KEYS)
    batches = pairs * len(directions.BATCHES)
    expected = dict(pairs=pairs, physical_batches=batches)
    expected["CE"] = batches * len(study.DRAWS) * len(study.ARMS)
    expected["decisions"] = pairs * len(study.DRAWS) * len(directions.GATED)

    require(counts == expected, "Incorrect trial or decision counts")


def _accounting(draws: study.Draws, ledger: Ledger) -> Record:
    """Check chronology across trajectories and reconcile costs with the final log."""
    last, final = ledger.frozen_at, ledger.report
    errors: list[float] = []
    times: list[float] = []
    peak = size = 0

    for key, entry in ledger.final.items():
        p, s = draws["P"][key], draws["S"][key]
        a, b = s["a"], s["b"]
        require(a["key"] == b["key"] == entry["key"], f"Incorrect phase at {key}")
        require(last <= a["utc"], f"Out-of-order construction at {key}")

        last = b["utc"] if key[-1] == directions.STEPS[-1] else a["utc"]
        errors.extend(_parity(p, s, entry))
        times.extend(_products(a, key))
        size += a["factors"]["bytes"]

        costs = (a["cost"], ledger.costs[key], b["cost"])
        peak = max(peak, *(c["peak_cuda_allocated"] for c in costs))

    require(
        size == final["private_bytes"], "Inconsistent total size of correction factors"
    )

    n = len(study.KEYS)
    report: Record = dict(
        A_commits=n, B_commits=n, trajectory_locks=n // len(directions.STEPS)
    )

    report.update(theta_base_checks=len(errors), max_shared_loss_error=max(errors))
    report.update(
        first_A_commit=draws["S"][study.KEYS[0]]["a"]["utc"], last_B_commit=last
    )

    report.update(
        extra_HVP=len(times), extra_HVP_seconds=sum(times), QC_CE=len(study.ARMS)
    )
    return dict(report, private_bytes=size, peak_bytes=peak)


def read(root: Path) -> tuple[study.Draws, study.Draws, Record]:
    """Load complete matched measurements, signed systems and checked costs."""
    root = root.resolve()

    if (root / "data/SHA256SUMS").exists() or (root / "data/directions").exists():
        integrity.verify_inputs(root)

        draws, systems, ledger = verification.published(root)
        verification._trials(root, draws["P"], draws["S"])
    else:
        draws, systems, ledger = _local_records(root)

    _roster(draws, ledger.report["counts"])
    return draws, systems, _accounting(draws, ledger)
