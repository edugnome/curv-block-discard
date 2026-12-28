"""Test crossing measurements, integrity and uncertainty on synthetic inputs."""

import math
import unittest
from pathlib import Path
from types import ModuleType
from typing import Any


def modules():
    """Import the crossing verifier, analysis and measurement modules for the fixtures."""
    from off_block_hessian.experiments.crossing import analysis, measure, verify

    return verify, analysis, measure


def _checkpoint(seed, arch):
    """Provide checkpoint metadata for a synthetic architecture and seed."""
    path = f"synthetic/s{seed}-{arch}.pt"
    return dict(arch=arch, seed=seed, epoch=300, path=path, sha256="0" * 64)


def synthetic_manifest():
    """Build a complete protocol with synthetic checkpoint and dataset identities."""
    v, _, _ = modules()
    root = "synthetic/data"

    rows = [
        _checkpoint(seed, arch)
        for seed in (42, 43, 44)
        for arch in ("resnet18", "plain_resnet18")
    ]

    m = v.manifest_contract(root, rows)
    m["source_hashes"] = v.scientific_source_hashes()
    m["data_hashes"] = {
        f"{root}/cifar-100-python/{name}": "0" * 64 for name in ("test", "meta")
    }

    m["packages"] = dict.fromkeys(("torch", "torchvision", "numpy"), "synthetic")
    m["provenance_limits"] = "synthetic test only"
    return m


def components(scale=1.0, layer=False):
    """Return squared norms for a small synthetic partition."""
    d = [scale * (0.7 if layer else 1.0), scale * 2.0]
    return {"diag_sq": d, "full_sq": scale * (8.0 if layer else 6.0)}


def _synthetic_pair(i):
    """Vary the stage and layer components on different replicate cycles."""
    stage = {"diag_sq": [1 + i / 70, 2 + (i % 3) / 20], "full_sq": 6 + (i % 7) / 13}
    layer = {"diag_sq": [0.9 + i / 50, 2.1 + (i % 7) / 30], "full_sq": 9 + (i % 5) / 4}
    return {"replicate": i, "stage": stage, "layer": layer}


def synthetic_cells(v):
    """Provide complete paired draws with variation across replicates."""
    cells = []
    for cell in v.roster():
        pairs = [_synthetic_pair(i) for i in range(30)]
        cells.append({"id": cell["id"], "status": "complete", "pairs": pairs})

    return cells


class _CrossingTests(unittest.TestCase):
    """Share the immutable measurement protocol within each group of tests."""

    v: ModuleType
    a: ModuleType
    m: ModuleType
    manifest: dict[str, Any]

    @classmethod
    def setUpClass(cls):
        """Load the crossing helpers and build a synthetic protocol."""
        cls.v, cls.a, cls.m = modules()
        cls.manifest = synthetic_manifest()

    def temporary_root(self):
        """Isolate each set of records and remove it after the test."""
        import tempfile

        return Path(self.enterContext(tempfile.TemporaryDirectory()))


class ManifestTests(_CrossingTests):
    """Check manifest identities and the explicit measurement guard."""

    def _copy_manifest(self):
        """Keep mutations local to one validation attempt."""
        import copy

        return copy.deepcopy(self.manifest)

    def test_streams_are_unique_and_cover_every_partition(self):
        """Assign a distinct stream to each cell, replicate and partition."""
        plan = self.v.validate_manifest(self.manifest)
        streams = plan["streams"]
        self.assertEqual(len({stream["seed"] for stream in streams}), len(streams))
        self.assertEqual(len({stream["id"] for stream in streams}), len(streams))

        expected = []
        for cell in plan["cells"]:
            for replicate in range(plan["replicates"]):
                expected.append((cell["id"], replicate, "stage"))
                expected.append((cell["id"], replicate, "layer"))

        actual = [(s["cell"], s["replicate"], s["partition"]) for s in streams]
        self.assertEqual(actual, expected)
        self.assertEqual(len(streams), len(set(actual)))

    def test_reject_incomplete_source_ledger(self):
        """Reject a manifest with a missing source digest."""
        plan = self._copy_manifest()
        ledger = plan["source_hashes"]
        del ledger[next(iter(ledger))]

        with self.assertRaises(ValueError):
            self.v.validate_manifest(plan)

    def test_reject_stream_mutation(self):
        """Reject a changed stream identifier or seed."""
        for key, value in (("seed", 7), ("id", "other")):
            m = self._copy_manifest()
            m["streams"][0][key] = value

            with self.assertRaises(ValueError):
                self.v.validate_manifest(m)

    def test_reject_cohort_and_budget_mutation(self):
        """Reject an altered cohort or measurement budget."""

        changes = {
            "replicates": self.manifest["replicates"] - 1,
            "probes": self.manifest["probes"] + 1,
            "cells": self.manifest["cells"][1:],
        }

        for key, value in changes.items():
            m = self._copy_manifest()
            m[key] = value
            with self.assertRaises(ValueError):
                self.v.validate_manifest(m)

    def test_input_disjoint_ordered_and_no_download(self):
        """Require disjoint fixed test inputs and disable downloads."""
        m = self._copy_manifest()
        m["batches"][1]["indices"][0] = m["batches"][0]["indices"][0]
        with self.assertRaises(ValueError):
            self.v.validate_manifest(m)

        for key in ("train", "download"):
            m = self._copy_manifest()
            m["dataset"][key] = True
            with self.assertRaises(ValueError):
                self.v.validate_manifest(m)

    def test_hash_and_missing_file(self):
        """Detect changed bytes and missing inputs."""
        import hashlib

        path = self.temporary_root() / "source"
        path.write_bytes(b"one")
        ledger = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
        self.assertFalse(self.v.check_hashes(ledger))

        path.write_bytes(b"two")
        self.assertTrue(self.v.check_hashes(ledger))
        path.unlink()
        self.assertTrue(self.v.check_hashes(ledger))

    def test_launch_requires_consent_and_one_gpu(self):
        """Reject an unacknowledged or ambiguous GPU launch."""
        with self.assertRaises(ValueError):
            self.m.launch_guard(False, "0")

        for device in (None, "", "0,1"):
            with self.assertRaises(ValueError):
                self.m.launch_guard(True, device)

    def test_batch_uses_test_split_without_download(self):
        """Load the declared indices from the local test split."""
        from types import SimpleNamespace

        import torch

        calls = []

        class Dataset:
            """Supply indexed CPU tensors in place of CIFAR-100 files."""

            def __init__(self, root, *, train, download, transform):
                """Record the requested split and download policy."""
                calls.append((root, train, download))

            def __getitem__(self, index):
                """Return an image and its requested index as the target."""
                return torch.zeros(3, 32, 32), index

        vision = SimpleNamespace(datasets=SimpleNamespace(CIFAR100=Dataset))
        cell = self.v.roster()[0]
        x, y, indices = self.m.make_test_batch(self.manifest, cell, torch, vision)

        self.assertEqual(calls, [(str(Path(self.manifest["dataset"]["root"]).resolve()), False, False)])
        self.assertEqual(indices, self.manifest["batches"][0]["indices"])
        self.assertEqual(list(x.shape), [len(indices), 3, 32, 32])
        self.assertEqual(y.tolist(), indices)


class ScalarTests(_CrossingTests):
    """Check scalar metrics, paired resampling and uncertainty domains."""

    def test_pool_before_nonlinearity(self):
        """Compute profile statistics after pooling squared norms."""
        x = [
            {"diag_sq": [1.0, 9.0], "full_sq": 4.0},
            {"diag_sq": [9.0, 1.0], "full_sq": 16.0},
        ]

        p = self.a.pool(x)
        self.assertAlmostEqual(p["S"], 2.0)
        self.assertNotAlmostEqual(p["S"], (4.0 + 1.0) / 2)
        self.assertAlmostEqual(p["Phi"], 0.0)
        self.assertAlmostEqual(p["Phi_sep"], 0.5)

    def test_no_clipping(self):
        """Keep negative noisy estimates of discarded mass."""
        pooled = self.a.pool([{"diag_sq": [4.0, 9.0], "full_sq": 2.0}])
        self.assertLess(pooled["Phi"], 0)
        self.assertGreater(pooled["S"], 1)

    def test_domains(self):
        """Reject squared components outside the metric domain."""
        bad_diagonals = ([1.0, -1.0], [math.nan, 1.0], [0.0, 1.0])
        for diagonal in bad_diagonals:
            with self.assertRaises(ValueError):
                self.a.pool([{"diag_sq": diagonal, "full_sq": 3.0}])

        for full in (0.0, math.inf):
            with self.assertRaises(ValueError):
                self.a.pool([{"diag_sq": [1.0, 1.0], "full_sq": full}])

    def test_reconstruction_and_order(self):
        """Recover squared norms and reject invalid Phi or reordered blocks."""
        norms = {"a": 2.0, "b": 3.0}
        p = self.m.reconstruct({"phi": -0.5, "diag_frob": norms}, list(norms))
        self.assertEqual(p["diag_sq"], [4.0, 9.0])
        self.assertAlmostEqual(p["full_sq"], 13 / 1.5)

        for phi in (1.0, math.nan, 1.01):
            with self.assertRaises(ValueError):
                self.m.reconstruct({"phi": phi, "diag_frob": norms}, list(norms))

        with self.assertRaises(ValueError):
            self.m.reconstruct({"phi": 0.1, "diag_frob": norms}, list(reversed(norms)))

    def test_partition_coverage_and_overlap(self):
        """Reject a partition with overlapping or missing parameters."""

        class Parameter:
            """Represent one trainable scalar in a partition."""

            requires_grad = True

            def numel(self):
                """Report the parameter size."""
                return 1

        p, q = Parameter(), Parameter()
        expected = [
            {"name": "a", "size": 1, "parameters": ["p"]},
            {"name": "b", "size": 1, "parameters": ["q"]},
        ]

        named = {"p": p, "q": q}
        valid = self.m.partition_contract({"a": [p], "b": [q]}, named, expected)
        self.assertEqual(valid, expected)

        for groups in ({"a": [p], "b": [p]}, {"a": [p], "b": []}):
            with self.assertRaises(ValueError):
                self.m.partition_contract(groups, named, expected)

    def test_linear_quantiles_and_ddof(self):
        """Use linear interpolation and the sample variance denominator."""
        self.assertAlmostEqual(self.a.quantile([0.0, 10.0], 0.025), 0.25)
        self.assertAlmostEqual(self.a.quantile([0.0, 10.0], 0.95), 9.5)
        self.assertAlmostEqual(self.a.sample_sd([1.0, 3.0]), math.sqrt(2))

    def test_joint_resampling_and_independent_cells(self):
        """Share bootstrap indices within stage–layer pairs and draw independently across cells."""
        import numpy as np

        rng = np.random.default_rng(19)
        indices = self.a.resample_indices(rng, 2, 100)
        self.assertFalse(np.array_equal(indices[0], indices[1]))

        stage = [
            _synthetic_pair(i)["stage"] for i in range(self.manifest["replicates"])
        ]

        layer = []
        for observation in stage:
            diagonal = [2 * x for x in observation["diag_sq"]]
            layer.append({"diag_sq": diagonal, "full_sq": 2 * observation["full_sq"]})

        b = self.a.bootstrap_cell(stage, layer, indices[0])
        self.assertGreater(np.ptp(b["stage"][:, 0]), 0)
        self.assertTrue(np.allclose(b["stage"][:, 0], b["layer"][:, 0]))
        self.assertTrue(np.allclose(b["delta"], 0))

    def test_invalid_bootstrap_draw_is_not_dropped(self):
        """Fail a bootstrap that produces a non-regular draw."""
        import numpy as np

        n = self.manifest["replicates"]
        stage = [{"diag_sq": [0.0, 1.0], "full_sq": 3.0} for _ in range(n - 1)]
        stage.append({"diag_sq": [1.0, 1.0], "full_sq": 3.0})
        self.a.pool(stage)  # Only the resampled draw has a zero diagonal component.

        indices = np.zeros((2, n), dtype=int)
        with self.assertRaises(ValueError):
            self.a.bootstrap_cell(stage, stage, indices)

    def test_fixed_centered_max_screen(self):
        """Compare the simultaneous critical value with a direct calculation."""
        import numpy as np

        observed = np.arange(self.v.STATISTICS["family_size"], dtype=float)
        boot = np.array([observed - 1, observed, observed + 2, observed + 3])
        screen = self.a.max_screen(observed, boot)

        sd = boot.std(axis=0, ddof=1)
        maxima = np.max(np.abs(boot - observed) / sd, axis=1)
        expected = np.quantile(maxima, self.v.STATISTICS["screen_level"])
        self.assertAlmostEqual(screen["critical_value"], expected)
        self.assertEqual(len(screen["intervals"]), len(observed))

        with self.assertRaises(ValueError):
            self.a.max_screen(observed[:-1], boot[:, :-1])

    def test_crossing_requires_opposite_exclusions(self):
        """Distinguish both crossing directions from touching or overlapping one."""
        above, below = [1.01, 1.1], [0.7, 0.99]
        forward = self.a.classify(above, below)
        reverse = self.a.classify(below, above)
        unresolved = self.a.classify(above, [0.7, 1.01])

        self.assertNotEqual(forward, reverse)
        self.assertNotIn(unresolved, (forward, reverse))
        self.assertEqual(self.a.classify([1.0, 1.2], below), unresolved)
        self.assertEqual(self.a.classify(above, [0.7, 1.0]), unresolved)
        self.assertEqual(self.a.classify(above, above), unresolved)

    def test_jackknife_diagnostic(self):
        """Compare the diagnostics with explicit leave-one-out calculations."""
        x = [{"diag_sq": [1.0, 1.0], "full_sq": f} for f in (2.0, 3.0, 4.0)]
        j = self.a.jackknife(x)
        loo = [self.a.pool(x[:i] + x[i + 1 :])["S"] for i in range(3)]
        mean = sum(loo) / 3

        self.assertAlmostEqual(j["S"]["bias"], 2 * (mean - self.a.pool(x)["S"]))
        self.assertAlmostEqual(
            j["S"]["se"], math.sqrt(2 / 3 * sum((z - mean) ** 2 for z in loo))
        )

    def test_full_bootstrap_fixed_family_and_reproducible(self):
        """Produce reproducible simultaneous intervals for complete synthetic cells."""
        cells = synthetic_cells(self.v)
        result = self.a.analyze(cells)
        repeat = self.a.analyze(cells)

        self.assertTrue(result["complete"])
        self.assertEqual(result["family"]["intervals"], repeat["family"]["intervals"])
        self.assertEqual([r["id"] for r in result["cells"]], [c["id"] for c in cells])

        for cell, other in zip(result["cells"], repeat["cells"], strict=True):
            self.assertEqual(cell["partitions"], other["partitions"])
            self.assertEqual(cell["DeltaS"], other["DeltaS"])
            self.assertEqual(cell["screen_95"], other["screen_95"])

    def test_missing_invalid_and_zero_sd_invalidate_whole_family(self):
        """Omit simultaneous intervals when any family member is invalid."""
        for case in ("missing", "negative", "zero_diagonal", "constant"):
            cells = synthetic_cells(self.v)
            pairs = cells[0]["pairs"]

            if case == "missing":
                pairs.pop()
            elif case == "negative":
                pairs[0]["stage"]["full_sq"] = -1

            if case == "zero_diagonal":
                for pair in pairs:
                    pair["stage"]["diag_sq"] = [0.0, 1.0]

            if case == "constant":
                for pair in pairs:
                    pair.update(stage=components(), layer=components(layer=True))

            result = self.a.analyze(cells)
            ids = [row["id"] for row in result["cells"]]
            self.assertEqual(ids, [c["id"] for c in cells])
            self.assertTrue(result["family"]["reasons"])
            self.assertIsNone(result["family"]["critical_value"])

            self.assertFalse(any("screen_95" in row for row in result["cells"]))


def _synthetic_inputs(targets):
    """Hash the ordered labels independently of the verifier's binary encoder."""
    import hashlib

    image = dict(name="X", shape=[32, 3, 32, 32], dtype="torch.float32", kind="input")
    image["sha256"] = "b" * 64
    labels = dict(name="y", shape=[len(targets)], dtype="torch.int64", kind="target")
    raw = b"".join(v.to_bytes(8, "little", signed=True) for v in targets)
    labels["sha256"] = hashlib.sha256(raw).hexdigest()

    return [image, labels]


def _runtime_flags():
    """Return deterministic single-precision CUDA settings as fixture metadata."""
    flags = dict(deterministic_algorithms=True, cudnn_deterministic=True)
    flags.update(cudnn_benchmark=False, matmul_tf32=False, cudnn_tf32=False)
    return {**flags, "autocast": False, "floating_dtype": "torch.float32"}


def _overwrite(path, record):
    """Replace a synthetic record to simulate corruption after publication."""
    import json

    path.write_text(json.dumps(record))


class _CampaignTests(_CrossingTests):
    """Construct paired records for the reader and the campaign supervisor."""

    def setUp(self):
        """Reserve a separate output directory for each campaign."""
        self.root = self.temporary_root()

    def _write_initial(self, root):
        """Record the original manifest and the complete unstarted roster."""
        path = root / "manifest.json"
        self.v.write_json(path, self.manifest)
        checksum = self.v.digest(path)

        cells = [dict(c, status="not_started") for c in self.v.roster()]
        run = dict(manifest_sha256=checksum, cells=cells, caps=self.v.CAPS)
        self.v.write_json(root / "run.json", run)
        return checksum

    def _cell_identity(self, cell):
        """Bind a cell to its checkpoint, ordered batch and parameter partitions."""
        m = self.manifest
        model, seed = cell["model"], cell["seed"]
        partitions = m["partitions"][model]

        checkpoint = next(
            c for c in m["checkpoints"] if c["arch"] == model and c["seed"] == seed
        )
        tensors = [dict(t, sha256="a" * 64) for t in partitions["tensors"]]
        tensors.sort(key=lambda t: t["name"])

        indices = next(b["indices"] for b in m["batches"] if b["id"] == cell["batch"])
        targets = list(indices)
        inputs = _synthetic_inputs(targets)

        identity = dict(cell=cell, checkpoint=checkpoint, loaded_tensors=tensors)
        identity.update(
            model_tensors=tensors, model_digest=self.v.object_digest(tensors)
        )

        identity.update(input_tensors=inputs, input_digest=self.v.object_digest(inputs))
        identity.update(indices=indices, ordered_targets=targets)

        identity["groups"] = {p: partitions[p] for p in ("stage", "layer")}
        identity.update(source_hashes=m["source_hashes"], data_hashes=m["data_hashes"])
        identity.update(environment=self.v.ENVIRONMENT, runtime=_runtime_flags())
        return identity

    def _component(self, identity, stream):
        """Reconstruct one partition and attach the unchanged model and input digests."""
        part = stream["partition"]
        groups = identity["groups"][part]
        names = [g["name"] for g in groups]
        raw = {"phi": 0.5, "diag_frob": dict.fromkeys(names, 1.0)}

        observation = self.m.reconstruct(raw, names)
        observation.update(cell=stream["cell"], replicate=stream["replicate"])
        observation.update(partition=part, stream=stream)
        observation.update(n_probes=self.manifest["probes"], groups=groups)

        model, batch = identity["model_digest"], identity["input_digest"]
        observation.update(state_before=model, state_after=model)
        observation.update(input_before=batch, input_after=batch)
        observation.update(generator_pre="aa", generator_post="bb")
        observation.update(adaptation=self.m.ADAPTATION, wall_seconds=0.1)

        return observation

    def _write_pair(self, path, identity, replicate, streams):
        """Publish the two components before the pair that authenticates them."""
        cell = identity["cell"]["id"]
        pair = dict(cell=cell, replicate=replicate, component_hashes={})

        for part in ("stage", "layer"):
            component = path / f"{part}-{replicate:02d}.json"
            pair[part] = self._component(identity, streams[replicate, part])
            self.v.write_json(component, pair[part])
            pair["component_hashes"][part] = self.v.digest(component)

        self.v.write_json(path / f"pair-{replicate:02d}.json", pair)

    def _write_cell(self, path, identity):
        """Publish the initial identity, ordered pairs and final attestation."""
        self.v.write_json(path / "cell-start.json", identity)
        cell = identity["cell"]
        count = self.manifest["replicates"]

        streams = {
            (s["replicate"], s["partition"]): s
            for s in self.manifest["streams"]
            if s["cell"] == cell["id"]
        }

        for replicate in range(count):
            self._write_pair(path, identity, replicate, streams)

        end = dict(cell=cell, complete_pairs=count)
        end["model_tensors"] = identity["model_tensors"]
        end["input_tensors"] = identity["input_tensors"]
        end["preservation"] = {"status": "PASS"}
        self.v.write_json(path / "cell-complete.json", end)


class RecordTests(_CampaignTests):
    """Check measurement integrity using synthetic file records."""

    def setUp(self):
        """Prepare one complete cell and an unstarted remainder for each mutation."""
        super().setUp()
        self.checksum, self.path, self.identity = self.stub_run(self.root)

    def stub_run(self, root):
        """Write one complete synthetic cell of an otherwise incomplete campaign."""
        cell = self.v.roster()[0]
        path = root / cell["id"]
        path.mkdir()
        checksum = self._write_initial(root)

        identity = self._cell_identity(cell)
        self._write_cell(path, identity)
        self._write_campaign(root, checksum)
        return checksum, path, identity

    def _write_campaign(self, root, checksum):
        """Report the first cell as finished and all remaining cells as unstarted."""
        rows = [
            dict(c, status="not_started", complete_pairs=0) for c in self.v.roster()
        ]
        rows[0].update(status="complete", complete_pairs=self.manifest["replicates"])

        campaign = dict(manifest_sha256=checksum, cells=rows, caps=self.v.CAPS)

        preservation = {"status": "PASS"}
        campaign.update(complete=False, preservation=preservation)
        self.v.write_json(root / "campaign.json", campaign)
        self.v.write_json(root / "preservation.json", preservation)

    def _read_run(self):
        """Read the test campaign against the unchanged manifest checksum."""
        return self.v.read_run(self.manifest, self.root, self.checksum)

    def _invalid_cell(self):
        """Require the reader to reject the first cell despite its completion claim."""
        cells, campaign = self._read_run()
        self.assertTrue(cells[0]["integrity_errors"])
        self.assertNotEqual(cells[0]["status"], campaign["cells"][0]["status"])
        return cells[0]

    def test_record_roundtrip_and_incomplete_family(self):
        """Accept a valid cell while the incomplete family’s critical value remains undefined."""
        cells, campaign = self._read_run()
        self.assertEqual([c["id"] for c in cells], [c["id"] for c in self.v.roster()])
        self.assertEqual(cells[0]["status"], campaign["cells"][0]["status"])
        self.assertFalse(any(c["integrity_errors"] for c in cells))

        replicates = [p["replicate"] for p in cells[0]["pairs"]]
        self.assertEqual(replicates, list(range(self.manifest["replicates"])))
        result = self.a.analyze(cells)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["family"]["critical_value"])

    def test_tampered_input_source_runtime_and_cell_identity_rejected(self):
        """Reject changes to the cell, input identity or runtime flags."""
        changes: dict[str, Any] = dict(cell={}, source_hashes={}, data_hashes={})
        changes.update(ordered_targets=list(reversed(self.identity["ordered_targets"])))
        changes.update(environment={}, runtime={}, groups={}, checkpoint={})
        changes.update(loaded_tensors=[], model_digest=None, input_digest=None)

        for key, value in changes.items():
            with self.subTest(key=key):
                _overwrite(self.path / "cell-start.json", self.identity | {key: value})
                self.assertFalse(self._invalid_cell()["pairs"])

    def test_reject_unsupported_replay_claims(self):
        """Reject a claimed exact replay or unmeasured retry count."""
        component = self.v.read_json(self.path / "stage-00.json")
        args = self.manifest, self.v.roster()[0], 0, "stage", self.identity
        self.v.validate_component(component, *args)

        claims = {"exact_draw_replay_claimed": True, "internal_retry_count": 0}
        for key, value in claims.items():
            adaptation = component["adaptation"] | {key: value}
            with self.assertRaises(ValueError):
                self.v.validate_component(component | {"adaptation": adaptation}, *args)

    def test_reject_changed_observation_state_and_norms(self):
        """Reject reconstruction or state errors even within a readable observation."""
        component = self.v.read_json(self.path / "stage-00.json")
        args = self.manifest, self.v.roster()[0], 0, "stage", self.identity
        changes = dict(full_sq=component["full_sq"] * 2, phi_returned=1, stream={})
        changes.update(generator_post=component["generator_pre"], wall_seconds=-1)

        for key in ("state_before", "state_after", "input_before", "input_after"):
            changes[key] = None
        changes["diag_sq"] = [2 * x for x in component["diag_sq"]]

        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.v.validate_component(component | {key: value}, *args)

    def test_pair_hash_and_missing_observation_rejected(self):
        """Reject mismatched hashes, inconsistent copies and missing components."""
        pair_path = self.path / "pair-01.json"
        pair = self.v.read_json(pair_path)
        pair["component_hashes"]["stage"] = "0" * 64
        _overwrite(pair_path, pair)

        self.assertEqual([p["replicate"] for p in self._invalid_cell()["pairs"]], [0])
        path = self.path / "stage-01.json"
        pair["component_hashes"]["stage"] = self.v.digest(path)
        pair["stage"]["wall_seconds"] += 1
        _overwrite(pair_path, pair)

        self._invalid_cell()
        pair["stage"] = self.v.read_json(path)
        _overwrite(pair_path, pair)
        path.unlink()
        self._invalid_cell()

    def test_cell_attestation_and_campaign_must_match_pairs(self):
        """Reject altered final tensors, failed preservation or contradictory counts."""
        path = self.path / "cell-complete.json"
        end = self.v.read_json(path)
        count = self.manifest["replicates"]

        changes = dict(model_tensors=[], input_tensors=[], complete_pairs=count - 1)
        changes["preservation"] = {"status": "FAIL"}
        for key, value in changes.items():
            _overwrite(path, end | {key: value})
            self.assertEqual(len(self._invalid_cell()["pairs"]), count)

        _overwrite(path, end)
        campaign = self.v.read_json(self.root / "campaign.json")
        campaign["cells"][0]["complete_pairs"] -= 1
        _overwrite(self.root / "campaign.json", campaign)
        self.assertEqual(len(self._invalid_cell()["pairs"]), count)

    def test_excess_pair_cannot_escape_cell_validation(self):
        """Reject an extra replicate while retaining the validated prefix of the cell."""
        extra = self.manifest["replicates"]
        pair = self.v.read_json(self.path / "pair-00.json")
        pair["replicate"] = extra

        for part in ("stage", "layer"):
            component = self.path / f"{part}-{extra:02d}.json"
            self.v.write_json(component, pair[part])
            pair["component_hashes"][part] = self.v.digest(component)

        self.v.write_json(self.path / f"pair-{extra:02d}.json", pair)
        self.assertEqual(len(self._invalid_cell()["pairs"]), extra)

    def test_orphans_in_partition_order_survive_partial_run(self):
        """Reject orphans in a complete cell but retain them after interruption."""
        orphans = [self.path / f"{p}-extra.json" for p in ("stage", "layer")]
        for path in reversed(orphans):
            original = self.path / path.name.replace("extra", "00")
            self.v.write_json(path, self.v.read_json(original))

        expected = [str(path) for path in orphans]
        self.assertEqual(self._invalid_cell()["orphan_records"], expected)
        campaign = self.v.read_json(self.root / "campaign.json")
        campaign["cells"][0]["status"] = "timed_out"
        _overwrite(self.root / "campaign.json", campaign)

        cells, _ = self._read_run()
        self.assertFalse(cells[0]["integrity_errors"])
        self.assertEqual(cells[0]["orphan_records"], expected)

    def test_campaign_order_and_stopping_boundary(self):
        """Reject reordering globally and a late worker only at its offending cell."""
        path = self.root / "campaign.json"
        campaign = self.v.read_json(path)
        campaign["cells"][2]["status"] = "failed"
        _overwrite(path, campaign)

        cells, _ = self._read_run()
        failures = [row["id"] for row in cells if row["integrity_errors"]]
        self.assertEqual(failures, [campaign["cells"][2]["id"]])

        campaign["cells"].reverse()
        _overwrite(path, campaign)
        with self.assertRaises(ValueError):
            self._read_run()

    def test_failed_preservation_invalidates_family(self):
        """Propagate a failed preservation check to every cell, keeping valid pairs."""
        _overwrite(self.root / "preservation.json", {"status": "FAIL"})
        cells, _ = self._read_run()
        self.assertTrue(all(c["integrity_errors"] for c in cells))
        self.assertEqual(len(cells[0]["pairs"]), self.manifest["replicates"])

    def test_tensor_dtype_contract_allows_integer_buffers_not_integer_parameters(self):
        """Allow integer counters but reject altered parameter dtypes."""
        expected = self.v.architecture_contract("resnet18")["tensors"]
        buffers = [t for t in expected if t["kind"] == "buffer"]
        self.assertTrue(any(t["dtype"] == "torch.int64" for t in buffers))

        fake = [dict(t, sha256="a" * 64) for t in expected]
        self.m.assert_tensor_schema(fake, expected)
        fake[0]["dtype"] = "torch.float64"
        with self.assertRaises(ValueError):
            self.m.assert_tensor_schema(fake, expected)

    def test_metadata_has_no_heavy_imports(self):
        """Import the verifier in isolation and confirm PyTorch and torchvision stay unloaded."""
        import subprocess
        import sys

        command = (
            "import importlib, sys; "
            "importlib.import_module(sys.argv[1]); "
            "assert not {'torch', 'torchvision'} & sys.modules.keys()"
        )

        subprocess.run(
            [sys.executable, "-I", "-B", "-c", command, self.v.__name__], check=True
        )


class RuntimeTests(_CampaignTests):
    """Check supervisor deadlines, termination and output preservation."""

    def test_exclusive_atomic_output(self):
        """Leave previous outputs intact when a path already exists."""
        path = self.root / "record.json"
        original = {"one": 1}
        self.v.write_json(path, original)

        with self.assertRaises(FileExistsError):
            self.v.write_json(path, {"two": 2})
        self.assertEqual(self.v.read_json(path), original)

        self.m.create_output(self.root / "run")
        with self.assertRaises(FileExistsError):
            self.m.create_output(self.root / "run")

    def test_event_timeout_without_sleep(self):
        """Terminate a process that exceeds its allotted time."""
        import sys

        # The child blocks on a pipe read until the supervisor terminates it.
        child = "import os; r,w=os.pipe(); os.read(r, 1)"
        command = [sys.executable, "-I", "-B", "-c", child]

        result = self.m.capped_subprocess(command, 0.05, grace=0.2)
        self.assertTrue(result["timed_out"])
        self.assertLess(result["elapsed_seconds"], 2)
        self.assertNotEqual(result["returncode"], 0)

    def test_timeout_escalates_bounded_termination(self):
        """Escalate from TERM to KILL when the worker is still running after the grace period."""
        import signal
        import subprocess

        class Process:
            """Simulate a worker which ignores the first termination signal."""

            pid = 123
            returncode = -signal.SIGKILL
            output = "worker output before termination"

            def __init__(self):
                """Count attempts to collect the worker's output."""
                self.calls = 0

            def communicate(self, timeout):
                """Simulate two timeouts followed by successful process clean-up."""
                self.calls += 1
                if self.calls < 3:
                    raise subprocess.TimeoutExpired("worker", timeout)
                return self.output, None

        process = Process()
        signals = []
        result = self.m.communicate_capped(
            process, 0.1, 0.1, lambda pid, sig: signals.append(sig)
        )

        self.assertTrue(result["timed_out"])
        self.assertEqual(signals, [signal.SIGTERM, signal.SIGKILL])
        self.assertEqual(result["stdout"], process.output)

    def test_stop_preserves_orphan_and_full_roster(self):
        """Preserve partial observations and the remaining unstarted cells."""
        roster = self.v.roster()
        first = self._cell_identity(roster[0])
        observation = self._component(first, self.manifest["streams"][0])

        def worker(cell, path, timeout):
            """Time out after publishing only the first stage observation."""
            self.v.write_json(path / "stage-00.json", observation)
            return dict(timed_out=True, returncode=-15, elapsed_seconds=0.01)

        result = self.m.supervise(self.root, "hash", worker, roster, 100, 10)
        rows = result["cells"]
        self.assertEqual([c["id"] for c in rows], [c["id"] for c in roster])
        self.assertTrue(rows[0]["subprocess"]["timed_out"])

        self.assertTrue(all("subprocess" not in row for row in rows[1:]))
        self.assertTrue(all(row["status"] != rows[0]["status"] for row in rows[1:]))

        orphan = self.root / roster[0]["id"] / "stage-00.json"
        self.assertEqual(self.v.read_json(orphan), observation)
        self.assertFalse(result["complete"])

    def test_campaign_cap_stops_before_cell(self):
        """Stop before launching any worker once the campaign deadline has passed."""
        values = iter([0.0, 2.0, 2.0, 2.0])
        calls = []

        def worker(cell, path, timeout):
            """Record any unexpected attempt to launch a worker after the deadline."""
            calls.append(cell)
            return dict(timed_out=False, returncode=1, elapsed_seconds=0)

        result = self.m.supervise(
            self.root, "hash", worker, self.v.roster(), 1, 1, clock=lambda: next(values)
        )

        self.assertFalse(calls)
        self.assertFalse(result["complete"])
        self.assertTrue(all("subprocess" not in c for c in result["cells"]))
        self.assertTrue(result["stop_reason"])

    def _supervise_records(self, preservation, change=None):
        """Run the supervisor with complete synthetic measurements and a final check."""
        checksum = self._write_initial(self.root)
        roster = self.v.roster()

        def worker(cell, path, timeout):
            """Publish an independently verifiable observation for each planned stream."""
            identity = self._cell_identity(cell)
            if change is not None:
                change(identity)

            self._write_cell(path, identity)
            return dict(timed_out=False, returncode=0, elapsed_seconds=0.0)

        def finalizer(remaining):
            """Record the supplied final preservation outcome."""
            self.v.write_json(self.root / "preservation.json", preservation)
            return preservation

        result = self.m.supervise(
            self.root, checksum, worker, roster, 100, 10, finalizer=finalizer
        )
        cells, _ = self.v.read_run(self.manifest, self.root, checksum)
        return result, cells

    def test_final_preservation_failure_cannot_be_complete(self):
        """Require successful input preservation even when every cell finished."""
        result, cells = self._supervise_records({"status": "FAIL"})
        self.assertFalse(result["complete"])
        self.assertTrue(result["stop_reason"])
        self.assertTrue(all(c["integrity_errors"] for c in cells))

        for row in cells:
            self.assertEqual(len(row["pairs"]), self.manifest["replicates"])

    def test_successful_campaign_preserves_roster_order(self):
        """Report every completed cell in campaign order."""
        result, cells = self._supervise_records({"status": "PASS"})
        self.assertTrue(result["complete"])
        self.assertEqual([c["id"] for c in cells], [c["id"] for c in self.v.roster()])

        for row, record in zip(result["cells"], cells, strict=True):
            self.assertFalse(record["integrity_errors"])
            self.assertEqual(row["complete_pairs"], len(record["pairs"]))
            self.assertEqual(row["complete_pairs"], self.manifest["replicates"])
            self.assertEqual(row["status"], record["status"])

    def test_cross_cell_tensor_consistency(self):
        """Reject internally consistent cells that change a shared model or batch."""
        roster = self.v.roster()
        second_batch, second_model = roster[1:3]

        def change(identity):
            """Alter one shared tensor before producing matching observation digests."""
            if identity["cell"] == second_batch:
                tensors = identity["model_tensors"]
                tensors[0]["sha256"] = "c" * 64
                identity["model_digest"] = self.v.object_digest(tensors)

            if identity["cell"] == second_model:
                inputs = identity["input_tensors"]
                inputs[0]["sha256"] = "d" * 64
                identity["input_digest"] = self.v.object_digest(inputs)

        result, cells = self._supervise_records({"status": "PASS"}, change)
        self.assertTrue(result["complete"])
        rejected = [cell["id"] for cell in cells if cell["integrity_errors"]]
        self.assertEqual(rejected, [second_batch["id"], second_model["id"]])

    def test_failure_stops_without_retry(self):
        """End the campaign after the first failed worker attempt."""
        calls = []
        roster = self.v.roster()

        def worker(cell, path, timeout):
            """Record each launch and fail before writing any observations."""
            calls.append(cell["id"])
            return dict(timed_out=False, returncode=1, elapsed_seconds=0)

        result = self.m.supervise(self.root, "hash", worker, roster, 100, 10)
        self.assertEqual(calls, [roster[0]["id"]])
        self.assertFalse(result["complete"])
        rows = result["cells"]
        self.assertNotEqual(rows[0]["subprocess"]["returncode"], 0)

        self.assertFalse(rows[0]["subprocess"]["timed_out"])
        self.assertTrue(all(row["status"] != rows[0]["status"] for row in rows[1:]))


def test_manifest_can_move_with_verified_inputs(tmp_path, monkeypatch):
    """Allow relocation while retaining the original input and interpreter checks."""
    from off_block_hessian.experiments.crossing import verify

    workspace = tmp_path / "first"
    dataset = workspace / "data"
    archive = dataset / "cifar-100-python"
    archive.mkdir(parents=True)

    for name in ("test", "meta"):
        (archive / name).write_bytes(name.encode())

    models = {(cell["seed"], cell["model"]) for cell in verify.roster()}
    checkpoints = []

    for seed, arch in sorted(models):
        path = workspace / f"{seed}-{arch}.pt"
        path.write_text(f"{arch}:{seed}")
        checkpoints.append((seed, arch, path))

    monkeypatch.chdir(workspace)
    manifest = verify.build_manifest(dataset, checkpoints)
    moved = tmp_path / "second"
    workspace.rename(moved)
    monkeypatch.chdir(moved)

    assert verify.metadata_check(manifest)["status"] == "PASS"
    (moved / "data/cifar-100-python/meta").write_bytes(b"changed")
    assert verify.metadata_check(manifest)["status"] == "FAIL"
