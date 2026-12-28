"""Protect completed experiments and align the coordinates of independent shards."""

import json
from argparse import Namespace

import pytest
import torch

from off_block_hessian.experiments import cli, merge_results, protocol


def test_training_does_not_start_over_an_existing_run(tmp_path):
    """An occupied directory must be detected before loading data or training."""
    previous = tmp_path / "results.json"
    previous.write_text("{}")
    args = Namespace(output_dir=str(tmp_path), device="cpu", gpu=None)

    def start(config, device):
        """Fail the test if an output collision reaches the experiment runner."""
        pytest.fail("Started a second experiment over the same files")

    study = cli.Experiment("sample", lambda _: {}, start, lambda _: "sample")
    with pytest.raises(FileExistsError):
        cli.run_experiment(study, args)
    assert previous.read_text() == "{}"


def test_repeated_checkpoint_preserves_original_weights(tmp_path):
    """A repeated save must leave the entire checkpoint unchanged."""
    first = {2: {"weight": torch.tensor([2.0])}}
    second = {2: {"weight": torch.tensor([-1.0])}}
    paths = protocol.save_checkpoints(first, tmp_path, arch="net", seed=3)

    with pytest.raises(FileExistsError):
        protocol.save_checkpoints(second, tmp_path, arch="net", seed=3)
    saved = torch.load(tmp_path / paths["2"], weights_only=True)
    assert torch.equal(saved["weight"], first[2]["weight"])


def _trajectory(seed):
    """Give unequal losses at two steps and two fractions of the base step."""
    meta = dict(seeds=[seed], probe_steps=[0, 3], t_grid=[0.1, 0.3])
    probes = []

    for step in meta["probe_steps"]:
        curve = [dict(t=t, dL=t * (step + seed)) for t in meta["t_grid"]]
        probes.append(dict(step=step, curve_d0=curve))

    return {"meta": meta, "seeds": {f"seed_{seed}": {"probes": probes}}}


@pytest.mark.parametrize("defect", ["order", "duplicate", "grid", "metadata"])
def test_merge_requires_matching_probe_coordinates(defect):
    """Reordering a trajectory or changing a fraction invalidates the mean."""
    first, second = _trajectory(1), _trajectory(2)
    result = merge_results.merge_exp11([first, second])
    observed = result["aggregate"]["probes"][1]["curve_d0"][1]["dL"]

    assert observed["mean"] == pytest.approx((3 + 1.5) * 0.3)
    probes = second["seeds"]["seed_2"]["probes"]
    if defect == "order":
        probes.reverse()

    elif defect == "duplicate":
        probes[1]["step"] = probes[0]["step"]
    elif defect == "grid":
        probes[0]["curve_d0"][0]["t"] = 0.2

    else:
        for shard in (first, second):
            shard["meta"]["probe_steps"] = [0, 5]
    with pytest.raises(ValueError):
        merge_results.merge_exp11([first, second])


def test_merge_refuses_to_replace_its_input(tmp_path):
    """Using a shard as the destination must preserve its original bytes."""
    path = tmp_path / "sample.json"
    before = json.dumps(_trajectory(1)).encode()
    path.write_bytes(before)

    with pytest.raises(FileExistsError):
        merge_results.main([str(path), str(path), "--kind", "exp11"])
    assert path.read_bytes() == before


def test_data_access_restored_after_failure(monkeypatch, tmp_path):
    """Restore the original offline settings and data root after an interrupted opt-in run."""
    import os

    permission = "OFF_BLOCK_HESSIAN_ALLOW_DOWNLOADS"
    root = "OFF_BLOCK_HESSIAN_DATA_ROOT"
    monkeypatch.delenv(permission, raising=False)
    monkeypatch.setenv(root, "original")
    args = Namespace(allow_downloads=True, data_root=tmp_path)

    with pytest.raises(RuntimeError), cli.data_access(args):
        assert os.environ[permission] == "1"
        assert os.environ[root] == str(tmp_path)
        raise RuntimeError("interrupted measurement")

    assert os.environ[root] == "original"
    assert permission not in os.environ
