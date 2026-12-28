"""Validate complete cohorts, repeated measurements and undefined scalars."""

import json
import math
from pathlib import Path

import pytest

from off_block_hessian.analysis.profiles_training import CORRECTED, METHODS
from off_block_hessian.analysis.quadratic_steps import STEPS
from off_block_hessian.records.article import Record
from off_block_hessian.reporting import exports, manifests

# isort: split

from off_block_hessian.reporting.config import DataPaths
from off_block_hessian.reporting.loader import load
from tests import test_observation_exports as pair_fixtures
from tests.test_partition_estimates import crossing as crossing
from tests.test_proposal_diagnostics import _full_proposals

# isort: split

from tests.test_public_data import pilot_bundle

_SEEDS = ("seed_42", "seed_43", "seed_44")


def _profile_studies() -> dict[str, Record]:
    """Populate the architecture and checkpoint grids with finite measurements."""
    profile = dict(phi=0.12345678901234566, diag_frob={"a": 1.0, "b": 2.0})
    profile.update(test_acc=0.75, group_sizes=[8, 16], phi_by_probes={"300": 0.125})
    profile["phi_by_granularity"] = dict(block=0.25, layer=0.5)
    profile["diag_frob_by_granularity"] = {key: profile["diag_frob"] for key in ("block", "layer")}

    studies: dict[str, Record] = {}
    for name, (models, checkpoints, seeds) in manifests._PROFILES.items():
        samples = dict(seeds=dict.fromkeys(seeds, profile), phi_mean=profile["phi"], phi_std=0.0)
        content = dict.fromkeys(checkpoints, samples) if checkpoints else samples
        studies[name] = dict.fromkeys(models, content)

    restored = [dict(experiment="exp8_a1_long", seed=seed, epoch=300) for seed in (42, 43, 44)]
    origin = dict(restored_from=restored, training=dict(epochs=300), n_probes=3000)
    origin.update(dataset="cifar100", hessian_batch_size=32)

    studies["exp8_a1_long_gran_m3000"]["meta"] = dict(
        format="curv-scientific-granularity-v1", config=origin,
    )

    return studies


def _training_study() -> Record:
    """Fill the training arms with epoch histories and paired refresh proposals."""
    training = _full_proposals()
    steps = range(0, 3000, 20)
    cross = dict.fromkeys(manifests._PAIRS, dict(coupling=2.0, eps=1.0))
    epochs = dict(val_acc=[0.75] * 30, val_loss=[1.0] * 30)

    epochs.update(wall_sec_per_epoch=[1.0] * 30, hvp_per_epoch=[2] * 30)
    for method in METHODS:
        arms = training.setdefault(method, dict(seeds={}))["seeds"]
        for seed in _SEEDS:
            record = arms.setdefault(seed, {})

            record.update(epochs)
            if method not in ("sgd", "adam"):
                record.setdefault("model_decrease", [dict(step=step) for step in steps])
            if method in CORRECTED:
                record["cross_term"] = [dict(step=step, pairs=cross) for step in steps]

    return training


def _probe(step: int, *, aggregate: bool) -> Record:
    """Record an exact unit-step quadratic prediction and its seed moments."""
    def moment(value: float):
        """Represent identical readings in each seed with zero spread."""
        return dict(mean=value, std=0.0) if aggregate else value

    payoff = dict(m_kfac=-0.5, loss_theta=1.0, loss_d0=0.5, norm_d0=1.0, rho=1.0)
    curve = dict(dL=-0.5, m=-0.5, secant=-0.5, rel_err=0.0)
    probe = dict(step=step, t_star=moment(1.0))

    probe["curve_d0"] = [dict(t=1.0, **{key: moment(value) for key, value in curve.items()})]
    probe["decomposition"] = dict(norm_d0=moment(1.0), g_dot_d0=moment(-1.0))
    probe["decomposition"].update(d0_H_d0=moment(1.0), lambda_norm_d0_sq=moment(0.0))
    probe["sharpness"] = dict(curv_along_d0=moment(1.0), lambda_max=moment(1.0), lambda_min=moment(1.0))
    probe["payoff"] = {key: moment(value) for key, value in payoff.items()}

    probe["kinks"] = dict(rows=[dict(t=1.0, relu_frac=moment(0.0))])
    return probe


def _validity_study(source: str, seeds: tuple[str, ...]) -> Record:
    """Record the same scale grid for each optimiser and independent repeat."""
    meta = dict(step_source=source, t_grid=[1.0], probe_steps=list(STEPS), tolerance=0.1)
    meta.update(damping=0.0, lr=0.1, batch_size=4, model="synthetic", dataset="synthetic")
    samples = dict(probes=[_probe(step, aggregate=False) for step in STEPS])

    aggregate = dict(probes=[_probe(step, aggregate=True) for step in STEPS])
    return dict(meta=meta, aggregate=aggregate, seeds=dict.fromkeys(seeds, samples))


def _conditioning_study() -> Record:
    """Form the block estimates and ratios from positive spectral extrema."""
    ratios = {str(d): dict(mean=(3.0 + d) / (1.0 + d), std=0.0) for d in (0.01, 0.1)}
    moments: Record = dict(lambda_min=dict(mean=1.0, std=0.0), lambda_max=dict(mean=3.0, std=0.0))
    moments.update(stable_rank=dict(mean=1.25, std=0.0), kappa=ratios)
    sample: Record = dict(lambda_min=1.0, lambda_max=3.0, stable_rank=1.25)

    sample["kappa"] = {d: row["mean"] for d, row in ratios.items()}

    raw = dict(full=sample, blocks=dict.fromkeys(manifests._GROUPS, sample))
    cell = dict(full=moments, blocks=dict.fromkeys(manifests._GROUPS, moments))
    cell["seeds"] = dict.fromkeys(_SEEDS, raw)
    return dict(resnet18=dict(resnet18=dict(init=cell, final=cell)))


def _result(root: Path, study: str) -> Path:
    """Resolve one result file below the synthetic data directory."""
    return root / "reporting" / study / "results.json"


def _write_result(root: Path, study: str, record: Record) -> None:
    """Store a synthetic study at the same layout used by the exporter."""
    path = _result(root, study)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def _archive_crossing(root: Path, crossing: Record) -> None:
    """Build a synthetic archive whose squared norms match the registered pools."""
    path = root / "records" / "crossing-primary.tar.gz"
    path.parent.mkdir()
    cells = crossing["source_analysis"]["analysis"]["cells"]

    streams = pair_fixtures.crossing_streams()
    pairs = []
    for cell in cells:
        for index in range(30):
            record = dict(schema=1, cell=cell["id"], replicate=index)

            for name, pool in cell["pooled_components"].items():
                stream = streams[cell["id"], index, name]
                record[name] = pair_fixtures.pair_component(stream, pool["diag_sq"], pool["full_sq"])
            pairs.append(record)

    pair_fixtures.write_pair_archive(path, pairs)


@pytest.fixture
def synthetic_studies(tmp_path, crossing):
    """Write locally generated inputs accepted by the complete study exporter."""
    root = tmp_path / "inputs"
    bundles = _profile_studies()

    bundles.update(exp7=_training_study(), exp10=_conditioning_study())
    bundles.update(causal_pilot=pilot_bundle(), exp8_crossing_check=crossing)

    bundles["exp11"] = _validity_study("kfac", _SEEDS)
    for source in ("sgd", "adam"):
        bundles[f"exp11_{source}"] = _validity_study(source, _SEEDS)
    bundles["exp11_kfac_seam"] = _validity_study("kfac", _SEEDS[:1])

    for name, record in bundles.items():
        _write_result(root, name, record)
    _archive_crossing(root, crossing)
    return root


@pytest.mark.parametrize("defect", ["malformed", "replacement"])
def test_invalid_study_input_leaves_no_export(tmp_path, synthetic_studies, defect):
    """An invalid JSON file or a misplaced required study must prevent publication."""
    root = synthetic_studies
    exports.export_tables(root, tmp_path / "valid")
    path = _result(root, "exp8")

    if defect == "malformed":
        path.write_text("{", encoding="utf-8")
    else:
        path.parent.rename(path.parent.with_name("unregistered-study"))
    output = tmp_path / "invalid"

    with pytest.raises(ValueError):
        exports.export_tables(root, output)
    assert not output.exists()


def test_export_keeps_checkpoint_epochs_and_measurements_without_local_paths(tmp_path, synthetic_studies):
    """Export measurements and checkpoint epochs in JSON Lines, leaving paths in the unchanged input."""
    root = synthetic_studies
    source = _result(root, "exp8")
    study = json.loads(source.read_text(encoding="utf-8"))
    seed = study["resnet18"]["final"]["seeds"]["seed_42"]

    checkpoints = {"0": "/local/model_ep0.pt", "100": "checkpoints/model_ep100.pt"}
    seed["checkpoints"] = checkpoints
    _write_result(root, "exp8", study)
    before = source.read_bytes()
    output = tmp_path / "published"

    exports.export_tables(root, output)
    with (output / "phi.jsonl").open(encoding="utf-8") as stream:
        rows = [r for r in map(json.loads, stream) if r["bundle"] == "exp8"]
    (row,) = [r for r in rows if r["seed"] == 42 and r["cell"] == ["resnet18", "final"]]

    expected = {key: value for key, value in seed.items() if key != "checkpoints"}
    assert row["observation"] == dict(expected, checkpoint_epochs=list(checkpoints))
    assert source.read_bytes() == before
    assert load(DataPaths(root / "reporting"), "exp8") == study


def test_asymmetric_actions_but_symmetric_coupling():
    """Both directions must have the same coupling but can have different actions."""
    pairs = {key: dict(coupling=2.0, eps=1.0) for key in manifests._PAIRS}
    key = next(iter(pairs))
    pairs[key]["eps"] *= 2

    manifests._cross_terms({"pairs": pairs}, "test")
    pairs[key]["coupling"] *= 2
    with pytest.raises(ValueError):
        manifests._cross_terms({"pairs": pairs}, "test")

    del pairs[key]
    with pytest.raises(ValueError):
        manifests._cross_terms({"pairs": pairs}, "test")


def test_infinite_relative_error_requires_an_infinite_quotient():
    """Allow infinite relative error when a non-zero prediction at zero loss ends the prefix."""
    point = dict(dL=0.0, m=1.0, secant=0.0, rel_err=math.inf)
    manifests._curve_point(point, "sample", [])

    mean = {k: dict(mean=v, std=0.0) for k, v in point.items()}
    with pytest.raises(ValueError):
        manifests._curve_point(mean, "aggregate", [point])
    mean["rel_err"]["std"] = math.nan
    manifests._curve_point(mean, "aggregate", [point])

    point["m"] = 0.0
    with pytest.raises(ValueError):
        manifests._curve_point(point, "sample", [])


def test_nonpositive_shift_permits_an_infinite_condition_number():
    """Accept an infinite condition number only for a non-positive shifted minimum."""
    damping = 0.25
    kappa = {str(damping): dict(mean=math.inf, std=math.nan)}
    record: Record = dict(lambda_min=dict(mean=-damping), kappa=kappa)

    manifests._check_condition(record, str(damping), "block")
    record["lambda_min"]["mean"] = 0.0
    with pytest.raises(ValueError):
        manifests._check_condition(record, str(damping), "block")


def test_undefined_stable_rank_needs_a_degenerate_observation():
    """Accept an undefined stable rank only with a recorded zero spectral norm."""
    zero = dict(lambda_min=0.0, lambda_max=0.0, sigma=0.0, frob_sq=0.0, stable_rank=math.nan)
    finite = dict(zero, lambda_max=1.0, sigma=1.0, frob_sq=1.0, stable_rank=1.0)
    assert manifests._zero_rank_recorded([zero, finite])

    assert not manifests._zero_rank_recorded([finite])
    assert not manifests._zero_rank_recorded([zero, dict(finite, stable_rank=math.nan)])
    assert not manifests._zero_rank_recorded([dict(zero, stable_rank=0.0)])
