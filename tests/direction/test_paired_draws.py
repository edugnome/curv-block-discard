"""Exercise the probe stream shared by coupling and mass selection."""

import pytest
import torch

from off_block_hessian.experiments.direction import measure
from off_block_hessian.hessian.param_space import ParamBlockEstimator
from tests.direction.test_pair_selection import _capture, _GroupedNet


@pytest.mark.parametrize("change", ["batch", "score", "unrecorded"])
def test_mass_stops_before_selecting_from_different_probes(monkeypatch, change):
    """Require matching probe layout and block estimates before mass-based pair selection."""
    from off_block_hessian.corrections.overlay import CoupleFacOverlay

    device = torch.device("cpu")
    payload = _capture(101, 20, device)
    monkeypatch.setattr(measure, "build_model", lambda _: _GroupedNet())
    primary, _ = measure.construct(payload, device, 1)
    partner = primary["geometry"]

    if change == "batch":
        monkeypatch.setattr(ParamBlockEstimator, "_probe_chunk", lambda *_: 2)
    elif change == "unrecorded":
        del partner["probe_layout"]

    else:
        partner["coupling"][0]["value"] += 0.1

    def select(*args, **kwargs):
        """Only a validated paired draw may reach the selection rule."""
        pytest.fail("Ranked an unpaired set of blocks")

    monkeypatch.setattr(CoupleFacOverlay, "select_mass", select)
    with pytest.raises((ValueError, RuntimeError)):
        measure.construct(payload, device, 1, pair_rule="mass", reference=partner)
