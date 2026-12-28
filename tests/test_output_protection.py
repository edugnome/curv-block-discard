"""Protect saved states, calibration files and existing results from writes."""

from pathlib import Path

import pytest

from off_block_hessian.experiments import pilot
from off_block_hessian.experiments import residual_ablation as ablation


def test_disjoint_output_and_optional_root(tmp_path: Path):
    """Allow a disjoint destination with the protected root either set or omitted."""
    capture = tmp_path / "input" / "capture"
    root = tmp_path / "protected"
    output = tmp_path / "output" / "result.json"

    ablation.guard_output(output, [capture])
    ablation.guard_output(output, [capture], protected_root=root)


@pytest.mark.parametrize("relation", ["same", "child", "ancestor", "symlink"])
@pytest.mark.parametrize("protect_as_root", [False, True])
def test_resolved_overlap_is_rejected(
    tmp_path: Path, relation: str, protect_as_root: bool
):
    """Reject overlap in either direction between resolved output paths and protected inputs."""

    protected = tmp_path / "data" / "capture"
    protected.mkdir(parents=True)

    link = tmp_path / "alias"
    link.symlink_to(protected, target_is_directory=True)

    destinations = {"same": protected, "child": protected / "output"}
    destinations.update(ancestor=protected.parent, symlink=link / "output")

    inputs = [] if protect_as_root else [protected]
    root = protected if protect_as_root else None
    with pytest.raises(ValueError):
        ablation.guard_output(destinations[relation], inputs, protected_root=root)


_PHASE_INPUTS = {
    "register": ("capture-root",),
    "inventory": ("capture-root", "registration"),
    "preflight": ("registration",),
}

_PHASE_INPUTS.update(
    freeze=("smoke-registration", "thresholds"),
    smoke=("capture", "registration"),
    final=("capture", "registration", "thresholds"),
)


@pytest.mark.parametrize("phase", _PHASE_INPUTS)
def test_cli_forwards_protected_root(tmp_path, monkeypatch, phase):
    """Each phase passes the requested protection to its first output operation."""
    registration = tmp_path / "registration"
    registration.write_text('{"capture_roster": []}')
    protected = tmp_path / "protected"

    args = ["residual-ablation", phase]
    for key in _PHASE_INPUTS[phase]:
        args.extend([f"--{key}", str(tmp_path / key)])
    output = protected / "result"
    args.extend(["--output", str(output), "--protected-root", str(protected)])

    seen = []
    guard = ablation.guard_output

    def check_root(*args, **kwargs):
        """Apply the real overlap check before any input has to be loaded."""
        root = kwargs.get("protected_root")
        seen.append(root)
        guard(output, [], protected_root=root)

    for operation in ("guard_output", "freeze_final_registration", "measure_capture"):
        monkeypatch.setattr(ablation, operation, check_root)

    assert pilot.main(args) != 0
    assert seen == [protected]
    assert not protected.exists()
