"""Check keyed observations and protected input paths for the article analysis."""

import json

import pytest

from off_block_hessian.records.article import mass_states, paired_states, read_data


def test_read_paired_observations_and_systems(tmp_path):
    """The draw and the stored coefficients use the same checkpoint key."""
    folder = tmp_path / "data/directions"
    (folder / "reduced").mkdir(parents=True)

    key = ("net", 9, 3)
    observation = dict(key=list(key), a={"loss": 0.3}, b={"loss": 0.4})
    system = dict(key=list(key), system={"s": [1.0, -2.0]})

    (folder / "P.jsonl").write_text(json.dumps(observation) + "\n")
    (folder / "reduced/P.jsonl").write_text(json.dumps(system) + "\n")
    assert paired_states(tmp_path, "P")[key] == observation
    assert paired_states(tmp_path, "P", reduced=True)[key] == system["system"]


def test_duplicate_or_mislabelled_construction(tmp_path):
    """Each mass-ranked proposal belongs to one uniquely identified state on A."""
    folder = tmp_path / "data/directions"
    folder.mkdir(parents=True)

    entry = dict(cell="net", seed=9, step=3, phase="A")
    path = folder / "M.jsonl"
    line = json.dumps(dict(key=["net", 9, 3], a=entry)) + "\n"

    path.write_text(line * 2)
    with pytest.raises(ValueError):
        mass_states(tmp_path)

    path.write_text(json.dumps(dict(key=["net", 9, 4], a=entry)))
    with pytest.raises(ValueError):
        mass_states(tmp_path)


def test_record_reader_rejects_external_files(tmp_path):
    """A traversal or a link into a neighbouring run must fail before reading."""
    data = tmp_path / "data"
    data.mkdir()

    other = tmp_path / "elsewhere"
    other.write_bytes(b"outside")
    (data / "link").symlink_to(other)

    for name in ("../elsewhere", "link", str(other)):
        with pytest.raises(ValueError):
            read_data(tmp_path, name)


def test_source_snapshot_is_checked_independently_of_installation(tmp_path):
    """The version used to collect a measurement can differ from today's SDK."""
    from hashlib import sha256

    from off_block_hessian.records.integrity import verify_source

    original = tmp_path / "measurement.py"
    original.write_bytes(b"original")
    record = dict(
        bytes=original.stat().st_size, sha256=sha256(original.read_bytes()).hexdigest()
    )

    verify_source(tmp_path, original.name, record)

    original.write_bytes(b"modified")
    with pytest.raises(ValueError):
        verify_source(tmp_path, original.name, record)


def test_source_receipt_cannot_follow_a_link_outside_the_snapshot(tmp_path):
    """Snapshot references stay within the source tree even for matching bytes."""
    from off_block_hessian.records.integrity import checksum, verify_source

    source = tmp_path / "other.py"
    source.write_text("x = 2\n")
    folder = tmp_path / "snapshot"
    folder.mkdir()
    (folder / source.name).symlink_to(source)

    pin = dict(sha256=checksum(source), bytes=source.stat().st_size)
    with pytest.raises(ValueError):
        verify_source(folder, source.name, pin)


def test_missing_checksum_does_not_authorise_a_changed_input(tmp_path):
    """A missing reference entry invalidates the measurement set."""
    from off_block_hessian.records.integrity import checksum, verify_inputs

    data = tmp_path / "data"
    data.mkdir()
    observation = data / "observation.json"
    observation.write_text("{}")

    other = data / "control.json"
    other.write_text("{}")
    manifest = data / "SHA256SUMS"
    pin = checksum(other) + "  data/control.json\n"

    manifest.write_text(pin + checksum(observation) + "  data/observation.json\n")
    verify_inputs(tmp_path)
    manifest.write_text(pin)
    observation.write_text('{"changed":true}')

    with pytest.raises(ValueError):
        verify_inputs(tmp_path)
