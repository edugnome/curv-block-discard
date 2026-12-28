"""Check how the CLI schedules stack dumps."""

from __future__ import annotations

import argparse
import faulthandler
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

import pytest

from off_block_hessian.experiments.cli import add_device_args, arm_hang_watchdog


@pytest.fixture
def dump_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, bool, TextIO]]:
    """Replace the watchdog scheduler with a recorder for stack dump requests."""
    calls: list[tuple[float, bool, TextIO]] = []

    def record(seconds: float, *, repeat: bool, file: TextIO) -> None:
        """Capture the requested interval, repetition and output stream."""
        calls.append((seconds, repeat, file))

    monkeypatch.setattr(faulthandler, "dump_traceback_later", record)
    return calls


@pytest.fixture
def parse_watchdog() -> Callable[[list[str]], float | None]:
    """Use the common parser to obtain the watchdog interval."""
    parser = argparse.ArgumentParser()
    add_device_args(parser)

    def parse(args: list[str]) -> float | None:
        """Return the interval provided on the command line, if any."""
        return parser.parse_args(args).hang_watchdog

    return parse


def test_watchdog_arms_repeated_dumps(
    dump_calls: list[tuple[float, bool, TextIO]],
    parse_watchdog: Callable[[list[str]], float | None],
    tmp_path: Path,
) -> None:
    """Schedule recurring stack dumps to the supplied stream."""

    period = 0.2
    interval = parse_watchdog(["--hang-watchdog", str(period)])

    with (tmp_path / "stacks.txt").open("w") as output:
        arm_hang_watchdog(interval, file=output)
        assert dump_calls == [(period, True, output)]


def test_watchdog_is_off_by_default(
    dump_calls: list[tuple[float, bool, TextIO]],
    parse_watchdog: Callable[[list[str]], float | None],
) -> None:
    """The default setting leaves the watchdog inactive."""

    arm_hang_watchdog(parse_watchdog([]))
    assert not dump_calls


def test_watchdog_rejects_a_nonpositive_period() -> None:
    """Reject a non-positive watchdog period."""
    with pytest.raises(SystemExit):
        arm_hang_watchdog(0.0)
