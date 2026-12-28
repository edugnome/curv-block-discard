"""Two residual bases at each checkpoint in the nine-state pilot."""

from itertools import product

from off_block_hessian.records.residual_candidates import DRAWS, SEEDS, STEPS

Case = tuple[int, int, str]
ROSTER = list(product(SEEDS, STEPS, DRAWS))


def validate_roster(roster: list[Case]) -> None:
    """Require one measurement per seed, step and basis construction."""
    expected, actual = set(ROSTER), set(roster)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    if missing or extra or len(roster) != len(actual):
        duplicates = len(roster) - len(actual)
        raise ValueError(
            f"Pilot geometry: missing {missing}, unexpected {extra}, duplicates {duplicates}"
        )
