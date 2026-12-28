"""Format numerical results as rows for the manuscript's LaTeX tables."""

from collections.abc import Iterable


def row(*cells: object) -> str:
    """Join formatted cells and append the LaTeX row terminator."""
    return " & ".join(map(str, cells)) + r" \\"


def body(lines: Iterable[str]) -> str:
    """Return the table body with a final newline."""
    return "\n".join(lines) + "\n"


def signed(value: float, digits: int = 5) -> str:
    """Format a loss difference with an explicit sign in LaTeX maths mode."""
    return f"${value:+.{digits}f}$"
