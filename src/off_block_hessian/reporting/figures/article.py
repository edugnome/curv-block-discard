"""Build the article and supplement figures from the released measurements."""

import shutil
import subprocess
from pathlib import Path

from .article_action import export_action
from .article_data import export_checkpoints, export_crossing

MAIN = ("geometry", "off-block-comparison-en")
SUPPLEMENT = ("action", "paired-contrasts", "partition-crossing")


def _compile(output: Path, name: str) -> None:
    """Compile one figure and show the end of the TeX log if compilation fails."""
    flags = ("-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error")
    command = ["pdflatex", *flags, f"{name}.tex"]

    result = subprocess.run(
        command, cwd=output, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )

    if result.returncode or not (output / f"{name}.pdf").is_file():
        message = result.stdout[-2000:].decode(errors="replace")
        raise RuntimeError(f"Could not compile {name}.tex:\n{message}")

    for suffix in ("aux", "log"):
        (output / f"{name}.{suffix}").unlink(missing_ok=True)


def build(root: Path, output: Path, *, tables_only: bool = False) -> None:
    """Create a new figure directory with coordinates, editable TeX and optional PDFs."""
    data = output / "data"
    output.mkdir(parents=True)
    data.mkdir()

    export_checkpoints(root, data)
    export_crossing(root, data)
    export_action(root, data)

    for name in ("preamble", *MAIN, *SUPPLEMENT):
        shutil.copyfile(root / "figures" / f"{name}.tex", output / f"{name}.tex")

    if not tables_only:
        for name in (*MAIN, *SUPPLEMENT):
            _compile(output, name)
