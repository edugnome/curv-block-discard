"""Locate the scalar measurement bundles used by reports and exports."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

_STUDIES = (
    "exp7", "exp8", "exp8_a1_v2", "exp8_a1_long", "exp8_a1_width",
    "exp8_a1_imagenet32", "exp8_a2", "exp8_a2_gran_v3", "exp8_a1_long_gran_m3000",
    "exp9", "exp9_a3_llm", "exp10", "exp11", "exp11_sgd", "exp11_adam", "exp11_kfac_seam",

    "causal_pilot", "exp8_crossing_check", "residual_ablation_v2", "residual_basis_geometry",
)
EXPERIMENT_FILES = {study: f"{study}/results.json" for study in _STUDIES}


@dataclass
class DataPaths:
    """Resolve study paths relative to a results directory or an explicit override."""

    results_dir: Path
    overrides: dict[str, Path] = field(default_factory=dict)

    def get(self, experiment: str) -> Path:
        """Return the override or the registered JSON path for this experiment."""
        if experiment in self.overrides:
            return self.overrides[experiment]

        if experiment not in EXPERIMENT_FILES:
            raise KeyError(f"Unknown experiment {experiment!r}")
        return self.results_dir / EXPERIMENT_FILES[experiment]
