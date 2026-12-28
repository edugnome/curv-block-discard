"""Named Hessian blocks and scalar summaries of their Frobenius norms."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

LayerID = str


@dataclass
class HessianBlock:
    """Dense activation Hessian block with rows in layer v and columns in w."""

    layer_v: LayerID
    layer_w: LayerID
    matrix: Tensor

    @property
    def shape(self) -> tuple[int, int]:
        """Return the two flattened activation dimensions."""
        rows, columns = self.matrix.shape
        return rows, columns

    @property
    def frobenius_norm(self) -> float:
        """Return the Euclidean norm of all entries."""
        import torch

        return torch.linalg.norm(self.matrix, ord="fro").item()

    @property
    def spectral_norm(self) -> float:
        """Return the largest singular value of the block."""
        import torch

        return torch.linalg.norm(self.matrix, ord=2).item()

    @property
    def stable_rank(self) -> float:
        """Return ||H||_F² / ||H||_2², or NaN for a numerically zero block."""
        sn = self.spectral_norm
        if sn < 1e-12:
            return math.nan

        fn = self.frobenius_norm
        return (fn / sn) ** 2


@dataclass
class GNGapResult:
    """Norms of the full block, Gauss–Newton part and tensor remainder.

    The gap is the remainder norm divided by the Gauss–Newton norm plus a
    small positive offset in the denominator.
    """

    gap: float
    frob_full: float
    frob_gn: float
    frob_tensor: float


@dataclass
class BlockHessianResult:
    """Activation blocks for the requested layer pairs and per-sample dimensions."""

    blocks: dict[tuple[LayerID, LayerID], HessianBlock]
    layer_dims: dict[LayerID, int]

    def get_block(self, v: LayerID, w: LayerID) -> HessianBlock | None:
        """Look up an ordered pair, returning None for absent measurements."""
        return self.blocks.get((v, w))


@dataclass(frozen=True)
class PhiReport:
    """Off-block fraction and parameter-block measurements for one minibatch.

    ``diag_frob`` holds norms, whereas ``offdiag_sq`` holds squared norms
    from the same probes as the normalised ``coupling`` values. Phi is NaN
    for a near-zero denominator and can be negative with independent full
    probes.
    """

    phi: float
    diag_frob: dict[LayerID, float]
    coupling: dict[tuple[LayerID, LayerID], float]
    offdiag_sq: dict[tuple[LayerID, LayerID], float] = field(default_factory=dict)
