"""A full Hessian product on the current batch and an ordered pair of blocks."""

from collections.abc import Callable

from torch import Tensor

from off_block_hessian.hessian.types import LayerID

HessianOracle = Callable[[Tensor], Tensor]
Pair = tuple[LayerID, LayerID]
