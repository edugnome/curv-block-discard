"""Reduced Hessian corrections to K-FAC and EKFAC directions.

The safeguard compares the full candidate steps using their lengths and
quadratic model values. Comparing minibatch losses is optional.
"""

from .damping import Damping
from .optimizer import CoupleFacOptimizer, KFACProvider, StepReport
from .overlay import CoupleFacOverlay, OverlaySubspace
from .safeguard import LossAt, SafeguardDecision, TrustRegionSafeguard
from .types import HessianOracle, Pair

__all__ = ["CoupleFacOptimizer", "CoupleFacOverlay", "Damping", "HessianOracle"]
__all__ += ["KFACProvider", "Pair", "OverlaySubspace", "LossAt"]
__all__ += ["SafeguardDecision", "StepReport", "TrustRegionSafeguard"]
