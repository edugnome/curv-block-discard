"""Measure blocks of the loss Hessian in activation or parameter coordinates.

Scalar profiles and result types are available independently of the tensor backend.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from . import metrics, spectrum
from .phi_baselines import n_eff, n_eff_squared_norms, phi_null, phi_rank1, phi_sep
from .types import BlockHessianResult, GNGapResult, HessianBlock, LayerID, PhiReport

if TYPE_CHECKING:
    from .exact import ExactBlockHessian, cross_hessian, hessian_of_loss_wrt_tensor
    from .gn_decomposition import ExactGNDecomposition, StochasticGNGapEstimator
    from .param_space import ParamBlockEstimator, ParamGroupedModel
    from .stochastic import StochasticHessianEstimator

compute_coupling = metrics.compute_coupling
compute_dimension = metrics.compute_dimension
compute_resonance = metrics.compute_resonance
coupling_from_norms = metrics.coupling_from_norms

ExtremeRitz = spectrum.ExtremeRitz
HVPClosure = spectrum.HVPClosure
conditioning_from_spectrum = spectrum.conditioning_from_spectrum
extreme_ritz = spectrum.extreme_ritz
matrix_free_conditioning = spectrum.matrix_free_conditioning

__all__ = ["HessianBlock", "BlockHessianResult", "GNGapResult", "LayerID"]
__all__ += ["ExactBlockHessian", "hessian_of_loss_wrt_tensor", "cross_hessian"]
__all__ += ["StochasticHessianEstimator", "ParamBlockEstimator", "ParamGroupedModel"]
__all__ += ["PhiReport", "n_eff", "n_eff_squared_norms", "phi_null", "phi_rank1", "phi_sep"]

__all__ += ["ExactGNDecomposition", "StochasticGNGapEstimator"]
__all__ += ["compute_resonance", "compute_coupling", "compute_dimension"]
__all__ += ["coupling_from_norms", "HVPClosure", "ExtremeRitz", "extreme_ritz"]
__all__ += ["matrix_free_conditioning", "conditioning_from_spectrum"]


def __getattr__(name: str) -> Any:
    """Import the numerical implementation on first use of an estimator."""

    match name:
        case "ExactBlockHessian" | "hessian_of_loss_wrt_tensor" | "cross_hessian":
            module = "exact"
        case "StochasticHessianEstimator":
            module = "stochastic"

        case "ParamBlockEstimator" | "ParamGroupedModel":
            module = "param_space"
        case "ExactGNDecomposition" | "StochasticGNGapEstimator":
            module = "gn_decomposition"

        case "exact" | "stochastic" | "gn_decomposition" | "param_space" | "memory":
            return import_module(f".{name}", __name__)
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include estimators in interactive completion before they are imported."""
    return sorted(set(globals()).union(__all__))
