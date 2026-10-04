"""hldcal: learning the behavioral scales of a network equilibrium model from aggregate mobility data.

Inner level: a convex entropy-maximizing destination / nested mode / route choice model with BPR congestion,
solved in the dual by HLD (closed-form hierarchical loading, L-BFGS-B with diagonal curvature seeding).
Outer level: an epsilon-constraint search over s = log(theta_D, theta_M, lambda) driven by implicit
differentiation of the inner solution.
"""
from typing import TYPE_CHECKING

from ._typing import InnerSolver
from .config import (
    ConicConfig,
    InstanceConfig,
    OuterConfig,
    Paths,
    RunConfig,
    SolverConfig,
    load_config,
    scales,
)
from .hld import HLDSolver, InnerProblem, SolveResult
from .instance import Instance, InstanceData, InstancePair, build_instances
from .losses import LossEvaluator
from .outer import OuterResult, calibrate
from .runlog import RunRecorder

if TYPE_CHECKING:
    from .conic import ConicSolver

__version__ = "1.0.0"

__all__ = ["ConicConfig", "ConicSolver", "HLDSolver", "InnerProblem", "InnerSolver", "Instance", "InstanceConfig",
           "InstanceData", "InstancePair", "LossEvaluator", "OuterConfig", "OuterResult", "Paths", "RunConfig",
           "RunRecorder", "SolveResult", "SolverConfig", "__version__", "build_instances", "calibrate", "load_config",
           "scales"]


def __getattr__(name: str) -> object:
    if name == "ConicSolver":
        from .conic import ConicSolver

        return ConicSolver
    raise AttributeError(f"module 'hldcal' has no attribute {name!r}")
