"""Conic baseline: the inner problem as a conic program with exponential and power cones, solved by MOSEK through
CVXPY."""
from .formulation import aggregation_matrix, build_conic_problem
from .scaling import MomentColumnScaling, moment_column_scaling, rescale_moment_columns
from .solver import ConicSolver


def require_mosek() -> None:
    """Raise a clear error when MOSEK (or its license) is unavailable."""
    import cvxpy as cp

    if "MOSEK" not in cp.installed_solvers():
        raise ImportError("the conic baseline needs MOSEK >= 11.2.4 and a license (pip install 'hldcal[conic]')")


__all__ = ["ConicSolver", "MomentColumnScaling", "aggregation_matrix", "build_conic_problem",
           "moment_column_scaling", "require_mosek", "rescale_moment_columns"]
