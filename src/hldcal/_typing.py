"""Shared type aliases."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

if TYPE_CHECKING:
    from .hld.problem import InnerProblem
    from .hld.solver import SolveResult

__all__ = ["ArrayLike", "FloatArray", "InnerSolver"]


class InnerSolver(Protocol):
    """What the outer search needs from an inner solver (HLDSolver and ConicSolver both satisfy it)."""

    problem: InnerProblem

    def solve(self, s: ArrayLike, start: tuple[ArrayLike, ArrayLike, ArrayLike] | None = None, *,
              label: str = "") -> SolveResult: ...

    def sensitivity(self, z: FloatArray, s: ArrayLike, **kw: Any) -> tuple[FloatArray, list[dict[str, Any]]]: ...
