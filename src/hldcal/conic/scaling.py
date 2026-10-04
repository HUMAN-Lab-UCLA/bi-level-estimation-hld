"""Moment-column scaling for the conic solve: X_k -> X_k / max(|X_k|, 1); betas are unscaled afterwards."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..instance.data import InstanceData


@dataclass(frozen=True)
class MomentColumnScaling:
    destination: np.ndarray
    mode: np.ndarray


def moment_column_scaling(data: InstanceData, floor: float = 1.0) -> MomentColumnScaling:
    def scales(matrix: np.ndarray) -> np.ndarray:
        if matrix.shape[1] == 0:
            return np.empty(0, dtype=np.float64)
        return np.maximum(np.max(np.abs(matrix), axis=0), float(floor))

    return MomentColumnScaling(destination=scales(data.destination_attributes), mode=scales(data.mode_attributes))


def rescale_moment_columns(data: InstanceData, scaling: MomentColumnScaling) -> InstanceData:
    """The same instance in scaled feature units (the feasible set and the primal solution are unchanged)."""
    return dataclasses.replace(data, destination_attributes=data.destination_attributes / scaling.destination,
                               mode_attributes=data.mode_attributes / scaling.mode)
