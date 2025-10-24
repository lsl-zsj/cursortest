from __future__ import annotations
import numpy as np


def constant_acceleration_F(dt: float) -> np.ndarray:
    """State transition for [p, v, a]^T under constant acceleration model.

    F = [[1, dt, 0.5*dt^2],
         [0,  1,       dt],
         [0,  0,        1]]
    """
    F = np.array([
        [1.0, dt, 0.5 * dt * dt],
        [0.0, 1.0, dt],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    return F
