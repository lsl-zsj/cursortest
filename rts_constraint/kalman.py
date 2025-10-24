from __future__ import annotations
import numpy as np
from typing import Tuple, List


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 1:
        return x[:, None]
    return x


def kalman_filter(
    zs: List[np.ndarray],
    F: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Run a standard linear Kalman filter.

    Args:
        zs: list of measurement vectors z_k (each shape (m,) or (m,1)).
        F, H, Q, R: standard linear-Gaussian model matrices.
        x0, P0: initial mean and covariance.

    Returns:
        xs_f: filtered means x_{k|k}
        Ps_f: filtered covariances P_{k|k}
        xs_p: predicted means x_{k|k-1}
        Ps_p: predicted covariances P_{k|k-1}
    """
    n = x0.shape[0]
    m = _as_2d(zs[0]).shape[0]

    x = _as_2d(x0).astype(float)
    P = P0.astype(float)

    xs_f: List[np.ndarray] = []
    Ps_f: List[np.ndarray] = []
    xs_p: List[np.ndarray] = []
    Ps_p: List[np.ndarray] = []

    I = np.eye(n)
    H = _as_2d(H)

    for z in zs:
        z = _as_2d(z)
        # Predict
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        xs_p.append(x_pred.copy())
        Ps_p.append(P_pred.copy())

        # Update
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ y
        P = (I - K @ H) @ P_pred

        xs_f.append(x.copy())
        Ps_f.append(P.copy())

    return xs_f, Ps_f, xs_p, Ps_p


def rts_smoother(
    xs_f: List[np.ndarray],
    Ps_f: List[np.ndarray],
    xs_p: List[np.ndarray],
    Ps_p: List[np.ndarray],
    F: np.ndarray,
    Q: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run Rauch-Tung-Striebel smoother.

    Args:
        xs_f, Ps_f: filter outputs (k|k)
        xs_p, Ps_p: predictions (k|k-1)
        F, Q: model matrices

    Returns:
        xs_s: smoothed means x_{k|N}
        Ps_s: smoothed covariances P_{k|N}
    """
    N = len(xs_f)
    n = xs_f[0].shape[0]
    I = np.eye(n)

    xs_s = [None] * N
    Ps_s = [None] * N

    xs_s[-1] = xs_f[-1].copy()
    Ps_s[-1] = Ps_f[-1].copy()

    for k in range(N - 2, -1, -1):
        Pk = Ps_f[k]
        Pk_pred = Ps_p[k + 1]
        xk = xs_f[k]
        xk_pred = xs_p[k + 1]
        Ck = Pk @ F.T @ np.linalg.inv(Pk_pred)

        xs_s[k] = xk + Ck @ (xs_s[k + 1] - xk_pred)
        Ps_s[k] = Pk + Ck @ (Ps_s[k + 1] - Pk_pred) @ Ck.T

    # Convert to compact shapes (flatten to (n,))
    xs_s = [x.reshape(-1) for x in xs_s]
    return xs_s, Ps_s
