from __future__ import annotations
import numpy as np
from typing import List, Tuple


def enforce_terminal_velocity_constraint(
    xs_s: List[np.ndarray],
    Ps_s: List[np.ndarray],
    F: np.ndarray,
    H_v: np.ndarray | None = None,
    max_iters: int = 10,
    tol: float = 1e-9,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Sensitivity-based method from the provided algorithm.

    Note: This iterative method may converge slowly if cross-time
    covariances are not explicitly accounted for. See
    ``enforce_terminal_velocity_constraint_endpoint`` for an exact and
    faster O(N) alternative.
    """
    N = len(xs_s)
    n = xs_s[0].shape[0]

    if H_v is None:
        H_v = np.zeros((1, n))
        H_v[0, 1] = 1.0
    else:
        H_v = np.asarray(H_v).reshape(1, n)

    xs = [x.copy().reshape(n) for x in xs_s]
    Ps = [P.copy() for P in Ps_s]

    for _ in range(max_iters):
        # Build sensitivity rows A_k (1 x n)
        A = [None] * N
        A[-1] = H_v.copy()
        for k in range(N - 2, -1, -1):
            A[k] = A[k + 1] @ F

        # Total scalar sensitivity S
        S = 0.0
        for k in range(N):
            S += float(A[k] @ Ps[k] @ A[k].T)

        # Terminal velocity error
        vN = float(H_v @ xs[-1].reshape(-1, 1))
        dv = -vN
        if abs(dv) < tol:
            break

        # Apply correction to means and covariances
        S_inv = 1.0 / S if S > 0 else 0.0
        for k in range(N):
            Kk = Ps[k] @ A[k].T * S_inv  # (n x 1)
            xs[k] = xs[k] + (Kk.reshape(-1) * dv)
            Ps[k] = (np.eye(n) - Kk @ A[k]) @ Ps[k]

    return xs, Ps


def enforce_terminal_velocity_constraint_endpoint(
    xs_f: List[np.ndarray],
    Ps_f: List[np.ndarray],
    xs_p: List[np.ndarray],
    Ps_p: List[np.ndarray],
    F: np.ndarray,
    H_v: np.ndarray | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Exact O(N) enforcement via endpoint conditioning.

    Treat v_N = 0 as a noise-free measurement at the final time step and
    propagate its impact to all earlier times with a single backward pass
    using RTS-style recursions.

    Args:
        xs_f, Ps_f: filtered means/covariances for k=1..N (each x as 1D)
        xs_p, Ps_p: predicted means/covariances for k=1..N, where index k
                    corresponds to x_{k|k-1} (so xs_p[0] is for time 1)
        F: state transition matrix
        H_v: row selector for velocity. Default: [0,1,0,...]

    Returns:
        xs_c, Ps_c: constrained smoothed means/covariances for k=1..N
    """
    N = len(xs_f)
    n = xs_f[0].shape[0]

    if H_v is None:
        H_v = np.zeros((1, n))
        H_v[0, 1] = 1.0
    else:
        H_v = np.asarray(H_v).reshape(1, n)

    # Convert to 2D columns
    xs_f2 = [x.reshape(n, 1).copy() for x in xs_f]
    xs_p2 = [x.reshape(n, 1).copy() for x in xs_p]
    Ps_f2 = [P.copy() for P in Ps_f]
    Ps_p2 = [P.copy() for P in Ps_p]

    I = np.eye(n)

    # 1) Update final filtered state with hard measurement H_v x_N = 0
    xN = xs_f2[-1]
    PN = Ps_f2[-1]
    S = H_v @ PN @ H_v.T
    K = PN @ H_v.T @ np.linalg.inv(S)
    # hard constraint to zero -> measurement residual is -H_v xN
    xN_c = xN - K @ (H_v @ xN)
    PN_c = (I - K @ H_v) @ PN

    # 2) Backward propagate to produce constrained smoothed sequence
    xs_c = [None] * N
    Ps_c = [None] * N
    xs_c[-1] = xN_c
    Ps_c[-1] = PN_c

    # J_k = P_{k|k} F^T P_{k+1|k}^{-1}
    for k in range(N - 2, -1, -1):
        Pk = Ps_f2[k]
        Pk1_pred = Ps_p2[k + 1]
        Jk = Pk @ F.T @ np.linalg.inv(Pk1_pred)

        xk_f = xs_f2[k]
        xk1_pred = xs_p2[k + 1]

        xs_c[k] = xk_f + Jk @ (xs_c[k + 1] - xk1_pred)
        Ps_c[k] = Pk + Jk @ (Ps_c[k + 1] - Pk1_pred) @ Jk.T

    # flatten to 1D arrays
    xs_c = [x.reshape(n) for x in xs_c]
    return xs_c, Ps_c
