from __future__ import annotations
import numpy as np
from rts_constraint import (
    constant_acceleration_F,
    kalman_filter,
    rts_smoother,
    enforce_terminal_velocity_constraint,
    enforce_terminal_velocity_constraint_endpoint,
)


def simulate(N: int, dt: float, q: float, r: float, seed: int = 0):
    rng = np.random.default_rng(seed)

    F = constant_acceleration_F(dt)
    H = np.array([[1.0, 0.0, 0.0]])  # measure position only
    Q = q * np.array(
        [
            [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
            [dt**4 / 8.0, dt**3 / 3.0, dt**2 / 2.0],
            [dt**3 / 6.0, dt**2 / 2.0, dt],
        ]
    )
    R = np.array([[r]])

    x = np.array([0.0, 1.0, 0.1])  # initial true state
    xs_true = [x.copy()]
    zs = []

    for _ in range(N):
        # process noise ~ N(0, Q)
        w = rng.multivariate_normal(np.zeros(3), Q)
        x = F @ x + w
        xs_true.append(x.copy())
        z = H @ x + rng.normal(0.0, np.sqrt(R[0, 0]))
        zs.append(z.reshape(1))

    # Initial estimate
    x0 = np.array([0.0, 0.0, 0.0])
    P0 = np.diag([10.0, 10.0, 10.0])

    return F, H, Q, R, zs, x0, P0, xs_true


def main():
    N = 50
    dt = 0.1
    q = 0.1
    r = 1.0

    F, H, Q, R, zs, x0, P0, xs_true = simulate(N, dt, q, r)

    # Kalman filter
    xs_f, Ps_f, xs_p, Ps_p = kalman_filter(zs, F, H, Q, R, x0, P0)

    # RTS smoother
    xs_s, Ps_s = rts_smoother(xs_f, Ps_f, xs_p, Ps_p, F, Q)

    print(f"Before constraint, v_N = {xs_s[-1][1]:.6f}")

    # Enforce terminal velocity constraint v_N = 0 using endpoint conditioning (exact)
    xs_c, Ps_c = enforce_terminal_velocity_constraint_endpoint(xs_f, Ps_f, xs_p, Ps_p, F)

    print(f"After constraint (endpoint), v_N = {xs_c[-1][1]:.12f}")

    # Quick sanity: position continuity via integrated corrections is implicitly ensured
    # by linear update structure. Here we just report terminal state before/after.
    print("x_N before:", xs_s[-1])
    print("x_N after: ", xs_c[-1])


if __name__ == "__main__":
    main()
